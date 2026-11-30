"""向量化点算子（Triton）：替掉 PyTorch 在 sm_70 上走**非向量化慢路径**的几个热操作。

## 为什么需要（实测，`scripts/deep_block.py`，1024² / 单 block，32 MB 张量）

| 操作 | PyTorch 实测 | 等效带宽 | 融合 Triton | 倍数 |
|---|---|---|---|---|
| `x * s`（s 是 0 维 GPU 张量） | 0.299 ms | 213 GB/s | — | — |
| `x * 2.0`（s 是 Python 标量） | 0.122 ms | 510 GB/s | — | — |
| `x.to(fp16)`（bf16→fp16） | 0.358 ms | 178 GB/s | — | — |
| `(x*s).to(fp16)` | 0.657 ms | 194 GB/s | **0.121 ms** | **5.4×** |
| `o.to(bf16) * 2.0`（fp16→bf16） | 0.536 ms | 238 GB/s | **0.123 ms** | **4.4×** |
| `x.abs().amax()` | 0.241 ms | 265 GB/s | **0.10 ms** | 2.4× |
| `RMSNorm`（diffusers 版，fp32 上采样） | 1.9~2.2 ms | — | **~0.2 ms** | ~10× |

根因不是"kernel 多"，而是两个 **PyTorch 走通用广播 / direct_copy 路径**的点：

1. **0 维 CUDA 张量当标量**：`x * s`（s 是设备张量）走通用 broadcast，不向量化 → 213 GB/s；
   同样的乘法换成 Python 标量就是 510 GB/s。但我们**不能**把 s 取回 host —— `.item()` 会同步。
   所以把 s 留在设备上（kernel 里 `tl.load`），只是换一个向量化的 kernel 来乘。
2. **不同 dtype 之间的 copy**：bf16↔fp16 落到 `unrolled_elementwise_kernel<direct_copy>`，
   单元素、不向量化 → 178 GB/s（profile 里 549 次发射、207 ms 就是它）。

## 语义

三个包装函数都保持"输入是广义的，输出与 PyTorch 等价"，只在满足条件时走 Triton：

- `amax_abs(x)` → `x.abs().amax()`
- `cast_scale_f16(x, s)` → `(x * s).to(float16)`（s 是 0 维设备张量；先乘再转，避免 x 转 fp16 溢出）
- `unscale_cast_bf16(o, inv, bias)` → `(o.float() * inv + bias).to(o_or_bias_dtype)`
- `rmsnorm(x, weight, eps)` → `diffusers RMSNorm.forward` 的等价实现

全部 fp32 中间量、单次舍入；对 2 的幂缩放是精确移位，数值上与 PyTorch 路径一致或更好。
"""

from __future__ import annotations

import torch

try:                       # triton 只在 CUDA 环境有意义，CPU-only 测试里允许缺席
    import triton
    import triton.language as tl

    HAVE_TRITON = True
except Exception:          # pragma: no cover - 测试环境 / 非 CUDA
    triton = None
    tl = None
    HAVE_TRITON = False


_FAST = False              # 由 passes/fused_ops.py 打开；关掉即全部退回 PyTorch 实现
_STATS: dict[str, int] = {"amax": 0, "k": 0, "cast_scale": 0, "unscale_cast": 0,
                          "rmsnorm": 0, "fallback": 0}


def fast_enabled() -> bool:
    return _FAST


def set_fast(flag: bool) -> None:
    global _FAST
    _FAST = bool(flag) and HAVE_TRITON and torch.cuda.is_available()


def stats() -> dict[str, int]:
    return dict(_STATS)


def reset_stats() -> None:
    for k in _STATS:
        _STATS[k] = 0


def available() -> bool:
    return HAVE_TRITON and torch.cuda.is_available()


# --------------------------------------------------------------------- kernels
if HAVE_TRITON:

    @triton.jit
    def _absmax_kernel(X, OUT, n, BLOCK: tl.constexpr):
        pid = tl.program_id(0)
        offs = pid * BLOCK + tl.arange(0, BLOCK)
        x = tl.load(X + offs, mask=offs < n, other=0.0).to(tl.float32)
        tl.store(OUT + pid, tl.max(tl.abs(x)))

    @triton.jit
    def _k_kernel(AMAX, OUT, rowsum, n, out_limit,
                  K_MAX: tl.constexpr, BLOCK: tl.constexpr):
        """k = clamp(ceil(log2(amax·rowsum/out_limit)), 0, k_max)，全在设备上算，不回 host。

        rowsum / out_limit 是**运行时标量**（不是 constexpr）：否则 276 层各自的 rowsum
        会触发 276 次编译。
        """
        pid = tl.program_id(0)
        offs = pid * BLOCK + tl.arange(0, BLOCK)
        m = offs < n
        a = tl.load(AMAX + offs, mask=m, other=0.0)
        need = a * (rowsum / out_limit)
        k = tl.ceil(tl.log2(tl.maximum(need, 1e-30)))
        k = tl.minimum(tl.maximum(k, 0.0), K_MAX)
        tl.store(OUT + offs, k, mask=m)

    @triton.jit
    def _cast_scale_f16_kernel(X, OUT, K, n, BLOCK: tl.constexpr):
        """out = (x · 2^-k).to(fp16)：一次向量化读写，等价于 (x*s).half()。"""
        pid = tl.program_id(0)
        offs = pid * BLOCK + tl.arange(0, BLOCK)
        m = offs < n
        s = tl.exp2(-tl.load(K))
        x = tl.load(X + offs, mask=m, other=0.0).to(tl.float32) * s
        tl.store(OUT + offs, x.to(tl.float16), mask=m)

    @triton.jit
    def _unscale_cast_kernel(O, OUT, K, BIAS, n_cols, n,
                             HAS_BIAS: tl.constexpr, BLOCK: tl.constexpr):
        """out = (o · 2^k + bias).to(bf16)：替代 `o.float()*2^k (+bias) → to(bf16)` 的 3~4 次往返。"""
        pid = tl.program_id(0)
        offs = pid * BLOCK + tl.arange(0, BLOCK)
        m = offs < n
        inv = tl.exp2(tl.load(K))
        x = tl.load(O + offs, mask=m, other=0.0).to(tl.float32) * inv
        if HAS_BIAS:
            cols = offs % n_cols
            x += tl.load(BIAS + cols, mask=m, other=0.0).to(tl.float32)
        tl.store(OUT + offs, x.to(tl.bfloat16), mask=m)

    @triton.jit
    def _rmsnorm_kernel(X, W, OUT, eps, n_rows, n_cols,
                        HAS_W: tl.constexpr, BLOCK_R: tl.constexpr, BLOCK_N: tl.constexpr):
        pid = tl.program_id(0)
        rows = pid * BLOCK_R + tl.arange(0, BLOCK_R)
        cols = tl.arange(0, BLOCK_N)
        m = (rows < n_rows)[:, None] & (cols < n_cols)[None, :]
        off = rows[:, None] * n_cols + cols[None, :]
        x = tl.load(X + off, mask=m, other=0.0).to(tl.float32)
        var = tl.sum(x * x, 1) / n_cols
        y = x * (1.0 / tl.sqrt(var + eps))[:, None]
        # ⚠️ 这里**故意**先舍到输出精度再乘 weight，复刻 diffusers 的两次舍入：
        #    先"少舍一次更准"的写法会让端到端出图 SSIM 掉到 0.977（同种子），
        #    因为扩散采样会把每层 ~0.4% 的差异放大。S5 的定位是"只换实现不改数值"。
        y16 = y.to(OUT.dtype.element_ty)
        if HAS_W:
            w = tl.load(W + cols, mask=cols < n_cols, other=0.0).to(tl.float32)
            y = y16.to(tl.float32) * w[None, :]
        else:
            y = y16.to(tl.float32)
        tl.store(OUT + off, y.to(OUT.dtype.element_ty), mask=m)


def _grid(n: int, block: int) -> tuple[int]:
    return (triton.cdiv(n, block),)


_BLOCK = 4096          # 固定 block：每种 kernel 只编译一份变体（JIT 成本 ~0.1 s/个）


def _pick_block(n: int) -> int:
    """固定 4096（向量化带宽已经是满的，见 probes）；只在小张量上退到 2 的幂。"""
    b = _BLOCK
    while b > 256 and b > n:
        b //= 2
    return b


# --------------------------------------------------------------------- wrappers
def fast_ok(x: torch.Tensor) -> bool:
    """这个张量能不能走 Triton 路径（否则调用方退回 PyTorch 实现）。"""
    return bool(_FAST and x.is_cuda and x.is_contiguous()
                and x.dtype in (torch.float16, torch.bfloat16))


def amax_abs(x: torch.Tensor) -> torch.Tensor:
    """`x.abs().amax()` 的向量化版本（返回 0 维张量）。"""
    if not fast_ok(x):
        _STATS["fallback"] += 1
        return x.abs().amax()
    n = x.numel()
    block = _pick_block(n)
    parts = torch.empty(triton.cdiv(n, block), device=x.device, dtype=torch.float32)
    _absmax_kernel[_grid(n, block)](x, parts, n, BLOCK=block)
    _STATS["amax"] += 1
    return parts.max()


def scale_k(amax: torch.Tensor, rowsum: float, out_limit: float, k_max: int) -> torch.Tensor:
    """由 amax 算 k（0 维张量，不产生 host 同步）。"""
    out = torch.empty(1, device=amax.device, dtype=torch.float32)
    _k_kernel[(1,)](amax.reshape(1), out, float(rowsum), 1, float(out_limit),
                    K_MAX=int(k_max), BLOCK=1)
    _STATS["k"] += 1
    return out.reshape(())


def cast_scale_f16(x: torch.Tensor, k: torch.Tensor) -> torch.Tensor:
    """`(x * 2^-k).to(fp16)`，单次向量化往返。k 是 0 维 GPU 张量。"""
    if not fast_ok(x):
        _STATS["fallback"] += 1
        return (x * torch.exp2(-k).to(x.dtype)).to(torch.float16)
    out = torch.empty(x.shape, device=x.device, dtype=torch.float16)
    n = x.numel()
    block = _pick_block(n)
    kf = k.to(torch.float32).reshape(1)
    _cast_scale_f16_kernel[_grid(n, block)](x, out, kf, n, BLOCK=block)
    _STATS["cast_scale"] += 1
    return out


def unscale_cast_bf16(o: torch.Tensor, k: torch.Tensor,
                      bias: torch.Tensor | None = None) -> torch.Tensor:
    """`(o.float() * 2^k + bias).to(bf16)`，单次向量化往返。"""
    dtype = bias.dtype if bias is not None else torch.bfloat16
    if not (_FAST and o.is_cuda and o.is_contiguous()):
        _STATS["fallback"] += 1
        out = o.to(torch.float32) * torch.exp2(k)
        if bias is not None:
            out = out + bias
        return out.to(dtype)
    n = o.numel()
    block = _pick_block(n)
    kf = k.to(torch.float32).reshape(1)
    out = torch.empty(o.shape, device=o.device, dtype=torch.bfloat16)
    n_cols = o.shape[-1] if o.dim() else n
    b = bias
    if b is not None and not b.is_contiguous():
        b = b.contiguous()
    _unscale_cast_kernel[_grid(n, block)](o, out, kf, b if b is not None else o, n_cols, n,
                                          HAS_BIAS=b is not None, BLOCK=block)
    _STATS["unscale_cast"] += 1
    return out.to(dtype) if dtype is not torch.bfloat16 else out


def rmsnorm(x: torch.Tensor, weight: torch.Tensor | None, eps: float,
            out_dtype: torch.dtype | None = None) -> torch.Tensor:
    """`diffusers.models.normalization.RMSNorm.forward` 的等价实现（末维归一化）。"""
    dtype = out_dtype or (weight.dtype if weight is not None
                          and weight.dtype in (torch.float16, torch.bfloat16) else x.dtype)
    n_cols = int(x.shape[-1]) if x.dim() else 0
    if not fast_ok(x) or n_cols == 0 or n_cols > 4096:
        _STATS["fallback"] += 1
        var = x.to(torch.float32).pow(2).mean(-1, keepdim=True)
        y = (x.to(torch.float32) * torch.rsqrt(var + eps)).to(dtype)
        if weight is not None:
            y = y * weight.to(dtype)
        return y
    n_rows = x.numel() // n_cols
    block_n = 1
    while block_n < n_cols:
        block_n *= 2
    block_n = min(block_n, 4096)
    block_r = max(1, min(16, 4096 // block_n))
    out = torch.empty(x.shape, device=x.device, dtype=dtype)
    _rmsnorm_kernel[_grid(n_rows, block_r)](
        x, weight if weight is not None else x, out, float(eps), n_rows, n_cols,
        HAS_W=weight is not None, BLOCK_R=block_r, BLOCK_N=block_n)
    _STATS["rmsnorm"] += 1
    return out
