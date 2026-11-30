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

- `amax_abs(x)` → `x.abs().amax()`（归约只取 max，与顺序无关，逐位安全）

> **`k` 不在这个文件里算**：`ceil(log2(amax·rowsum/out_limit))` 对最后一位极其敏感
> （`rowsum/out_limit` 走 float64 还是 fp32、`log2` 的 1 ulp 差异都能让 k 翻一档），
> 而 k 差 1 会让缩放后的激活落进 fp16 次正规区、不再是等比缩放。所以 k 只在
> `passes/hybrid_linear.py::k_from_amax` 里算一份，快慢路径共用。
- `cast_scale_f16(x, s)` → `(x * s).to(float16)`（s 是 0 维设备张量；先乘再转，避免 x 转 fp16 溢出）
- `unscale_cast(o, k, bias, dtype)` → `(o.float() * 2^k + bias).to(dtype)`（dtype 由调用方给）
- `rmsnorm(x, weight, eps)` → `diffusers RMSNorm.forward` 的**逐位**等价实现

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
_STATS: dict[str, int] = {"amax": 0, "cast_scale": 0, "unscale_cast": 0,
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
        """out = (o · 2^k + bias).to(OUT.dtype)：替代 `o.float()*2^k (+bias) → to(dtype)` 的 3~4 次往返。"""
        pid = tl.program_id(0)
        offs = pid * BLOCK + tl.arange(0, BLOCK)
        m = offs < n
        inv = tl.exp2(tl.load(K))
        x = tl.load(O + offs, mask=m, other=0.0).to(tl.float32) * inv
        if HAS_BIAS:
            cols = offs % n_cols
            x += tl.load(BIAS + cols, mask=m, other=0.0).to(tl.float32)
        tl.store(OUT + offs, x.to(OUT.dtype.element_ty), mask=m)

    @triton.jit
    def _rmsnorm_apply_kernel(X, W, RSTD, OUT, n_rows, n_cols,
                              HAS_W: tl.constexpr, BLOCK_R: tl.constexpr,
                              BLOCK_N: tl.constexpr):
        """`y = round(x·rstd) → (×w) → round`，rstd 由 torch 提供（见 rmsnorm() 的注释）。"""
        pid = tl.program_id(0)
        rows = pid * BLOCK_R + tl.arange(0, BLOCK_R)
        cols = tl.arange(0, BLOCK_N)
        m = (rows < n_rows)[:, None] & (cols < n_cols)[None, :]
        off = rows[:, None] * n_cols + cols[None, :]
        x = tl.load(X + off, mask=m, other=0.0).to(tl.float32)
        rstd = tl.load(RSTD + rows, mask=rows < n_rows, other=1.0)[:, None]
        y = x * rstd
        # 复刻 diffusers 的两次舍入：先舍到输出精度，再乘 weight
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
    # ⚠️ 必须回成**输入 dtype**：`x.abs().amax()` 在 bf16 张量上返回 bf16，
    # 而 `k_from_amax` 会在该 dtype 里算 `log2(amax·ratio)`。返回 fp32 会让 k 在
    # 2 的幂边界上差一档（bf16 只有 8 位尾数），进而改变 fp16 次正规区的舍入，
    # 端到端出图就分叉了（实测 layers.17 起 relL2 4.5e-5）。
    return parts.max().to(x.dtype)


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


def unscale_cast(o: torch.Tensor, k: torch.Tensor, bias: torch.Tensor | None = None,
                 dtype: torch.dtype = torch.bfloat16) -> torch.Tensor:
    """`(o.float() * 2^k + bias).to(dtype)`，单次向量化往返。

    ⚠️ `dtype` 必须由调用方给（= **输入张量的 dtype**），不能从 bias 推断：
    bias 在 checkpoint 里恒是 bf16，但输入可能是 fp16（例如 `TimestepEmbedder` 会读
    `mlp[0].weight.dtype` —— 而 `HybridLinear.weight` 是 fp16）。推断错了会让这条路径
    返回 bf16、而 PyTorch 路径返回 fp16，`t_embedder` 就此分叉，整条采样轨迹全变。
    """
    if not (_FAST and o.is_cuda and o.is_contiguous()):
        _STATS["fallback"] += 1
        out = o.to(torch.float32) * torch.exp2(k)
        if bias is not None:
            out = out + bias
        return out.to(dtype)
    n = o.numel()
    block = _pick_block(n)
    kf = k.to(torch.float32).reshape(1)
    out = torch.empty(o.shape, device=o.device, dtype=dtype)
    n_cols = o.shape[-1] if o.dim() else n
    b = bias
    if b is not None and not b.is_contiguous():
        b = b.contiguous()
    _unscale_cast_kernel[_grid(n, block)](o, out, kf, b if b is not None else o, n_cols, n,
                                          HAS_BIAS=b is not None, BLOCK=block)
    _STATS["unscale_cast"] += 1
    return out


def rmsnorm(x: torch.Tensor, weight: torch.Tensor | None, eps: float,
            out_dtype: torch.dtype | None = None) -> torch.Tensor:
    """`diffusers.models.normalization.RMSNorm.forward` 的**逐位等价**实现（末维归一化）。

    ## 为什么方差不做进 kernel

    第一版把方差也放进 Triton（1.9 → 0.18 ms，11×），但 `tl.sum` 的归约顺序与 torch 不同，
    `var` 会差 ~1e-7，经 bf16 舍入放大成"约 0.4% 的元素差 1 个 ulp"，端到端出图就对不上了
    （同种子 512²/2 步：对 fp32 真值 SSIM 从 0.9822 掉到 0.9748，直接踩破 0.98 的门限）。

    归约顺序无法在 Triton 里复刻，所以**方差与 rstd 交给 torch**（`0.69 ms`，与上游逐位一致），
    只有 elementwise 的"乘 + 两次舍入 + 乘 weight"进 kernel（`~0.12 ms`）。
    合计 `~0.81 ms` vs diffusers `1.82 ms`（2.2×），换来的是**输出逐位相同**。
    """
    dtype = out_dtype or (weight.dtype if weight is not None else x.dtype)
    n_cols = int(x.shape[-1]) if x.dim() else 0
    if not fast_ok(x) or n_cols == 0 or n_cols > 4096:
        _STATS["fallback"] += 1
        var = x.to(torch.float32).pow(2).mean(-1, keepdim=True)
        y = (x.to(torch.float32) * torch.rsqrt(var + eps)).to(dtype)
        return (y * weight.to(dtype)) if weight is not None else y
    n_rows = x.numel() // n_cols
    var = x.to(torch.float32).pow(2).mean(-1, keepdim=True)      # 与上游同一归约顺序
    rstd = torch.rsqrt(var + eps)                                # (n_rows, 1) fp32
    block_n = 1
    while block_n < n_cols:
        block_n *= 2
    block_r = max(1, min(16, 4096 // block_n))
    out = torch.empty(x.shape, device=x.device, dtype=dtype)
    _rmsnorm_apply_kernel[_grid(n_rows, block_r)](
        x, weight if weight is not None else x, rstd, out, n_rows, n_cols,
        HAS_W=weight is not None, BLOCK_R=block_r, BLOCK_N=block_n)
    _STATS["rmsnorm"] += 1
    return out
