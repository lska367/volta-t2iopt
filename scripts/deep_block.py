"""单 block 逐算子 CUDA-event 计时（1024² 真实形状 + 真实权重），用于找 S5 之后的余量。

为什么按 block 测：
  forward = 2×noise_refiner(M=4096) + 2×context_refiner(M=64) + 30×layers(M=4160) + final
  → 单 block @4160 token 的耗时 × 32 ≈ 整个 forward 的耗时（历史实测 4570 ms / 32 = 143 ms）
  所以 block 级测量既能定位到算子，又不需要 20 GB 显存装整个 pipeline。

用法：
  python scripts/deep_block.py segments     # 每个算子的耗时账本（当前实现）
  python scripts/deep_block.py variants      # 候选实现 A/B（rope / norm / silu / epilogue）
  python scripts/deep_block.py compile       # torch.compile 端到端（含 fuse 收益）
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time

import torch

CKPT = os.path.expanduser("~/models/z-image-turbo-bf16/transformer")
DIM = 3840
HEADS = 30
SEQ = 4160          # 4096 image tokens + 64 cap tokens（Z-Image t2i 的 unified 序列）
CAP_SEQ = 64
EPS = 1e-5


# ---------------------------------------------------------------- 模型 / 输入

def build_block(prefix: str = "layers.0.", device="cuda", dtype=torch.bfloat16):
    from diffusers.models.transformers.transformer_z_image import ZImageTransformerBlock

    blk = ZImageTransformerBlock(0, DIM, HEADS, HEADS, EPS, True, modulation=True)
    from safetensors import safe_open

    sd = {}
    for shard in ("diffusion_pytorch_model-00001-of-00002.safetensors",
                  "diffusion_pytorch_model-00002-of-00002.safetensors"):
        path = os.path.join(CKPT, shard)
        if not os.path.exists(path):
            continue
        with safe_open(path, framework="pt", device="cpu") as f:
            for k in f.keys():
                if k.startswith(prefix):
                    sd[k[len(prefix):]] = f.get_tensor(k)
    missing, unexpected = blk.load_state_dict(sd, strict=False)
    if missing or unexpected:
        print(f"  [warn] missing={missing[:3]} unexpected={unexpected[:3]}")
    return blk.to(device=device, dtype=dtype).eval()


def build_inputs(seq: int = SEQ, device="cuda", dtype=torch.bfloat16, scale: float = 1.0):
    """真实 RoPE 表 + 真实形状的激活。scale 用来探 k>0 的预缩放分支。"""
    from diffusers.models.transformers.transformer_z_image import RopeEmbedder

    rope = RopeEmbedder(theta=256.0, axes_dims=(32, 48, 48), axes_lens=(1536, 512, 512))
    side = 64                                # 1024² / 8(vae) / 2(patch) = 64×64
    n_img = side * side
    cap = seq - n_img
    yy, xx = torch.meshgrid(torch.arange(side), torch.arange(side), indexing="ij")
    img_ids = torch.stack([torch.zeros(n_img, dtype=torch.int32),
                           yy.reshape(-1).to(torch.int32), xx.reshape(-1).to(torch.int32)], dim=-1)
    cap_ids = torch.stack([torch.zeros(cap, dtype=torch.int32),
                           torch.zeros(cap, dtype=torch.int32),
                           torch.arange(cap, dtype=torch.int32)], dim=-1)
    ids = torch.cat([cap_ids, img_ids], dim=0).to(device)
    freqs = rope(ids).unsqueeze(0)            # (1, seq, 64) complex64 —— 与 pipeline 的 batch 维对齐
    x = (torch.randn(1, seq, DIM, device=device, dtype=torch.float32) * scale).to(dtype)
    adaln = torch.randn(1, 256, device=device, dtype=dtype)
    return x, adaln, freqs


# ---------------------------------------------------------------- 计时工具

class Timer:
    """CUDA event 逐段计时：同一 stream 上串起来，误差 ~1 kernel。"""

    def __init__(self) -> None:
        self.acc: dict[str, float] = {}
        self.events: list[tuple[str, torch.cuda.Event, torch.cuda.Event]] = []

    def start(self, name: str):
        s = torch.cuda.Event(enable_timing=True)
        s.record()
        self.events.append((name, s, torch.cuda.Event(enable_timing=True)))

    def stop(self):
        name, s, e = self.events[-1]
        e.record()

    def segment(self, name: str):
        timer = self

        class _Ctx:
            def __enter__(self):
                timer.start(name)

            def __exit__(self, *a):
                timer.stop()
                return False

        return _Ctx()

    def collect(self):
        torch.cuda.synchronize()
        for name, s, e in self.events:
            self.acc[name] = self.acc.get(name, 0.0) + s.elapsed_time(e)
        self.events.clear()
        return self.acc


def bench(fn, iters: int = 5, warmup: int = 2) -> float:
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(iters):
        fn()
    torch.cuda.synchronize()
    return (time.perf_counter() - t0) / iters * 1e3


# ---------------------------------------------------------------- 参考实现

def rope_complex(x, freqs):
    """当前实现（transformer_z_image.py 里的 apply_rotary_emb）。"""
    with torch.amp.autocast("cuda", enabled=False):
        xc = torch.view_as_complex(x.float().reshape(*x.shape[:-1], -1, 2))
        out = torch.view_as_real(xc * freqs.unsqueeze(2)).flatten(3)
        return out.type_as(x)


def rope_real(x, cos, sin):
    """实数版 RoPE：预计算 cos/sin，用 4 次乘 + 2 次加替代 complex64。"""
    x1 = x[..., 0::2]
    x2 = x[..., 1::2]
    o1 = x1 * cos - x2 * sin
    o2 = x1 * sin + x2 * cos
    return torch.stack((o1, o2), dim=-1).flatten(3)


def make_cos_sin(freqs, dtype):
    """complex64 (1,seq,64) → 实数 cos/sin (1,seq,1,64)，与 q/k 的 (1,seq,heads,64) 广播。"""
    ang = torch.angle(freqs)          # float32 (1,seq,64)
    return (torch.cos(ang).unsqueeze(2).to(dtype), torch.sin(ang).unsqueeze(2).to(dtype))


def block_forward(blk, x, adaln, freqs, t: Timer | None = None, rope=rope_complex,
                  cs=None, sdpa=None, fused_norm=False):
    """ZImageTransformerBlock.forward 的逐段可插桩复刻（global modulation 分支）。"""
    from diffusers.models import attention_dispatch as ad

    dispatch = sdpa or ad.dispatch_attention_fn
    H = HEADS
    seg = (lambda name: t.segment(name)) if t is not None else (lambda name: _null())

    if cs is not None:
        cos, sin = cs[0], cs[1]

        def apply_rope(q):
            return rope(q, cos, sin)
    else:
        def apply_rope(q):
            return rope(q, freqs)

    with seg("adaln"):
        mod = blk.adaLN_modulation(adaln)
        scale_msa, gate_msa, scale_mlp, gate_mlp = mod.unsqueeze(1).chunk(4, dim=2)
        gate_msa, gate_mlp = gate_msa.tanh(), gate_mlp.tanh()
        scale_msa, scale_mlp = 1.0 + scale_msa, 1.0 + scale_mlp

    with seg("attn_norm1"):
        n1 = blk.attention_norm1(x)
    with seg("attn_scale"):
        h = n1 * scale_msa
    with seg("qkv"):
        q = blk.attention.to_q(h)
        k = blk.attention.to_k(h)
        v = blk.attention.to_v(h)
    with seg("qk_norm"):
        q = blk.attention.norm_q(q.unflatten(-1, (H, -1)))
        k = blk.attention.norm_k(k.unflatten(-1, (H, -1)))
        v = v.unflatten(-1, (H, -1))
    with seg("rope"):
        q = apply_rope(q)
        k = apply_rope(k)
    with seg("sdpa"):
        out = dispatch(q, k, v, attn_mask=None, dropout_p=0.0, is_causal=False,
                       backend=None, parallel_config=None)
    with seg("to_out"):
        out = blk.attention.to_out[0](out.flatten(2, 3).to(x.dtype))
    with seg("attn_res"):
        x = x + gate_msa * blk.attention_norm2(out)
    with seg("ffn_norm1"):
        h2 = blk.ffn_norm1(x) * scale_mlp
    with seg("ffn_w1w3"):
        a = blk.feed_forward.w1(h2)
        b = blk.feed_forward.w3(h2)
    with seg("silu_mul"):
        h3 = torch.nn.functional.silu(a) * b
    with seg("ffn_w2"):
        h4 = blk.feed_forward.w2(h3)
    with seg("ffn_res"):
        x = x + gate_mlp * blk.ffn_norm2(h4)
    return x


class _null:
    def __enter__(self):
        return None

    def __exit__(self, *a):
        return False


# ---------------------------------------------------------------- 子命令

def cmd_segments(args):
    from volta_t2iopt.passes.hybrid_linear import HybridLinear, replace_linears

    print(f"torch {torch.__version__} | {torch.cuda.get_device_name(0)} | "
          f"capability {torch.cuda.get_device_capability(0)}")

    for variant in ("bf16", "hybrid", "hybrid+attn_fp16", "hybrid+attn_fp16+fused"):
        blk = build_block()
        if variant != "bf16":
            replace_linears(blk)
        if "fused" in variant:
            patch_fused()
        if "attn_fp16" in variant:
            from volta_t2iopt.passes.attn_fp16 import AttentionFp16Pass  # noqa: F401
            patch_attn_fp16()
        x, adaln, freqs = build_inputs()
        for _ in range(2):
            block_forward(blk, x, adaln, freqs)
        torch.cuda.synchronize()

        timer = Timer()
        iters = args.iters
        for _ in range(iters):
            x2, adaln2, freqs2 = build_inputs()
            block_forward(blk, x2, adaln2, freqs2, t=timer)
        acc = timer.collect()
        total = bench(lambda: block_forward(blk, x, adaln, freqs), iters=iters)
        segsum = sum(acc.values()) / iters
        print(f"\n=== {variant} ===  block total {total:.1f} ms  (段和 {segsum:.1f} ms)  "
              f"→ forward ≈ {total * 32:.0f} ms")
        for name, ms in sorted(acc.items(), key=lambda kv: -kv[1]):
            per = ms / iters
            print(f"  {name:12s} {per:8.2f} ms  {per / total * 100:5.1f}%")
        if "attn_fp16" in variant:
            revert_attn_fp16()
        if "fused" in variant:
            revert_fused()
        del blk, x, adaln, freqs
        torch.cuda.empty_cache()


_FUSED = {}


def patch_fused():
    """打开 runtime.kernels 融合路径 + 换掉 diffusers RMSNorm.forward。"""
    from diffusers.models.normalization import RMSNorm

    from volta_t2iopt.passes.fused_ops import _rmsnorm_forward_factory
    from volta_t2iopt.runtime import kernels

    kernels.set_fast(True)
    kernels.reset_stats()
    _FUSED["cls"], _FUSED["orig"] = RMSNorm, RMSNorm.forward
    RMSNorm.forward = _rmsnorm_forward_factory(RMSNorm.forward)


def revert_fused():
    from volta_t2iopt.runtime import kernels

    if "cls" in _FUSED:
        _FUSED["cls"].forward = _FUSED["orig"]
        print("  kernel 调用统计:", kernels.stats())
    kernels.set_fast(False)
    _FUSED.clear()


_ATTN_ORIG = None


def patch_attn_fp16():
    """复用 pass 的语义，但作用在脚本进程里（pass 需要 Context，这里直接内联）。"""
    global _ATTN_ORIG
    import sys as _sys

    from diffusers.models import attention_dispatch as ad

    orig = ad.dispatch_attention_fn
    _ATTN_ORIG = orig

    def patched(q, k, v, *a, **kw):
        if q.dtype == torch.bfloat16:
            return orig(q.half(), k.half(), v.half(), *a, **kw).to(q.dtype)
        return orig(q, k, v, *a, **kw)

    for name, mod in list(_sys.modules.items()):
        if mod is not None and getattr(mod, "dispatch_attention_fn", None) is orig:
            setattr(mod, "dispatch_attention_fn", patched)
    ad.dispatch_attention_fn = patched


def revert_attn_fp16():
    import sys as _sys

    from diffusers.models import attention_dispatch as ad

    if _ATTN_ORIG is None:
        return
    for name, mod in list(_sys.modules.items()):
        if mod is not None and getattr(mod, "dispatch_attention_fn", None) is not _ATTN_ORIG:
            if getattr(mod, "dispatch_attention_fn", None).__class__.__name__ == "function":
                try:
                    setattr(mod, "dispatch_attention_fn", _ATTN_ORIG)
                except Exception:
                    pass
    ad.dispatch_attention_fn = _ATTN_ORIG


def cmd_linear(args):
    """逐 Linear 的包装开销：matmul 下限 vs 现状 vs 各候选 epilogue。

    结论决定 S5 该往哪打：输入侧（amax + mul + cast）还是输出侧（fp32 反缩放）。
    """
    from volta_t2iopt.passes.hybrid_linear import HybridLinear, replace_linears

    blk = build_block()
    replace_linears(blk)
    x, adaln, freqs = build_inputs(scale=1.0)
    h = blk.attention_norm1(x) * 1.0
    h2 = torch.randn(1, SEQ, 10240, device="cuda", dtype=torch.bfloat16)

    cases = [
        ("attention.to_q", blk.attention.to_q, h),
        ("attention.to_out", blk.attention.to_out[0], h),
        ("feed_forward.w1", blk.feed_forward.w1, h),
        ("feed_forward.w2", blk.feed_forward.w2, h2),
    ]

    def pure_mm(lin, xin):
        return torch.matmul(xin.half(), lin.w.T)

    def lean(lin, xin, k=0, inv_factory=None):
        out = torch.matmul(xin.half(), lin.w.T)
        o = out.to(torch.bfloat16)
        if k:
            o = o * torch.tensor(float(2 ** k), dtype=torch.bfloat16)
        if lin.bias is not None:
            o = o + lin.bias
        return o

    def cur_input_lean_output(lin, xin):
        return lean(lin, lin.forward.__self__ and xin, k=0) if False else None

    def prescale_only(lin, xin):
        """输入侧现状：amax + mul + cast（不含 GEMM 与输出）。"""
        from volta_t2iopt.passes.hybrid_linear import prescale_k
        k = prescale_k(xin, lin.rowsum, lin.out_limit, lin.k_max)
        s = torch.exp2(-k)
        return (xin * s.to(xin.dtype)).to(torch.float16)

    def epi_fp32(lin, xin):
        out = torch.matmul(xin.half(), lin.w.T)
        o = out.to(torch.float32) * 2.0
        if lin.bias is not None:
            o = o + lin.bias
        return o.to(xin.dtype)

    def epi_shift(lin, xin):
        out = torch.matmul(xin.half(), lin.w.T)
        o = out.to(torch.bfloat16) * torch.tensor(2.0, dtype=torch.bfloat16)
        if lin.bias is not None:
            o = o + lin.bias
        return o

    print(f"{'layer':18s} {'纯matmul':>9s} {'现状forward':>11s} {'输入侧':>8s} {'epi:fp32':>9s} {'epi:移位':>9s} {'lean':>7s}")
    for name, lin, xin in cases:
        assert isinstance(lin, HybridLinear), (name, type(lin))
        rows = [
            ("pure_mm", bench(lambda: pure_mm(lin, xin), args.iters)),
            ("forward", bench(lambda: lin(xin), args.iters)),
            ("prescale_in", bench(lambda: prescale_only(lin, xin), args.iters)),
            ("epi_fp32", bench(lambda: epi_fp32(lin, xin), args.iters)),
            ("epi_shift", bench(lambda: epi_shift(lin, xin), args.iters)),
            ("lean", bench(lambda: lean(lin, xin, k=1), args.iters)),
        ]
        d = dict(rows)
        print(f"{name:18s} {d['pure_mm']:9.2f} {d['forward']:11.2f} {d['prescale_in']:8.2f} "
              f"{d['epi_fp32']:9.2f} {d['epi_shift']:9.2f} {d['lean']:7.2f}")

    # 说明：epi_* 已含纯 matmul；lean = matmul + bf16 移位 + (bias)，与 pure_mm 的差就是 epilogue。


def cmd_micro(args):
    """rope / sdpa / rmsnorm / silu-mul 单算子 A/B（同一份真实激活）。"""
    blk = build_block()
    from volta_t2iopt.passes.hybrid_linear import replace_linears

    replace_linears(blk)
    patch_attn_fp16()
    x, adaln, freqs = build_inputs(scale=1.0)
    h = blk.attention_norm1(x) * 1.0
    q = blk.attention.norm_q(blk.attention.to_q(h).unflatten(-1, (HEADS, -1)))
    k = blk.attention.norm_k(blk.attention.to_k(h).unflatten(-1, (HEADS, -1)))
    v = blk.attention.to_v(h).unflatten(-1, (HEADS, -1))

    cos32, sin32 = make_cos_sin(freqs, torch.float32)
    cos_bf, sin_bf = make_cos_sin(freqs, torch.bfloat16)
    cos_f16, sin_f16 = make_cos_sin(freqs, torch.float16)

    cases = {
        "rope:complex64（现状）": lambda: rope_complex(q, freqs),
        "rope:实数-bf16": lambda: rope_real(q, cos_bf, sin_bf),
        "rope:实数-fp16": lambda: rope_real(q.half(), cos_f16, sin_f16),
        "rope:实数-fp32": lambda: rope_real(q.float(), cos32, sin32).to(q.dtype),
        "rmsnorm:diffusers": lambda: blk.ffn_norm1(x),
        "rmsnorm:手写fp16": lambda: _rms16(x, blk.ffn_norm1.weight),
        "silu_mul:eager": lambda: torch.nn.functional.silu(q) * v,
        "sdpa:bf16（现状）": lambda: _sdpa(q, k, v),
        "sdpa:fp16直入": lambda: torch.nn.functional.scaled_dot_product_attention(
            q.half(), k.half(), v.half()),
    }
    print(f"{'实现':26s} {'ms':>8s}")
    for name, fn in cases.items():
        print(f"{name:26s} {bench(fn, args.iters):8.3f}")


def _torch_k(amax, rowsum=120.0, out_limit=50000.0, k_max=20):
    from volta_t2iopt.passes.hybrid_linear import k_from_amax
    return k_from_amax(amax, rowsum, out_limit, k_max)


def _rms16(x, w):
    xh = x.half()
    var = xh.float().pow(2).mean(-1, keepdim=True)
    return (xh * torch.rsqrt(var + EPS)).to(torch.float16) * w.half()


def _sdpa(q, k, v):
    from diffusers.models import attention_dispatch as ad
    return ad.dispatch_attention_fn(q, k, v, attn_mask=None, dropout_p=0.0,
                                    is_causal=False, backend=None, parallel_config=None)


def cmd_verify(args):
    """v100_sm70 与 v100_sm70+fused 的单 block 输出对拍（同一输入、同一权重）。"""
    from volta_t2iopt.passes.hybrid_linear import replace_linears

    blk = build_block()
    replace_linears(blk)
    patch_attn_fp16()
    x, adaln, freqs = build_inputs(scale=50.0)      # 放大输入，触发 k>0 的预缩放分支

    with torch.no_grad():
        base = block_forward(blk, x, adaln, freqs)
        patch_fused()
        cand = block_forward(blk, x, adaln, freqs)
        report = dict(
            rel_l2=float((base.float() - cand.float()).norm() / base.float().norm()),
            max_abs=float((base.float() - cand.float()).abs().max()),
            base_absmax=float(base.float().abs().max()),
            cand_absmax=float(cand.float().abs().max()),
            inf=bool(torch.isinf(cand).any()), nan=bool(torch.isnan(cand).any()),
            kernel_calls=kernels_stats(),
        )
        revert_fused()
    print(json.dumps(report, indent=2, ensure_ascii=False))


def kernels_stats():
    from volta_t2iopt.runtime import kernels
    return kernels.stats()


def cmd_compile(args):
    """torch.compile：Inductor 自动融合元素级算子（= 手写 S5 的通用替代）。"""
    from volta_t2iopt.passes.hybrid_linear import replace_linears

    blk = build_block()
    replace_linears(blk)
    patch_attn_fp16()
    x, adaln, freqs = build_inputs()

    base = bench(lambda: block_forward(blk, x, adaln, freqs), iters=args.iters)
    print(f"eager           : {base:8.2f} ms  (forward ≈ {base * 32:.0f} ms)")

    for mode in ("default", "max-autotune-no-cudagraphs"):
        try:
            t0 = time.perf_counter()
            fn = torch.compile(lambda a, b, c: block_forward(blk, a, b, c), mode=mode,
                               dynamic=False)
            fn(x, adaln, freqs)               # 触发编译
            compile_s = time.perf_counter() - t0
            ms = bench(lambda: fn(x, adaln, freqs), iters=args.iters)
            print(f"compile[{mode:26s}]: {ms:8.2f} ms  (forward ≈ {ms * 32:.0f} ms, "
                  f"compile {compile_s:.0f}s, 加速 {base / ms:.2f}×)")
        except Exception as exc:              # pragma: no cover
            print(f"compile[{mode}]: FAILED {type(exc).__name__}: {str(exc)[:300]}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["segments", "linear", "micro", "verify", "compile"])
    ap.add_argument("--iters", type=int, default=5)
    args = ap.parse_args()
    torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = False
    {"segments": cmd_segments, "linear": cmd_linear, "micro": cmd_micro,
     "verify": cmd_verify, "compile": cmd_compile}[args.what](args)


if __name__ == "__main__":
    sys.exit(main())
