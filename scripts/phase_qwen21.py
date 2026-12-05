"""Qwen-Image-2.1-Turbo 的分阶段归因（CUDA event，不挂 profiler）。

为什么不用 `profile` 的 kernel 分类代替：profiler 会显著抬高墙钟（同一次 run：`6064 ms` vs 干净 `4547 ms`），
分类占比可用、绝对值不可用。这里改成在**模块级**打 CUDA event 对，跑完一次 8 步生成后统一汇总，
既拿到绝对值（GEMM 多少秒、SDPA 多少秒），又不改变执行路径。

三个必须记住的读法：

1. `linear(total)` = 所有 `HybridLinear` 调用（注意力 4 个投影 + SwiGLU 3 个矩阵 + `img_in`/`proj_out`），
   它是 GEMM roofline 的分子；`attn(total)`/`mlp(total)` 与它**有重叠**（父模块 span 含子模块）。
2. `sdpa` 只算 `dispatch_attention_fn` 内部，`attn(total) − sdpa` 才是投影 + qk-norm + RoPE + 输出投影。
3. 用法：`python scripts/phase_qwen21.py --preset v100_sm70 --size 1024 --steps 8`，
   与 `volta-t2iopt bench` 同一台机器同一天跑，绝对数字才可比。
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch  # noqa: E402

from volta_t2iopt.runtime.cache import prepare_conditions  # noqa: E402
from volta_t2iopt.runtime.loader import load_optimized  # noqa: E402

#: 每步 GEMM 的 FLOPs 不写死：直接从 transformer 里所有 Linear 的 (in, out) 累加
#: （`2 × in × out × token`），token 数 = `(size/16)²`。这样换了分辨率或模型也不用改表。


def gemm_flops(transformer, tokens: int) -> float:
    """所有线性层的 MAC×2（含 `img_in`/`proj_out`/`modulation`，它们在 4096 token 下都微不足道）。"""
    import torch.nn as nn

    from volta_t2iopt.passes.hybrid_linear import HybridLinear

    total = 0.0
    for mod in transformer.modules():
        if isinstance(mod, HybridLinear):
            total += 2.0 * mod.in_features * mod.out_features * tokens
        elif isinstance(mod, nn.Linear):
            total += 2.0 * mod.in_features * mod.out_features * tokens
    return total


def sdpa_flops(tokens: int, steps: int, *, layers: int = 32, heads: int = 32,
               dim: int = 128, prefix: int = 45) -> float:
    """QK^T + PV 两次矩阵乘；kv 长度 = 目标 token + 文本前缀（实测 portrait 为 45）。"""
    return 2.0 * 2.0 * heads * tokens * (tokens + prefix) * dim * layers * steps


def _event() -> torch.cuda.Event:
    e = torch.cuda.Event(enable_timing=True)
    e.record()
    return e


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", default="qwen-image-2.1-turbo")
    ap.add_argument("--preset", default="v100_sm70")
    ap.add_argument("--path", default=None)
    ap.add_argument("--size", type=int, default=1024)
    ap.add_argument("--steps", type=int, default=8)
    ap.add_argument("--prompt", default="portrait")
    args = ap.parse_args()

    pipe, sess = load_optimized(args.model, preset=args.preset, path=args.path, verbose=False)
    adapter = sess.adapter
    cond = prepare_conditions(pipe, adapter, args.prompt)

    from diffusers.models.normalization import RMSNorm
    from diffusers.models.transformers import transformer_qwenimage21 as T
    from volta_t2iopt.passes.hybrid_linear import HybridLinear

    pairs: list[tuple[torch.cuda.Event, torch.cuda.Event, str]] = []

    def wrap(obj, attr: str, label: str) -> None:
        orig = getattr(obj, attr)

        def inner(*a, **kw):
            t0 = _event()
            out = orig(*a, **kw)
            pairs.append((t0, _event(), label))
            return out

        setattr(obj, attr, inner)

    wrap(HybridLinear, "forward", "linear(total)")
    wrap(T.QwenImage21Attention, "forward", "attn(total)")
    wrap(T.QwenImage21SwiGLUFeedForward, "forward", "mlp(total)")
    wrap(T, "dispatch_attention_fn", "sdpa")
    wrap(T, "_qwenimage21_prepare_qkv", "prepare_qkv(qkv+norm+rope)")
    wrap(RMSNorm, "forward", "rmsnorm(q/k)")

    # 预热一轮（分配器增长、JIT、时钟爬坡都不进统计）
    adapter.run(pipe, cond, size=args.size, steps=max(args.steps, 2), seed=0, output_type="latent")
    torch.cuda.synchronize()
    pairs.clear()

    t0 = _event()
    adapter.run(pipe, cond, size=args.size, steps=args.steps, seed=0, output_type="latent")
    t1 = _event()
    torch.cuda.synchronize()
    total = t0.elapsed_time(t1)

    agg: dict[str, list[float]] = {}
    for s, e, label in pairs:
        slot = agg.setdefault(label, [0.0, 0])
        slot[0] += s.elapsed_time(e)
        slot[1] += 1

    print(f"\n{args.model} | preset {args.preset} | {args.size}px / {args.steps} step | "
          f"denoise 墙钟 {total:.0f} ms")
    for label, (ms, n) in sorted(agg.items(), key=lambda kv: -kv[1][0]):
        print(f"  {label:26s} {ms:8.0f} ms  {n:5d} calls  {ms / n:6.2f} ms/call")

    gemm_ms = agg.get("linear(total)", [0.0])[0]
    sdpa_ms = agg.get("sdpa", [0.0])[0]
    tokens = (args.size // 16) ** 2
    if gemm_ms:
        flops = gemm_flops(pipe.transformer, tokens) * args.steps
        print(f"\n  GEMM 吞吐            {gemm_ms:8.0f} ms  → {flops / gemm_ms * 1e3 / 1e12:5.1f} TFLOPS"
              f"（{flops / 1e12:.0f} TFLOP；本卡 cublas 上限 19.1–19.8）")
    if sdpa_ms:
        flops = sdpa_flops(tokens, args.steps)
        print(f"  SDPA 吞吐            {sdpa_ms:8.0f} ms  → {flops / sdpa_ms * 1e3 / 1e12:5.1f} TFLOPS"
              f"（{flops / 1e12:.1f} TFLOP）")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
