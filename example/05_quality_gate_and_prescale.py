"""案例 05：在线预缩放防溢出原理演示 + 质量门限（Gate）验收。

无需下载任何模型权重，CPU 或 GPU 均可直接运行。

演示内容：
Part A — 为什么不能直接 `.half()`，以及 `HybridLinear` 的在线 2 的幂预缩放如何防溢出：
    模拟 DiT 中高幅值激活层（如 `noise_refiner.1.feed_forward.w2` 在 512px 下 |x|max ≈ 25000），
    在同一组输入和权重上对比：
    1. fp32 真值参考
    2. bf16 基线
    3. 裸转 fp16（直接溢出成 inf / nan）
    4. HybridLinear(prescale=True)（在线自动计算缩放指数 k，零溢出且相对误差约 1e-4）

Part B — 使用 `vt.check_gate()` 和 `vt.GateCriteria` 做自动化质量门限判定：
    演示如何用 SSIM、PSNR、latent relL2、延迟比以及非有限值检查产出 PASS/FAIL 报告。

运行方式：
    python example/05_quality_gate_and_prescale.py
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn

import volta_t2iopt as vt
from volta_t2iopt.passes.hybrid_linear import HybridLinear, required_k


def demo_prescale_overflow_protection() -> None:
    print("=" * 68)
    print("Part A：高幅值激活下的 fp16 溢出 vs HybridLinear 在线预缩放")
    print("=" * 68)

    torch.manual_seed(42)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    in_dim, out_dim, tokens = 1024, 512, 32

    # 构造接近真实 DiT 的 bf16 Linear 层，并模拟高幅值激活（使单行累加超过 fp16 上限 65504）
    linear_bf16 = nn.Linear(in_dim, out_dim, bias=True, device=device, dtype=torch.bfloat16)
    with torch.no_grad():
        linear_bf16.weight.mul_(2.0)
        # 模拟注意力输出投影中某通道同向累加导致输出 > 65504（真实 DiT 在 512px 下会触发的场景）
        linear_bf16.weight[0].abs_()
    x_bf16 = torch.randn(tokens, in_dim, device=device, dtype=torch.bfloat16) * 5000.0
    x_bf16[0] = x_bf16[0].abs()  # 使第 0 个 token 在第 0 输出通道上的点积累加远超 65504

    hybrid = HybridLinear(
        linear_bf16.weight,
        linear_bf16.bias,
        out_limit=50000.0,
        prescale=True,
        k_max=20,
    ).to(device)

    with torch.no_grad():
        # 1. fp32 真值
        y_fp32 = nn.functional.linear(x_bf16.float(), linear_bf16.weight.float(), linear_bf16.bias.float())
        # 2. bf16 基线
        y_bf16 = linear_bf16(x_bf16)
        # 3. 裸 fp16（直接 .half()）
        y_naive_fp16 = nn.functional.linear(
            x_bf16.half(), linear_bf16.weight.half(), linear_bf16.bias.half()
        )
        # 4. volta-t2iopt HybridLinear（在线预缩放 + fp16 GEMM + fp32 累加）
        y_hybrid = hybrid(x_bf16)

    amax_x = float(x_bf16.abs().max().item())
    k = required_k(amax_x, hybrid.rowsum, out_limit=hybrid.out_limit, k_max=hybrid.k_max)
    print(f"运行设备          : {device}")
    print(f"输入 |x|max       : {amax_x:.1f}")
    print(f"权重 ∞-范数 rowsum: {hybrid.rowsum:.1f}")
    print(f"在线推导缩放指数 k: {k} (即先乘 2^-{k}，累加后再乘 2^{k})\n")

    rows = [
        ("bf16 基线", y_bf16),
        ("裸转 fp16 (.half)", y_naive_fp16),
        ("HybridLinear", y_hybrid),
    ]
    print(f"{'路径':<20} | {'是否有限':<8} | {'输出 |max|':>12} | {'vs fp32 relL2':>14}")
    print("-" * 64)
    for name, y in rows:
        finite = bool(torch.isfinite(y).all().item())
        ymax = float(y.float().abs().max().item()) if finite else float("inf")
        err = vt.rel_l2(y, y_fp32) if finite else float("nan")
        print(f"{name:<20} | {str(finite):<8} | {ymax:>12.1f} | {err:>14.3e}")


def demo_quality_gate() -> None:
    print("\n" + "=" * 68)
    print("Part B：使用 check_gate() 执行自动化质量与延迟门限判定")
    print("=" * 68)

    rng = np.random.default_rng(0)
    # 构造一张平滑渐变测试图作为 fp32 真值参考（shape: H, W, 3，范围 [0, 1]）
    grid = np.linspace(0.0, 1.0, 128, dtype=np.float32)
    yy, xx = np.meshgrid(grid, grid)
    ref_img = np.stack([xx, yy, 0.5 * (xx + yy)], axis=-1)
    ref_latent = torch.randn(1, 16, 16, 16)

    # 候选 1：高质量且明显提速（应 PASS）
    good_img = np.clip(ref_img + rng.normal(0.0, 0.003, size=ref_img.shape).astype(np.float32), 0.0, 1.0)
    good_latent = ref_latent + 0.02 * torch.randn_like(ref_latent)

    # 候选 2：出现画质明显劣化（应 FAIL）
    bad_img = np.clip(ref_img + rng.normal(0.0, 0.15, size=ref_img.shape).astype(np.float32), 0.0, 1.0)
    bad_latent = ref_latent + 0.30 * torch.randn_like(ref_latent)

    baseline = dict(image=ref_img, latents=ref_latent, timing=dict(ms_per_fwd=24879.0))
    cand_good = dict(image=good_img, latents=good_latent, timing=dict(ms_per_fwd=4668.0))
    cand_bad = dict(image=bad_img, latents=bad_latent, timing=dict(ms_per_fwd=4668.0))

    criteria = vt.GateCriteria(
        min_ssim=0.98,
        max_latency_ratio=0.5,  # 要求每 forward 耗时 <= 基线的 50%
        reference="fp32",
    )

    print("\n--- 候选 1（高质量 + 5.3× 提速） ---")
    gate_good = vt.check_gate(baseline, cand_good, criteria=criteria)
    print(gate_good.format())

    print("\n--- 候选 2（噪声过大，触发画质门限失败） ---")
    gate_bad = vt.check_gate(baseline, cand_bad, criteria=criteria)
    print(gate_bad.format())


def main() -> None:
    demo_prescale_overflow_protection()
    demo_quality_gate()


if __name__ == "__main__":
    main()
