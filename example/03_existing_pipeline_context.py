"""案例 03：对已有 Diffusers Pipeline 无侵入接入（`with` 上下文管理器）。

演示内容：
当业务代码已经自行加载好了 `diffusers` pipeline 时，无需改用 `load_optimized()`，
直接使用 `with vt.optimize(pipe, preset="auto") as sess:` 即可：
- 进入 `with` 块时自动探测并应用适用的优化 Pass；
- 退出 `with` 块时（即使中途抛异常）自动完整回滚所有模块替换与全局状态。

运行方式：
    # 零模型权重演示（推荐先跑这个，CPU/GPU 均可运行）
    python example/03_existing_pipeline_context.py --demo

    # 在真实本地模型上运行
    python example/03_existing_pipeline_context.py --model z-image-turbo --size 512 --steps 4
"""

from __future__ import annotations

import argparse

import torch
import torch.nn as nn

import volta_t2iopt as vt
from volta_t2iopt.passes.hybrid_linear import HybridLinear


def count_linear_types(module: nn.Module) -> tuple[int, int]:
    n_linear = sum(1 for m in module.modules() if isinstance(m, nn.Linear))
    n_hybrid = sum(1 for m in module.modules() if isinstance(m, HybridLinear))
    return n_linear, n_hybrid


def run_demo_without_weights() -> None:
    """用轻量级模拟 Pipeline 演示 `with vt.optimize(...)` 的应用与自动回滚。"""

    class MockPipeline:
        """具备 transformer + vae 属性即可被 GenericAdapter 自动识别。"""

        def __init__(self) -> None:
            self.device = torch.device("cpu")
            self.transformer = nn.Sequential(
                nn.Linear(64, 128, dtype=torch.bfloat16),
                nn.SiLU(),
                nn.Linear(128, 64, dtype=torch.bfloat16),
            )
            self.vae = nn.Sequential(
                nn.Conv2d(4, 3, kernel_size=1, dtype=torch.bfloat16),
            )

    pipe = MockPipeline()
    # 模拟一张 Volta V100（sm_70），确保即使在无 GPU 或 Ampere 卡上也能看到完整 Pass 行为
    sim_v100 = vt.Capability(
        device_name="Tesla V100-PCIE-32GB (demo)",
        sm=70,
        memory_gib=32.0,
        torch_version=torch.__version__,
        arch_list=("sm_70",),
    )

    print("优化前 transformer 模块统计 (nn.Linear, HybridLinear):", count_linear_types(pipe.transformer))

    with vt.optimize(pipe, preset="auto", capability=sim_v100, device="cpu") as sess:
        print("\n=== 进入 with 上下文后 ===")
        print(sess.summary())
        print("优化中 transformer 模块统计 (nn.Linear, HybridLinear):", count_linear_types(pipe.transformer))

        x = torch.randn(2, 64, dtype=torch.bfloat16)
        with torch.no_grad():
            y = pipe.transformer(x)
        print(f"前向计算完成：output shape={tuple(y.shape)}, dtype={y.dtype}, finite={torch.isfinite(y).all().item()}")

    print("\n=== 退出 with 上下文后（自动回滚） ===")
    print("回滚后 transformer 模块统计 (nn.Linear, HybridLinear):", count_linear_types(pipe.transformer))


def run_with_real_pipeline(model: str, preset: str, size: int, steps: int) -> None:
    """对真实加载的 pipeline 使用 `with vt.optimize(pipe)`。"""
    pipe = vt.load_pipe(model, preset="noop")  # 模拟业务侧原本以默认/原始精度加载好的 pipeline

    with vt.optimize(pipe, preset=preset) as sess:
        print(sess.summary())
        res = vt.generate(
            pipe,
            sess.adapter,
            prompt="portrait",
            size=size,
            steps=steps,
            save=False,
        )
        print("优化推理耗时:", res.timing.summary_line())

    print("已退出 with 块，pipeline 已恢复至原始状态。")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="已有 pipeline 上下文管理器接入示例")
    parser.add_argument("--demo", action="store_true", help="使用内置轻量模拟 Pipeline 运行（无需模型权重）")
    parser.add_argument("--model", default="z-image-turbo", help="真实模型名称或路径")
    parser.add_argument("--preset", default="auto", help="优化预设")
    parser.add_argument("--size", type=int, default=512, help="图像尺寸")
    parser.add_argument("--steps", type=int, default=4, help="采样步数")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.demo:
        run_demo_without_weights()
    else:
        run_with_real_pipeline(args.model, args.preset, args.size, args.steps)


if __name__ == "__main__":
    main()
