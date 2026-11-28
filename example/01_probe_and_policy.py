"""案例 01：硬件能力探测与自动策略推导（无需模型权重，秒级可运行）。

演示内容：
1. 使用 `vt.probe()` 探测本机 GPU 的架构、Tensor Core 能力与实测 GEMM / SDPA 吞吐。
2. 使用 `vt.OptimizerConfig.from_preset("auto")` 查看本机针对不同模型精度（bf16 vs fp16）的自动决策。
3. 通过构造模拟 `Capability` 对象，对比 Volta (sm_70) 与 Ampere (sm_80) 上的策略差异。

运行方式：
    python example/01_probe_and_policy.py
    python example/01_probe_and_policy.py --no-measure   # 跳过微基准实测，毫秒级完成
"""

from __future__ import annotations

import argparse

import torch

import volta_t2iopt as vt


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="硬件能力探测与自动策略示例")
    parser.add_argument("--device", default="cuda", help="CUDA 设备，例如 cuda 或 cuda:0")
    parser.add_argument(
        "--no-measure",
        action="store_true",
        help="只读取静态硬件属性，不运行 GEMM/SDPA 微基准",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    print("=" * 68)
    print("1. 探测当前机器 GPU 能力")
    print("=" * 68)
    if torch.cuda.is_available():
        cap = vt.probe(device=args.device, measure=not args.no_measure)
        print(cap.summary())

        print("\n--- 本机 auto 策略：针对 bf16-native 模型（如 Z-Image-Turbo） ---")
        cfg_bf16 = vt.OptimizerConfig.from_preset(
            "auto", capability=cap, model_dtype=torch.bfloat16, device=args.device
        )
        print(cfg_bf16.describe())

        print("\n--- 本机 auto 策略：针对 fp16-native 模型（如 SDXL-Turbo） ---")
        cfg_fp16 = vt.OptimizerConfig.from_preset(
            "auto", capability=cap, model_dtype=torch.float16, device=args.device
        )
        print(cfg_fp16.describe())
    else:
        print("当前环境未检测到 CUDA GPU，跳过真机探测，以下演示离线策略推导。")

    print("\n" + "=" * 68)
    print("2. 离线对比不同架构（Volta sm_70 vs Ampere sm_80）的自动策略")
    print("=" * 68)
    simulated_gpus = [
        vt.Capability(
            device_name="Tesla V100-PCIE-32GB (simulated)",
            sm=70,
            memory_gib=32.0,
            torch_version=torch.__version__,
            arch_list=("sm_70",),
        ),
        vt.Capability(
            device_name="NVIDIA A100-SXM4-80GB (simulated)",
            sm=80,
            memory_gib=80.0,
            torch_version=torch.__version__,
            arch_list=("sm_80",),
        ),
    ]
    for sim_cap in simulated_gpus:
        cfg = vt.OptimizerConfig.from_preset(
            "auto", capability=sim_cap, model_dtype=torch.bfloat16, device="cuda"
        )
        print(f"\n[{sim_cap.device_name}]")
        print(cfg.describe())


if __name__ == "__main__":
    main()
