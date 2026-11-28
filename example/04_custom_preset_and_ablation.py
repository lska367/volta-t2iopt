"""案例 04：自定义 Preset (.toml)、代码/环境变量覆盖与消融实验配置。

演示内容：
1. 加载自定义 TOML 预设文件（`example/custom_preset.toml`）。
2. 使用 `cfg.with_overrides(enable=..., disable=...)` 在代码中临时开关单个 Pass。
3. 使用环境变量 `VOLTA_T2IOPT_DISABLE` / `VOLTA_T2IOPT_ENABLE` 在不改代码的情况下做 A/B 对比。
4. 对比内置消融档位（`noop` / `s2` / `s3` / `v100_sm70`）与自定义预设的执行计划。

运行方式：
    python example/04_custom_preset_and_ablation.py
    VOLTA_T2IOPT_DISABLE=decoder_fp16 python example/04_custom_preset_and_ablation.py
"""

from __future__ import annotations

import os
from pathlib import Path

import torch

import volta_t2iopt as vt

CUSTOM_TOML = Path(__file__).resolve().parent / "custom_preset.toml"


def main() -> None:
    print("=" * 68)
    print("1. 加载自定义 TOML 预设文件")
    print("=" * 68)
    custom_cfg = vt.OptimizerConfig.from_preset(str(CUSTOM_TOML), device="cuda")
    print(custom_cfg.describe())

    print("\n" + "=" * 68)
    print("2. 通过 with_overrides() 在代码中临时做 A/B 消融")
    print("=" * 68)
    ablation_cfg = vt.OptimizerConfig.from_preset("v100_sm70", device="cuda")
    ablation_cfg.with_overrides(disable=("decoder_fp16",))
    print("从 v100_sm70 临时关闭 decoder_fp16 后启用 Pass:", ablation_cfg.enabled_passes())
    print(ablation_cfg.describe())

    print("\n" + "=" * 68)
    print("3. 环境变量覆盖演示（VOLTA_T2IOPT_ENABLE / VOLTA_T2IOPT_DISABLE）")
    print("=" * 68)
    old_disable = os.environ.get("VOLTA_T2IOPT_DISABLE")
    try:
        os.environ["VOLTA_T2IOPT_DISABLE"] = "attn_fp16,decoder_fp16"
        env_cfg = vt.OptimizerConfig.from_preset("v100_sm70", device="cuda")
        print("设置 VOLTA_T2IOPT_DISABLE=attn_fp16,decoder_fp16 后的配置：")
        print(env_cfg.describe())
    finally:
        if old_disable is None:
            os.environ.pop("VOLTA_T2IOPT_DISABLE", None)
        else:
            os.environ["VOLTA_T2IOPT_DISABLE"] = old_disable

    print("\n" + "=" * 68)
    print("4. 一览内置消融档位 + 自定义档位的启用 Pass")
    print("=" * 68)
    presets = ["noop", "s2", "s3", "v100_sm70", str(CUSTOM_TOML)]
    print(f"{'Preset':<24} | {'Decoder dtype':<13} | Enabled Passes")
    print("-" * 68)
    for name in presets:
        cfg = vt.OptimizerConfig.from_preset(name, model_dtype=torch.bfloat16, device="cuda")
        label = Path(name).name if name.endswith(".toml") else name
        dec = str(cfg.effective_decoder_dtype()).replace("torch.", "")
        passes = ", ".join(cfg.enabled_passes()) or "(none)"
        print(f"{label:<24} | {dec:<13} | {passes}")


if __name__ == "__main__":
    main()
