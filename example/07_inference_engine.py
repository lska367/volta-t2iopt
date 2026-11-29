"""案例 07：使用 VoltaT2IEngine 执行文生图推理（含单张、批量、LRU 缓存与指标观测）。

运行方式：
  # 零模型权重冒烟模式（使用内置轻量 Mock Pipeline，无需 GPU/权重）
  python example/07_inference_engine.py --mock

  # 真机 V100 推理模式（需要本地 z-image-turbo 缓存）
  python example/07_inference_engine.py --model z-image-turbo --preset auto --size 512 --steps 2
"""

from __future__ import annotations

import argparse
import json

import torch
import torch.nn as nn
from PIL import Image

import volta_t2iopt as vt


class _MockPipe:
    """仅用于无权重演示引擎生命周期与 Volta Pass 编排的最小 Pipeline。"""

    def __init__(self) -> None:
        self.device = torch.device("cpu")
        self.transformer = nn.Sequential(nn.Linear(16, 16), nn.Linear(16, 16)).to(torch.bfloat16)
        self.vae = nn.Sequential(nn.Conv2d(3, 3, 1)).to(torch.bfloat16)
        self.text_encoder = nn.Linear(8, 8)

    def encode_prompt(self, prompt: str, device: str = "cpu", **_):
        return (torch.randn(1, 4, 16, dtype=torch.bfloat16),)

    def __call__(self, *, width: int = 512, height: int = 512, num_images_per_prompt: int = 1, **_):
        imgs = [Image.new("RGB", (width, height), color=(32, 128, 224))
                for _ in range(num_images_per_prompt)]
        return (imgs,)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mock", action="store_true", help="无需模型权重，用 Mock Pipeline 演示")
    ap.add_argument("--model", default="z-image-turbo")
    ap.add_argument("--preset", default="auto")
    ap.add_argument("--size", type=int, default=512)
    ap.add_argument("--steps", type=int, default=2)
    args = ap.parse_args()

    if args.mock:
        cap = vt.Capability(device_name="Tesla V100-PCIE-32GB (simulated)", sm=70,
                            memory_gib=32.0, torch_version=torch.__version__, arch_list=("sm_70",))
        engine = vt.VoltaT2IEngine.from_pipe(_MockPipe(), preset="auto", capability=cap, device="cpu")
    else:
        cfg = vt.EngineConfig(model=args.model, preset=args.preset, enable_vae_slicing=True)
        engine = vt.VoltaT2IEngine(cfg).load()

    try:
        print("=== 优化会话摘要 ===")
        print(engine.optimization_summary())

        print("\n=== 1. 单张生成 ===")
        r1 = engine.generate("portrait", width=args.size, height=args.size, steps=args.steps, seed=42)
        print(f"req={r1.request_id} size={r1.width}x{r1.height} cache_hit={r1.cache_hit} "
              f"| {r1.timing.summary_line()}")

        print("\n=== 2. 相同 Prompt 第二次生成（命中 L1 LRU 缓存） ===")
        r2 = engine.generate("portrait", width=args.size, height=args.size, steps=args.steps, seed=43)
        print(f"req={r2.request_id} cache_hit={r2.cache_hit} | {r2.timing.summary_line()}")

        print("\n=== 3. 引擎运行指标 ===")
        print(json.dumps(engine.metrics(), indent=2, ensure_ascii=False))
    finally:
        engine.close()


if __name__ == "__main__":
    main()
