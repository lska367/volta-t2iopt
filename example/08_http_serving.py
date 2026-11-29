"""案例 08：嵌入式启动 HTTP 推理服务并用 T2IClient 调用（零外部依赖）。

运行方式：
  python example/08_http_serving.py
"""

from __future__ import annotations

import json

import torch
import torch.nn as nn
from PIL import Image

import volta_t2iopt as vt


class _DemoPipe:
    def __init__(self) -> None:
        self.device = torch.device("cpu")
        self.transformer = nn.Sequential(nn.Linear(16, 16)).to(torch.bfloat16)
        self.vae = nn.Sequential(nn.Conv2d(3, 3, 1)).to(torch.bfloat16)
        self.text_encoder = nn.Linear(8, 8)

    def encode_prompt(self, prompt: str, device: str = "cpu", **_):
        return (torch.randn(1, 4, 16, dtype=torch.bfloat16),)

    def __call__(self, *, width: int = 256, height: int = 256, num_images_per_prompt: int = 1, **_):
        return ([Image.new("RGB", (width, height), color=(64, 180, 120))
                 for _ in range(num_images_per_prompt)],)


def main() -> None:
    cap = vt.Capability(device_name="Tesla V100-PCIE-32GB (simulated)", sm=70,
                        memory_gib=32.0, torch_version=torch.__version__, arch_list=("sm_70",))
    engine = vt.VoltaT2IEngine.from_pipe(_DemoPipe(), preset="auto", capability=cap, device="cpu")

    with vt.T2IServer(engine, host="127.0.0.1", port=0, log_requests=False) as server:
        client = vt.T2IClient(server.url)
        print("Server URL:", server.url)
        print("Health    :", json.dumps(client.health(), ensure_ascii=False))
        print("Models    :", json.dumps(client.models(), ensure_ascii=False))

        res = client.generate("a futuristic city on Volta GPU", width=256, height=256, steps=2, seed=7)
        img = res["pil_images"][0]
        print(f"Generated : {img.size} mode={img.mode} latency={res['timing']['total_ms']} ms")
        print("Metrics   :", json.dumps(client.metrics(), indent=2, ensure_ascii=False))

    engine.close()


if __name__ == "__main__":
    main()
