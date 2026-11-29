"""HTTP 推理服务与客户端集成测试（真实 localhost 临时端口，无需 GPU/权重）。"""

from __future__ import annotations

import base64
import io
import json
import urllib.error
import urllib.request

import pytest
import torch
import torch.nn as nn
from PIL import Image

from volta_t2iopt.capability import Capability
from volta_t2iopt.engine import EngineConfig, VoltaT2IEngine
from volta_t2iopt.serving import T2IClient, T2IServer


class _ServerFakePipe:
    def __init__(self) -> None:
        self.device = torch.device("cpu")
        self.transformer = nn.Sequential(nn.Linear(16, 16)).to(torch.bfloat16)
        self.vae = nn.Sequential(nn.Conv2d(3, 3, 1)).to(torch.bfloat16)
        self.text_encoder = nn.Linear(8, 8)

    def encode_prompt(self, prompt: str, device: str = "cpu", **_):
        return (torch.ones(1, 4, 16, dtype=torch.bfloat16),)

    def __call__(self, *, width: int = 256, height: int = 256, num_images_per_prompt: int = 1, **_):
        return ([Image.new("RGB", (width, height), color=(200, 100, 50))
                 for _ in range(num_images_per_prompt)],)


@pytest.fixture()
def running_server():
    cap = Capability(device_name="Tesla V100-PCIE-32GB", sm=70, memory_gib=32.0,
                     torch_version=torch.__version__, arch_list=("sm_70",))
    cfg = EngineConfig(model="generic", preset="auto", device="cpu", use_disk_embed_cache=False)
    engine = VoltaT2IEngine.from_pipe(_ServerFakePipe(), capability=cap, device="cpu", config=cfg)
    server = T2IServer(engine, host="127.0.0.1", port=0, log_requests=False).start()
    try:
        yield server, engine
    finally:
        server.shutdown()
        engine.close()


def test_http_endpoints_and_client(running_server):
    server, _ = running_server
    client = T2IClient(server.url)

    health = client.health()
    assert health["status"] == "ready" and health["sm"] == 70

    models = client.models()
    assert "z-image-turbo" in models["available_adapters"]
    assert "flux-schnell" in models["available_adapters"]
    assert "v100_sm70" in models["available_presets"]

    hw = client.hardware()
    assert hw["session"] is not None

    # 原生 /v1/generate (b64_json)
    res = client.generate("a red panda", width=192, height=128, steps=2, seed=42)
    assert res["width"] == 192 and res["height"] == 128 and res["seed"] == 42
    assert len(res["pil_images"]) == 1
    assert res["pil_images"][0].size == (192, 128)

    # 原生 /v1/generate (原始 PNG 二进制返回)
    req = urllib.request.Request(
        f"{server.url}/v1/generate",
        data=json.dumps({
            "prompt": "a red panda",
            "width": 128,
            "height": 128,
            "steps": 2,
            "seed": 11,
            "response_format": "png",
        }).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req) as resp:
        assert resp.status == 200
        assert resp.headers["Content-Type"] == "image/png"
        assert resp.headers["X-Cache-Hit"] == "true"
        img = Image.open(io.BytesIO(resp.read()))
        assert img.size == (128, 128)

    # OpenAI /v1/images/generations 兼容端点
    oai_req = urllib.request.Request(
        f"{server.url}/v1/images/generations",
        data=json.dumps({
            "prompt": "an astronaut on mars",
            "size": "256x192",
            "n": 2,
            "steps": 2,
            "response_format": "b64_json",
        }).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(oai_req) as resp:
        body = json.loads(resp.read().decode("utf-8"))
        assert len(body["data"]) == 2
        decoded = Image.open(io.BytesIO(base64.b64decode(body["data"][0]["b64_json"])))
        assert decoded.size == (256, 192)

    # 指标检查
    metrics = client.metrics()
    assert metrics["requests_total"] == 3
    assert metrics["images_generated"] == 4


def test_http_error_codes(running_server):
    server, _ = running_server

    # 400 参数校验失败
    bad_req = urllib.request.Request(
        f"{server.url}/v1/generate",
        data=json.dumps({"prompt": "", "width": 512, "height": 512}).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with pytest.raises(urllib.error.HTTPError) as exc_info:
        urllib.request.urlopen(bad_req)
    assert exc_info.value.code == 400

    # 404 未知路径
    with pytest.raises(urllib.error.HTTPError) as exc_info:
        urllib.request.urlopen(f"{server.url}/v1/does-not-exist")
    assert exc_info.value.code == 404
