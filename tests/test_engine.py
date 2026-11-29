"""推理引擎单元测试：配置、请求校验、LRU 缓存、调度器、VAE 显存 Pass、新适配器与完整引擎生命周期。"""

from __future__ import annotations

import base64
import threading
import time
from pathlib import Path

import pytest
import torch
import torch.nn as nn
from PIL import Image

import volta_t2iopt as vt
from volta_t2iopt.capability import Capability
from volta_t2iopt.engine import (
    EngineConfig,
    EngineNotLoadedError,
    GenerationRequest,
    InferenceScheduler,
    PromptEmbedCache,
    QueueFullError,
    RequestValidationError,
    VoltaT2IEngine,
)
from volta_t2iopt.models import FluxAdapter, GenerationConditions, SD3Adapter, get_adapter
from volta_t2iopt.passes.hybrid_linear import HybridLinear
from volta_t2iopt.passes.vae_memory import VaeMemoryPass


class _FakeVAE(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.conv = nn.Conv2d(3, 3, 1).to(torch.bfloat16)
        self.use_slicing = False
        self.use_tiling = False

    def enable_slicing(self) -> None:
        self.use_slicing = True

    def disable_slicing(self) -> None:
        self.use_slicing = False

    def enable_tiling(self) -> None:
        self.use_tiling = True

    def disable_tiling(self) -> None:
        self.use_tiling = False

    def decode(self, z):
        return z


class _FakePipe:
    def __init__(self) -> None:
        self.device = torch.device("cpu")
        self.transformer = nn.Sequential(nn.Linear(16, 16), nn.Linear(16, 16)).to(torch.bfloat16)
        self.vae = _FakeVAE()
        self.text_encoder = nn.Linear(8, 8)
        self.encode_calls = 0
        self.last_kwargs: dict = {}

    def encode_prompt(self, prompt: str, device: str = "cpu", **_):
        self.encode_calls += 1
        return (torch.ones(1, 4, 16, dtype=torch.bfloat16),)

    def __call__(self, *, width: int = 512, height: int = 512, num_inference_steps: int = 2,
                 num_images_per_prompt: int = 1, output_type: str = "pil",
                 callback_on_step_end=None, **kwargs):
        self.last_kwargs = dict(width=width, height=height, steps=num_inference_steps,
                                num_images=num_images_per_prompt, output_type=output_type, **kwargs)
        for step in range(num_inference_steps):
            if callback_on_step_end is not None:
                callback_on_step_end(self, step, step, {"latents": torch.zeros(1, 4, 8, 8)})
        if output_type == "latent":
            return (torch.zeros(num_images_per_prompt, 4, height // 8, width // 8),)
        imgs = [Image.new("RGB", (width, height), color=(10, 20, 30))
                for _ in range(num_images_per_prompt)]
        return (imgs,)


def _volta_cap() -> Capability:
    return Capability(device_name="Tesla V100-PCIE-32GB", sm=70, memory_gib=32.0,
                      torch_version=torch.__version__, arch_list=("sm_70",))


def test_engine_config_from_shipped_toml():
    cfg_path = Path(__file__).resolve().parent.parent / "configs" / "engine_v100.toml"
    cfg = EngineConfig.from_toml(cfg_path)
    assert cfg.model == "z-image-turbo"
    assert cfg.preset == "auto"
    assert cfg.enable_vae_slicing is True
    assert cfg.max_queue_size == 32


def test_generation_request_validation():
    req = GenerationRequest.from_dict({"prompt": "a cat", "size": "768x512", "steps": 4})
    assert req.validate() == (768, 512, 4)

    with pytest.raises(RequestValidationError):
        GenerationRequest(prompt="   ").validate()
    with pytest.raises(RequestValidationError):
        GenerationRequest(prompt="ok", width=510, height=512).validate()
    with pytest.raises(RequestValidationError):
        GenerationRequest(prompt="ok", steps=0).validate()
    with pytest.raises(RequestValidationError):
        GenerationRequest(prompt="ok", num_images=99).validate()


def test_prompt_embed_cache_lru_and_stats():
    cache = PromptEmbedCache(max_size=2)
    c1 = GenerationConditions(prompt="p1", tensors=[torch.ones(1, 4)])
    c2 = GenerationConditions(prompt="p2", tensors=[torch.ones(1, 4) * 2])
    c3 = GenerationConditions(prompt="p3", tensors=[torch.ones(1, 4) * 3])

    assert cache.get("m", "bfloat16", "p1") is None
    cache.put("m", "bfloat16", "p1", c1)
    cache.put("m", "bfloat16", "p2", c2)
    # 命中 p1 使其成为最近使用，随后放入 p3 应淘汰 p2
    assert cache.get("m", "bfloat16", "p1") is not None
    cache.put("m", "bfloat16", "p3", c3)
    assert cache.get("m", "bfloat16", "p2") is None
    assert cache.get("m", "bfloat16", "p1") is not None
    st = cache.stats()
    assert st["size"] == 2 and st["hits"] == 2 and st["misses"] == 2


def test_scheduler_fifo_and_queue_full():
    sched = InferenceScheduler(max_queue_size=1)
    sched.start()
    gate = threading.Event()
    order: list[int] = []

    def slow_job(_wait_ms):
        gate.wait(timeout=2.0)
        order.append(1)
        return "first"

    def second_job(_wait_ms):
        order.append(2)
        return "second"

    try:
        f1 = sched.submit(slow_job)
        time.sleep(0.05)  # 让 worker 取出第一个任务并阻塞在 gate
        f2 = sched.submit(second_job)  # 占满 max_queue_size=1
        with pytest.raises(QueueFullError):
            sched.submit(second_job)
        gate.set()
        assert f1.result(timeout=2.0) == "first"
        assert f2.result(timeout=2.0) == "second"
        assert order == [1, 2]
        assert sched.stats()["rejected"] == 1
    finally:
        sched.shutdown()


def test_new_adapters_registered():
    assert isinstance(get_adapter("flux"), FluxAdapter)
    assert isinstance(get_adapter("flux-schnell"), FluxAdapter)
    assert isinstance(get_adapter("sd3"), SD3Adapter)
    assert isinstance(get_adapter("sd3.5"), SD3Adapter)


def test_engine_from_pipe_full_lifecycle(tmp_path: Path):
    pipe = _FakePipe()
    cfg = EngineConfig(
        model="generic",
        preset="auto",
        device="cpu",
        use_disk_embed_cache=False,
        enable_vae_slicing=True,
        enable_vae_tiling=True,
        offload_text_encoder=True,
    )
    engine = VoltaT2IEngine.from_pipe(pipe, capability=_volta_cap(), device="cpu", config=cfg)
    try:
        assert engine.is_loaded
        assert engine.health()["status"] == "ready"
        # Volta 自动开启 hybrid_linear + decoder_fp16 + vae_memory
        assert any(isinstance(m, HybridLinear) for m in pipe.transformer.modules())
        assert pipe.vae.use_slicing is True
        assert pipe.vae.use_tiling is True

        # 第一次生成：未命中缓存，走 TE
        r1 = engine.generate("hello volta", width=256, height=192, steps=3, seed=7)
        assert r1.width == 256 and r1.height == 192 and r1.steps == 3 and r1.seed == 7
        assert r1.cache_hit is False
        assert pipe.encode_calls == 1
        assert r1.image.size == (256, 192)
        saved = r1.save(tmp_path / "out.png")
        assert saved == [tmp_path / "out.png"] and saved[0].exists()

        # 第二次相同 prompt：命中 L1 内存缓存
        r2 = engine.generate("hello volta", width=256, height=192, steps=2, seed=8, output_type="base64")
        assert r2.cache_hit is True
        assert pipe.encode_calls == 1
        assert isinstance(r2.image, str) and len(base64.b64decode(r2.image)) > 0

        # 批量推理
        batch = engine.generate_batch([
            GenerationRequest(prompt="p_a", width=128, height=128, steps=2, seed=1, output_type="png_bytes"),
            GenerationRequest(prompt="p_b", width=128, height=128, steps=2, seed=2, output_type="latent"),
        ])
        assert len(batch) == 2
        assert isinstance(batch[0].image, bytes)
        assert torch.is_tensor(batch[1].image)

        # Warmup 不计入 requests_total
        w_ms = engine.warmup(size=128, steps=1, prompt="hello volta")
        assert w_ms >= 0.0

        m = engine.metrics()
        assert m["requests_total"] == 4
        assert m["requests_succeeded"] == 4
        assert m["prompt_cache"]["hits"] >= 1
        assert "p50_ms" in m["latency"]
    finally:
        engine.close()

    assert not engine.is_loaded
    assert pipe.vae.use_slicing is False
    assert pipe.vae.use_tiling is False
    assert not any(isinstance(m, HybridLinear) for m in pipe.transformer.modules())
    with pytest.raises(EngineNotLoadedError):
        engine.generate("after close")


def test_cli_infer_and_serve_parsers():
    from volta_t2iopt.cli import COMMANDS
    assert "infer" in COMMANDS and "serve" in COMMANDS
    assert vt.VoltaT2IEngine is VoltaT2IEngine
    assert vt.InferenceEngine is VoltaT2IEngine
