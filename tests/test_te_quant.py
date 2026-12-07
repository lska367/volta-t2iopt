"""TE 量化（在线服务路径）：加载顺序、缓存复用、配置透传。

这三条都是踩过的坑：把 4-bit TE 提前加载会让 `hybrid_linear` 的权重转换 OOM，
而 `OptimizationSession` 会把那次失败降级成"跳过"（只打一行警告）—— 于是 DiT 静默
退回 bf16，每 forward 从 4470 ms 变成 7454 ms。所以顺序必须是 主干 → 打补丁 → 挂 TE。
"""

from __future__ import annotations

from pathlib import Path

import pytest

from volta_t2iopt import session as session_mod
from volta_t2iopt.engine.types import EngineConfig
from volta_t2iopt.models.base import GenerationConditions, ModelAdapter
from volta_t2iopt.models.qwen_image_21 import QwenImage21Adapter
from volta_t2iopt.runtime import loader


class _Recorder(ModelAdapter):
    name = "rec"

    def __init__(self, log: list) -> None:
        self.log = log

    def load(self, **kwargs):                       # noqa: D102
        self.log.append(("load", kwargs))
        return object()

    def attach_text_encoder(self, pipe, **kwargs):   # noqa: D102
        self.log.append(("attach", kwargs))
        return pipe

    def denoiser(self, pipe):                        # noqa: D102
        return None

    def decoder(self, pipe):                         # noqa: D102
        return None

    def encode(self, pipe, prompt, device="cuda", image=None, **kw):   # noqa: D102
        return GenerationConditions(prompt=prompt)

    def run(self, pipe, conditions, **kw):           # noqa: D102
        return []


def test_load_optimized_attaches_te_after_passes(monkeypatch):
    log: list = []
    adapter = _Recorder(log)
    monkeypatch.setattr(loader, "get_adapter", lambda model: adapter)
    # `load_optimized` 在函数体里 `from ..session import optimize`，所以补丁要打在 session 模块上
    monkeypatch.setattr(session_mod, "optimize",
                        lambda pipe, **kw: log.append(("optimize", {})))
    loader.load_optimized("whatever", preset="noop", text_encoder_quant="nf4", verbose=False)

    assert [step for step, _ in log] == ["load", "optimize", "attach"]
    load_kwargs = log[0][1]
    assert load_kwargs["with_text_encoder"] is False        # 主干阶段不加载 TE
    assert log[2][1]["quant"] == "nf4"


def test_load_optimized_keeps_plain_te_when_not_quantized(monkeypatch):
    log: list = []
    adapter = _Recorder(log)
    monkeypatch.setattr(loader, "get_adapter", lambda model: adapter)
    monkeypatch.setattr(session_mod, "optimize",
                        lambda pipe, **kw: log.append(("optimize", {})))
    loader.load_optimized("whatever", preset="noop", with_text_encoder=True, verbose=False)

    assert [step for step, _ in log] == ["load", "optimize"]
    assert log[0][1]["with_text_encoder"] is True


def test_engine_config_carries_text_encoder_quant(tmp_path: Path):
    toml = tmp_path / "e.toml"
    toml.write_text('[engine]\nmodel = "qwen-image-2.1-turbo"\ntext_encoder_quant = "nf4"\n')
    cfg = EngineConfig.from_toml(toml)
    assert cfg.text_encoder_quant == "nf4"
    assert cfg.to_dict()["text_encoder_quant"] == "nf4"


def test_attach_text_encoder_prefers_cached_quantized_dir(monkeypatch, tmp_path: Path):
    """第二次启动应复用落盘的 4-bit 权重（现量化 15 s vs 复用 5 s）。"""
    monkeypatch.setenv("VOLTA_T2IOPT_CACHE", str(tmp_path))
    cached = tmp_path / "qwen-image-2.1-turbo-te-nf4"
    cached.mkdir()
    (cached / "config.json").write_text("{}")

    from transformers import Qwen3VLForConditionalGeneration

    seen: dict = {}

    def fake_from_pretrained(path, **kwargs):
        seen["path"] = str(path)
        seen["kwargs"] = kwargs
        return object()

    monkeypatch.setattr(Qwen3VLForConditionalGeneration, "from_pretrained",
                        staticmethod(fake_from_pretrained))
    adapter = QwenImage21Adapter()
    adapter._last_root = tmp_path          # 假装主干从这里加载过
    pipe = type("P", (), {})()
    adapter.attach_text_encoder(pipe, quant="nf4", device="cpu", verbose=False)

    assert seen["path"] == str(cached)
    assert "quantization_config" not in seen["kwargs"]     # 复用时不重量化
    assert pipe.text_encoder is not None


def test_attach_text_encoder_rejects_unsupported_quant():
    adapter = QwenImage21Adapter()
    adapter._last_root = Path("/nonexistent")
    with pytest.raises(ValueError, match="nf4"):
        adapter.attach_text_encoder(object(), quant="int8", device="cpu", verbose=False)
