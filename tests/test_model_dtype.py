"""模型加载精度（`--model-dtype`）与条件张量精度的一致性。

这条链路修的是一个真实的口径缺口：`validate --path <fp32 目录> --preset noop` 曾经
**并不会真的跑 fp32** —— `load_optimized()` 用适配器原生精度覆盖了 preset，
`prepare_conditions()` 又恒按原生精度造条件张量（fp32 权重 × bf16 输入会直接 dtype 报错）。
所以历史文档里"对 fp32 真值 SSIM"那条结论用 CLI 复现不出来。
"""

from __future__ import annotations

import types

import pytest
import torch

from volta_t2iopt.config import OptimizerConfig
from volta_t2iopt.runtime import cache


class FakeAdapter:
    name = "fake"
    native_dtype = torch.bfloat16


def _pipe(dtype: torch.dtype):
    denoiser = torch.nn.Linear(4, 4).to(dtype)
    return types.SimpleNamespace(transformer=denoiser, vae=None)


# ------------------------------------------------------------ 精度跟随模型

def test_conditions_follow_loaded_model_dtype():
    adapter = FakeAdapter()
    for dtype in (torch.bfloat16, torch.float16, torch.float32):
        assert cache.pipe_model_dtype(_pipe(dtype), adapter) is dtype


def test_pipe_dtype_falls_back_to_adapter_when_model_is_empty():
    adapter = FakeAdapter()
    empty = types.SimpleNamespace(transformer=torch.nn.Module(), vae=None)
    assert cache.pipe_model_dtype(empty, adapter) is torch.bfloat16


def test_prepare_conditions_requests_pipe_dtype(monkeypatch):
    adapter = FakeAdapter()
    seen: dict = {}

    def fake_load(adapter, prompt, *, dtype=None, device="cuda"):
        seen["dtype"] = dtype
        return cache.GenerationConditions(prompt=prompt)

    monkeypatch.setattr(cache, "load_conditions", fake_load)
    cache.prepare_conditions(_pipe(torch.float32), adapter, "portrait")
    assert seen["dtype"] is torch.float32


# ------------------------------------------------------------ 缓存跨精度回退

def _write_cache(root, adapter_name: str, dtype: torch.dtype, dtype_tag: str) -> None:
    path = root / f"{adapter_name}-cache" / f"prompt_embeds_{dtype_tag}.pt"
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"prompts": {"portrait": "portrait"},
                "embeds": {"portrait": dict(tensors=[torch.ones(2, 3, dtype=dtype)],
                                            extras={})}}, path)


def test_missing_fp32_cache_upcasts_from_bf16(monkeypatch, tmp_path):
    monkeypatch.setenv("VOLTA_T2IOPT_CACHE", str(tmp_path))
    monkeypatch.setattr(cache, "_CAST_NOTICE", set())
    _write_cache(tmp_path, "fake", torch.bfloat16, "bf16")

    cond = cache.load_conditions(FakeAdapter(), "portrait", dtype=torch.float32, device="cpu")
    assert cond.tensors[0].dtype is torch.float32
    assert cond.tensors[0].device.type == "cpu"
    assert torch.equal(cond.tensors[0], torch.ones(2, 3, dtype=torch.float32))


def test_same_dtype_cache_is_used_verbatim(monkeypatch, tmp_path):
    monkeypatch.setenv("VOLTA_T2IOPT_CACHE", str(tmp_path))
    monkeypatch.setattr(cache, "_CAST_NOTICE", set())
    _write_cache(tmp_path, "fake", torch.bfloat16, "bf16")

    cond = cache.load_conditions(FakeAdapter(), "portrait", dtype=torch.bfloat16, device="cpu")
    assert cond.tensors[0].dtype is torch.bfloat16
    assert cache._CAST_NOTICE == set()          # 没有回退，不该有提示


def test_no_cache_at_all_still_raises(monkeypatch, tmp_path):
    monkeypatch.setenv("VOLTA_T2IOPT_CACHE", str(tmp_path))
    with pytest.raises(FileNotFoundError):
        cache.load_conditions(FakeAdapter(), "portrait", dtype=torch.float32)


# ------------------------------------------------------------ 配置层

def test_model_dtype_override_beats_preset():
    cfg = OptimizerConfig.from_preset("v100_sm70", model_dtype="float32")
    assert cfg.model_dtype is torch.float32


def test_fp32_model_dtype_skips_fp16_passes():
    """fp32 真值参考不该被任何"迁到 fp16"的 pass 碰到。"""
    from tests.test_passes import make_ctx
    from volta_t2iopt.passes.attn_fp16 import AttentionFp16Pass
    from volta_t2iopt.passes.hybrid_linear import HybridLinearPass

    model = torch.nn.Linear(8, 4).to(torch.float32)
    ctx = make_ctx(model, sm=70)
    ctx.model_dtype = torch.float32
    for cls in (HybridLinearPass, AttentionFp16Pass):
        ok, reason = cls(ctx).applicable()
        assert not ok, cls.__name__
        assert "float32" in reason
