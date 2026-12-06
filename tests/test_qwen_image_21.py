"""Qwen-Image-2.1-Turbo 适配器的 CPU 单元测试（无需下载模型权重）。"""

from __future__ import annotations

import json
import types
from pathlib import Path

import pytest
import torch
import torch.nn as nn
from diffusers import (
    AutoencoderKLQwenImage21,
    FlowMatchEulerDiscreteScheduler,
    QwenImage21Pipeline,
    QwenImage21Transformer2DModel,
)
from PIL import Image

import volta_t2iopt as vt
from volta_t2iopt.capability import Capability
from volta_t2iopt.models import QwenImage21Adapter, detect_adapter, get_adapter
from volta_t2iopt.models.base import GenerationConditions
from volta_t2iopt.passes.hybrid_linear import HybridLinear
from volta_t2iopt.runtime import cache as rt_cache


class _FakeBatch(dict):
    def __getattr__(self, name: str):
        try:
            return self[name]
        except KeyError as exc:
            raise AttributeError(name) from exc

    def to(self, device):
        return _FakeBatch({k: (v.to(device) if torch.is_tensor(v) else v) for k, v in self.items()})


class _FakeProcessor:
    def __init__(self) -> None:
        self.tokenizer = types.SimpleNamespace(encode=lambda s: [151655])

    def apply_chat_template(self, messages, tokenize=True, return_dict=False):
        return [[1, 2, 3]]

    def __call__(self, *, text, padding=True, padding_side="left", return_tensors="pt", images=None):
        bsz = len(text)
        # 无图：固定 7 个 token（前 3 个会被 `_drop_idx` 丢掉）。
        # 有图：Qwen3-VL 的 patch=16、merge=2 → 每个 `<|image_pad|>` 覆盖 32×32 像素，
        # 而每个 image slot 在 DiT 侧再展开成 2×2 个 latent token。数量必须和参考图尺寸对得上，
        # 否则 transformer 里 `joint[:, image_pad_mask] = hidden_states` 会形状不匹配。
        n_pads = 1
        if images is not None:
            w, h = images[0].size
            n_pads = max(1, (h // 32) * (w // 32))
        seq = 6 + n_pads
        ids = torch.full((bsz, seq), 10, dtype=torch.long)
        if images is not None:
            ids[:, 3:3 + n_pads] = 151655
        mask = torch.ones((bsz, seq), dtype=torch.long)
        return _FakeBatch(input_ids=ids, attention_mask=mask)


class _FakeQwen3VL(nn.Module):
    def __init__(self, hidden_size: int = 32) -> None:
        super().__init__()
        self.proj = nn.Linear(1, hidden_size).to(torch.bfloat16)
        self.model = types.SimpleNamespace(
            language_model=types.SimpleNamespace(norm=nn.Identity())
        )

    @property
    def device(self) -> torch.device:
        return self.proj.weight.device

    @property
    def dtype(self) -> torch.dtype:
        return self.proj.weight.dtype

    def forward(self, input_ids, attention_mask=None, output_hidden_states=True, **_):
        bsz, seq = input_ids.shape
        h = torch.ones((bsz, seq, self.proj.out_features), device=input_ids.device,
                       dtype=self.proj.weight.dtype) * 0.1
        return types.SimpleNamespace(hidden_states=[h])


def _tiny_qwen21_pipe(*, with_te: bool = True, dtype: torch.dtype = torch.bfloat16,
                      decoder_dtype: torch.dtype | None = None,
                      sample_sigmas: list[float] | None = None) -> QwenImage21Pipeline:
    scheduler = FlowMatchEulerDiscreteScheduler(
        base_image_seq_len=256,
        base_shift=0.5,
        max_image_seq_len=8192,
        max_shift=0.9,
        num_train_timesteps=1000,
        shift=1.0,
        time_shift_type="exponential",
        use_dynamic_shifting=False,
    )
    transformer = QwenImage21Transformer2DModel(
        patch_size=1,
        in_channels=4,
        out_channels=4,
        num_layers=1,
        attention_head_dim=16,
        num_attention_heads=2,
        context_in_dim=32,
        mlp_ratio=2,
        axes_dims_rope=(4, 6, 6),
    ).to(dtype)
    vae = AutoencoderKLQwenImage21(
        base_dim=16,
        decoder_base_dim=16,
        dim_mult=[1, 2, 4, 8, 8],
        z_dim=4,
        in_channels=4,
        out_channels=4,
        num_res_blocks=1,
        latents_mean=[0.0] * 4,
        latents_std=[1.0] * 4,
        temperal_downsample=[False, True, True, True],
    ).to(decoder_dtype or dtype)
    te = _FakeQwen3VL(hidden_size=32) if with_te else None
    if sample_sigmas is None:
        sample_sigmas = [1.0, 0.95, 0.9, 0.85, 0.8, 0.7, 0.55, 0.35]
    pipe = QwenImage21Pipeline(
        scheduler=scheduler,
        vae=vae,
        text_encoder=te,
        processor=_FakeProcessor(),
        transformer=transformer,
        sample_sigmas=sample_sigmas,
    )
    pipe.set_progress_bar_config(disable=True)
    return pipe


def _volta_cap() -> Capability:
    return Capability(
        device_name="Tesla V100-PCIE-32GB",
        sm=70,
        memory_gib=32.0,
        torch_version=torch.__version__,
        arch_list=("sm_70",),
    )


def test_registry_and_detection(tmp_path: Path):
    for alias in ("qwen-image-2.1-turbo", "qwen-image-2.1", "qwen2.1", "qwenimage21"):
        assert isinstance(get_adapter(alias), QwenImage21Adapter)

    (tmp_path / "model_index.json").write_text(
        json.dumps({"_class_name": "QwenImage21Pipeline"})
    )
    assert isinstance(get_adapter(str(tmp_path)), QwenImage21Adapter)

    pipe = _tiny_qwen21_pipe(with_te=False)
    adapter = detect_adapter(pipe)
    assert isinstance(adapter, QwenImage21Adapter)
    assert adapter.denoiser(pipe) is pipe.transformer
    assert adapter.decoder(pipe) is pipe.vae
    assert adapter.default_steps == 8
    assert adapter.default_guidance == 1.0
    assert adapter.size_multiple == 32


def test_load_local_dir_skips_or_offloads_te(monkeypatch, tmp_path: Path):
    pipe_src = _tiny_qwen21_pipe(with_te=False)
    pipe_src.transformer.save_pretrained(tmp_path / "transformer")
    pipe_src.vae.save_pretrained(tmp_path / "vae")
    pipe_src.scheduler.save_pretrained(tmp_path / "scheduler")
    (tmp_path / "model_index.json").write_text(
        json.dumps({"_class_name": "QwenImage21Pipeline", "sample_sigmas": [1.0, 0.7, 0.4]})
    )

    from transformers import Qwen3VLForConditionalGeneration, Qwen3VLProcessor

    monkeypatch.setattr(Qwen3VLProcessor, "from_pretrained", staticmethod(lambda *a, **kw: _FakeProcessor()))
    te_mock = _FakeQwen3VL(32)
    monkeypatch.setattr(Qwen3VLForConditionalGeneration, "from_pretrained",
                        staticmethod(lambda *a, **kw: te_mock))

    adapter = QwenImage21Adapter()
    p_no_te = adapter.load(path=tmp_path, device="cpu", with_text_encoder=False, verbose=False)
    assert p_no_te.text_encoder is None
    assert p_no_te.processor is not None
    assert p_no_te.config.sample_sigmas == [1.0, 0.7, 0.4]

    p_with_te = adapter.load(path=tmp_path, device="cpu", with_text_encoder=True, verbose=False)
    assert p_with_te.text_encoder is te_mock


def test_encode_run_and_steps_override():
    pipe = _tiny_qwen21_pipe(with_te=True)
    adapter = QwenImage21Adapter()
    cond = adapter.encode(pipe, "a cinematic cat", device="cpu")
    assert cond.prompt == "a cinematic cat"
    assert len(cond.tensors) == 1 and cond.tensors[0].shape == (1, 4, 32)

    # 默认 8 步走 sample_sigmas
    seen_steps = []
    imgs = adapter.run(
        pipe, cond, size=64, steps=8, seed=42, output_type="latent",
        callback=lambda _p, i, _t, kw: (seen_steps.append(i), kw)[1],
    )
    assert len(seen_steps) == 8
    assert torch.is_tensor(imgs[0])

    # 非 8 步（如预热 1 步 / fp32 对拍 2 步）显式覆盖 sigmas
    seen_steps_2 = []
    imgs2 = adapter.run(
        pipe, cond, size=64, steps=2, seed=42, output_type="pil",
        callback=lambda _p, i, _t, kw: (seen_steps_2.append(i), kw)[1],
    )
    assert len(seen_steps_2) == 2
    assert isinstance(imgs2[0], Image.Image) and imgs2[0].size == (64, 64)

    # true_cfg_scale > 1 + negative_prompt_embeds 透传
    neg = adapter.encode(pipe, "blurry", device="cpu")
    cond.extras["negative_prompt_embeds"] = neg.tensors[0]
    imgs_cfg = adapter.run(pipe, cond, size=64, steps=2, seed=42, guidance_scale=2.0)
    assert isinstance(imgs_cfg[0], Image.Image) and imgs_cfg[0].size == (64, 64)


def test_is_hub_repo_id_detection(tmp_path: Path):
    from volta_t2iopt.models.qwen_image_21 import _is_hub_repo_id

    assert _is_hub_repo_id("Qwen/Qwen-Image-2.1-Turbo") is True
    assert _is_hub_repo_id("./local/missing") is False
    assert _is_hub_repo_id("/abs/missing") is False
    assert _is_hub_repo_id("~/models/qwen") is False
    assert _is_hub_repo_id("local_dir") is False
    existing = tmp_path / "Qwen" / "Qwen-Image-2.1-Turbo"
    existing.mkdir(parents=True)
    assert _is_hub_repo_id(existing) is False


def test_engine_and_volta_passes_end_to_end():
    pipe = _tiny_qwen21_pipe(with_te=True)
    cfg = vt.EngineConfig(
        model="qwen-image-2.1-turbo",
        preset="auto",
        device="cpu",
        use_disk_embed_cache=False,
        offload_text_encoder=True,
        enable_vae_slicing=True,
        enable_vae_tiling=True,
    )
    engine = vt.VoltaT2IEngine.from_pipe(pipe, capability=_volta_cap(), device="cpu", config=cfg)
    try:
        assert any(isinstance(m, HybridLinear) for m in pipe.transformer.modules())
        assert pipe.vae.use_slicing is True and pipe.vae.use_tiling is True
        resp = engine.generate("a portrait", width=64, height=64, steps=2, seed=0)
        assert resp.model == "qwen-image-2.1-turbo"
        assert resp.steps == 2
        assert resp.image.size == (64, 64)
        assert resp.timing.forwards == 2
    finally:
        engine.close()

    assert not any(isinstance(m, HybridLinear) for m in pipe.transformer.modules())
    assert pipe.vae.use_slicing is False and pipe.vae.use_tiling is False


def test_conditions_preserve_non_float_mask_dtype(monkeypatch, tmp_path: Path):
    monkeypatch.setenv("VOLTA_T2IOPT_CACHE", str(tmp_path))
    cond = GenerationConditions(
        prompt="p",
        tensors=[torch.ones(1, 3, 4, dtype=torch.bfloat16)],
        extras={"prompt_embeds_mask": torch.tensor([[1, 1, 0]], dtype=torch.long)},
    )
    cond.to("cpu", dtype=torch.float32)
    assert cond.tensors[0].dtype is torch.float32
    assert cond.extras["prompt_embeds_mask"].dtype is torch.long

    cache_path = rt_cache.embed_cache_path(QwenImage21Adapter(), torch.bfloat16)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        "prompts": {"portrait": "portrait"},
        "embeds": {
            "portrait": {
                "tensors": [torch.ones(1, 3, 4, dtype=torch.bfloat16)],
                "extras": {"prompt_embeds_mask": torch.tensor([[1, 1, 0]], dtype=torch.long)},
            }
        },
    }, cache_path)
    loaded = rt_cache.load_conditions(QwenImage21Adapter(), "portrait", dtype=torch.float32, device="cpu")
    assert loaded.tensors[0].dtype is torch.float32
    assert loaded.extras["prompt_embeds_mask"].dtype is torch.long


def test_load_for_encoding_only_loads_text_encoder(monkeypatch, tmp_path: Path):
    """`cache embeds` 的专用加载路径：17.5 GB TE 单独上卡，不碰 14 GB DiT / VAE。"""
    from transformers import Qwen3VLForConditionalGeneration, Qwen3VLProcessor

    te_mock = _FakeQwen3VL(32)
    monkeypatch.setattr(Qwen3VLProcessor, "from_pretrained", staticmethod(lambda *a, **kw: _FakeProcessor()))
    monkeypatch.setattr(Qwen3VLForConditionalGeneration, "from_pretrained",
                        staticmethod(lambda *a, **kw: te_mock))
    (tmp_path / "processor").mkdir()
    (tmp_path / "text_encoder").mkdir()

    pipe = QwenImage21Adapter().load_for_encoding(
        path=tmp_path, model_dtype=torch.bfloat16, device="cpu", verbose=False
    )
    assert pipe.text_encoder is te_mock
    assert pipe.transformer is None and pipe.vae is None
    assert pipe.processor is not None
    # TE 不在 GPU 上时也要能编码（build_prompt_embeds 在 CPU 测试里跑这条路）
    cond = QwenImage21Adapter().encode(pipe, "a cat", device="cpu")
    assert cond.tensors[0].shape == (1, 4, 32)


def test_build_prompt_embeds_uses_encoding_only_loader(monkeypatch, tmp_path: Path):
    """构建条件缓存走 `load_for_encoding`，不再把整条 pipeline 读进来。"""
    monkeypatch.setenv("VOLTA_T2IOPT_CACHE", str(tmp_path))
    pipe = _tiny_qwen21_pipe(with_te=True)
    adapter = QwenImage21Adapter()
    seen: dict = {}

    def fake_load(**kwargs):
        seen.update(kwargs)
        return pipe

    monkeypatch.setattr(adapter, "load_for_encoding", fake_load)
    path = rt_cache.build_prompt_embeds(adapter, dtype=torch.bfloat16, device="cpu", verbose=False)
    assert seen.get("device") == "cpu"
    assert path.exists()
    cond = rt_cache.load_conditions(adapter, "portrait", dtype=torch.bfloat16, device="cpu")
    assert cond.tensors[0].shape == (1, 4, 32)


def test_resolve_sigmas_keeps_distilled_tail():
    """步数少于官方表时等距抽取官方 sigma 表，不能用线性表抹掉 0.41→0 的收尾大跳。"""
    from volta_t2iopt.models.qwen_image_21 import _resolve_sigmas

    table = [1.0, 0.978453, 0.95418, 0.926626, 0.89508, 0.845148, 0.704534, 0.414568]
    pipe = types.SimpleNamespace(config=types.SimpleNamespace(sample_sigmas=table))

    assert _resolve_sigmas(pipe, 8) is None                     # 8 步走官方表
    four = _resolve_sigmas(pipe, 4)
    assert four == [table[0], table[2], table[5], table[7]]
    assert four[0] == 1.0 and four[-1] == table[-1]             # 首尾保留
    two = _resolve_sigmas(pipe, 2)
    assert two == [table[0], table[-1]]

    more = _resolve_sigmas(pipe, 16)
    assert len(more) == 16
    assert more[0] == pytest.approx(1.0) and more[-1] == pytest.approx(table[-1])
    assert all(a > b for a, b in zip(more, more[1:]))           # 单调递减

    assert _resolve_sigmas(types.SimpleNamespace(config=types.SimpleNamespace(sample_sigmas=None)), 3) is None


def _rgba(w: int, h: int) -> Image.Image:
    return Image.new("RGBA", (w, h), (200, 30, 30, 255))


def test_encode_with_reference_image_and_run(tmp_path: Path, monkeypatch):
    """参考图当条件（TI2I）：encode 带 image、run 把同一张图交给 pipeline。"""
    monkeypatch.setenv("VOLTA_T2IOPT_CACHE", str(tmp_path))
    pipe = _tiny_qwen21_pipe(with_te=True)
    adapter = QwenImage21Adapter()
    cond = adapter.encode(pipe, "turn this into a photo", device="cpu", image=_rgba(64, 48),
                          output_resolution=64)
    assert cond.image is not None and cond.image.mode == "RGBA"
    assert torch.is_tensor(cond.extras.get("image_pad_mask"))

    seen: dict = {}
    orig_call = type(pipe).__call__

    def spy(self, *a, **kw):
        seen.update(kw)
        return orig_call(self, *a, **kw)

    monkeypatch.setattr(type(pipe), "__call__", spy)
    imgs = adapter.run(pipe, cond, size=64, steps=2, seed=0)
    assert isinstance(imgs[0], Image.Image)
    assert seen.get("image") is not None                     # 参考图传给 pipeline
    assert seen.get("output_resolution") == 64               # 与目标分辨率对齐


def test_reference_image_rejects_cfg():
    pipe = _tiny_qwen21_pipe(with_te=True)
    adapter = QwenImage21Adapter()
    cond = adapter.encode(pipe, "x", device="cpu", image=_rgba(64, 64), output_resolution=64)
    with pytest.raises(RuntimeError, match="参考图条件与 CFG 不能同时用"):
        adapter.run(pipe, cond, size=64, steps=2, guidance_scale=4.0)


def test_run_img2img_points_to_offline_conditions():
    """引擎侧的 strength 型图生图对 Qwen 不适用，报错必须给出可行做法。"""
    pipe = _tiny_qwen21_pipe(with_te=False)
    with pytest.raises(NotImplementedError, match="cache cond"):
        QwenImage21Adapter().run_img2img(pipe, GenerationConditions(prompt="x"), image=_rgba(64, 64),
                                         strength=0.6, steps=2, width=64, height=64)


def test_condition_cache_roundtrip(tmp_path: Path):
    """条件文件（含参考图）落盘再读回：图像、掩码、dtype 都要跟着走。"""
    cond = GenerationConditions(
        prompt="p",
        tensors=[torch.ones(1, 5, 8, dtype=torch.bfloat16)],
        extras={"image_pad_mask": torch.tensor([[True] * 3 + [False] * 2])},
        image=_rgba(32, 32),
    )
    path = rt_cache.save_condition(QwenImage21Adapter(), cond, tmp_path / "c.pt",
                                   size=64, dtype=torch.bfloat16, verbose=False)
    back = rt_cache.load_condition(path, device="cpu", dtype=torch.float32)
    assert back.prompt == "p"
    assert back.tensors[0].dtype is torch.float32
    assert back.extras["image_pad_mask"].dtype is torch.bool
    assert back.image is not None and back.image.size == (32, 32) and back.image.mode == "RGBA"


def test_cfg_uses_cached_negative_conditions(tmp_path: Path, monkeypatch):
    """`true_cfg_scale > 1` 时从缓存取负向条件（每步 2 次 forward）。"""
    monkeypatch.setenv("VOLTA_T2IOPT_CACHE", str(tmp_path))
    adapter = QwenImage21Adapter()
    cache_path = rt_cache.embed_cache_path(adapter, torch.bfloat16)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"prompts": {"__negative__": " "},
                "embeds": {"__negative__": {
                    "tensors": [torch.zeros(1, 4, 32, dtype=torch.bfloat16)],
                    "extras": {}}}}, cache_path)

    pipe = _tiny_qwen21_pipe(with_te=True)
    cond = adapter.encode(pipe, "a cat", device="cpu")
    seen: dict = {}
    orig_call = type(pipe).__call__

    def spy(self, *a, **kw):
        seen.update(kw)
        return orig_call(self, *a, **kw)

    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(type(pipe), "__call__", spy)
        imgs = adapter.run(pipe, cond, size=64, steps=2, seed=0, guidance_scale=2.0)
    assert isinstance(imgs[0], Image.Image)
    assert torch.is_tensor(seen.get("negative_prompt_embeds"))   # 负向条件来自缓存
    assert float(seen.get("true_cfg_scale")) == 2.0


def test_engine_accepts_prebuilt_conditions_without_te(monkeypatch, tmp_path: Path):
    """引擎拿到外部条件（`cache cond` 产物）时应跳过编码：te_ms=0、cache_hit=True。"""
    from volta_t2iopt.engine import GenerationRequest

    monkeypatch.setenv("VOLTA_T2IOPT_CACHE", str(tmp_path))
    pipe = _tiny_qwen21_pipe(with_te=True)
    adapter = QwenImage21Adapter()
    cond = adapter.encode(pipe, "a portrait", device="cpu", image=_rgba(64, 64),
                          output_resolution=64)
    cfg = vt.EngineConfig(model="qwen-image-2.1-turbo", preset="auto", device="cpu",
                          use_disk_embed_cache=False)
    engine = vt.VoltaT2IEngine.from_pipe(pipe, capability=_volta_cap(), device="cpu", config=cfg)
    try:
        resp = engine.generate(GenerationRequest(prompt="ignored", conditions=cond,
                                                 width=64, height=64, steps=2, seed=0))
        assert resp.image.size == (64, 64)
        assert resp.cache_hit is True and resp.timing.te_ms == 0.0
        assert resp.prompt == "a portrait"          # 条件文件里的提示词
    finally:
        engine.close()
