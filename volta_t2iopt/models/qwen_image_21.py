"""Qwen-Image-2.1-Turbo 适配器（7B 单流 Block-Causal DiT + Qwen3-VL + 64ch VAE，bf16-native）。

几个只有读过 `diffusers` 源码才知道的接口事实：

- `QwenImage21Pipeline.__init__` 即使在 `text_encoder=None` 时也会读取 `processor`
  来计算 `_drop_idx` 与 `<|image_pad|>` token id，因此跳过 17.5 GB `text_encoder`
  时仍需保留轻量的 `processor`；
- Turbo checkpoint 的 8 步调度 `sample_sigmas` 存在 `model_index.json`（而非
  `scheduler_config.json`）里；手工组装 pipeline 时必须透传 `sample_sigmas`，
  并在 `steps != len(sample_sigmas)`（如预热 1 步或 fp32 对拍 2 步）时显式传 `sigmas`
  覆盖默认表；
- 引导系数参数名是 `true_cfg_scale`（默认 `1.0`），不是 `guidance_scale`；
- `Qwen3VLForConditionalGeneration` 权重约 17.5 GB（bf16），`with_text_encoder=True`
  加载时先留在 CPU，仅把 transformer+VAE 放上 GPU，待 `hybrid_linear` 将主干压半后
  再由引擎按需换入，避免 32 GB V100 在加载阶段 OOM。
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, ClassVar

import numpy as np
import torch

from .base import GenerationConditions, ModelAdapter


def _resolve_sigmas(pipe: Any, steps: int) -> list[float] | None:
    """当请求步数与 checkpoint 预设 `sample_sigmas` 不一致时，派生一条同长度的 sigma 表。

    为什么不能直接 `linspace(1, 1/steps)`：Turbo checkpoint 的 `sample_sigmas` 是**蒸馏出来的
    轨迹**，它的特征是「前面平坦、最后一步从 0.4146 直接跳到 0」。换成线性表后收尾项变成
    `1/steps`（4 步时是 0.25），模型在训练里从没走过这条尾段，画质塌得比少走几步更厉害。
    所以少于官方表时**等距抽取官方表**（首尾都保留），多于官方表时才在表上线性补点。
    """
    cfg = getattr(pipe, "config", None)
    sample_sigmas = getattr(cfg, "sample_sigmas", None)
    if sample_sigmas is None or len(sample_sigmas) == steps:
        return None
    table = np.asarray(sample_sigmas, dtype=np.float64)
    n = table.size
    grid = np.arange(n, dtype=np.float64)
    wanted = np.linspace(0.0, n - 1.0, steps)
    if steps < n:
        picked = np.round(wanted).astype(int)          # 等距抽取：首尾项一定被选中
        return table[picked].tolist()
    return np.interp(wanted, grid, table).tolist()      # 多于官方表：表上线性补点


def _is_hub_repo_id(path: Any) -> bool:
    if path is None:
        return False
    s = str(path)
    if s.startswith((".", "~", "/")) or s.count("/") != 1:
        return False
    return not Path(s).exists()


class QwenImage21Adapter(ModelAdapter):
    name: ClassVar[str] = "qwen-image-2.1-turbo"
    native_dtype: ClassVar[torch.dtype] = torch.bfloat16
    source_dirname: ClassVar[str] = "qwen-image-2.1-turbo"
    cache_dirname: ClassVar[str] = ""          # 官方仓库本身已是 BF16，无需 fp32→bf16 转换缓存
    default_size: ClassVar[int] = 1024
    default_steps: ClassVar[int] = 8
    default_guidance: ClassVar[float] = 1.0
    supports_reference_image: ClassVar[bool] = False
    size_multiple: ClassVar[int] = 32          # vae_scale_factor(16) × 2

    def load(self, *, path: Any = None, model_dtype: torch.dtype = torch.bfloat16,
             decoder_dtype: torch.dtype | None = None, device: str = "cuda",
             with_text_encoder: bool = False, verbose: bool = True):
        from diffusers import (
            AutoencoderKLQwenImage21,
            FlowMatchEulerDiscreteScheduler,
            QwenImage21Pipeline,
            QwenImage21Transformer2DModel,
        )
        from transformers import Qwen3VLProcessor

        decoder_dtype = decoder_dtype or model_dtype
        t0 = time.time()

        if _is_hub_repo_id(path):
            extra_kwargs: dict[str, Any] = {"dtype": model_dtype}
            if not with_text_encoder:
                extra_kwargs["text_encoder"] = None
            pipe = QwenImage21Pipeline.from_pretrained(str(path), **extra_kwargs)
            pipe.transformer.to(device)
            if pipe.vae is not None:
                pipe.vae.to(device=device, dtype=decoder_dtype)
            pipe.set_progress_bar_config(disable=True)
            if verbose:
                alloc = torch.cuda.memory_allocated() / 2**30 if torch.cuda.is_available() else 0.0
                print(f"[load] {path} ({self.name}) {time.time() - t0:.1f} s | "
                      f"显存 {alloc:.1f} GiB", flush=True)
            return pipe

        root = Path(path) if path is not None else self.default_path()
        sample_sigmas = None
        index_path = root / "model_index.json"
        if index_path.exists():
            sample_sigmas = json.loads(index_path.read_text()).get("sample_sigmas")

        transformer = QwenImage21Transformer2DModel.from_pretrained(
            root / "transformer", dtype=model_dtype
        )
        vae = AutoencoderKLQwenImage21.from_pretrained(
            root / "vae", dtype=decoder_dtype
        )
        scheduler = FlowMatchEulerDiscreteScheduler.from_pretrained(root / "scheduler")
        processor = Qwen3VLProcessor.from_pretrained(root / "processor")

        if with_text_encoder:
            from transformers import Qwen3VLForConditionalGeneration

            text_encoder = Qwen3VLForConditionalGeneration.from_pretrained(
                root / "text_encoder", dtype=model_dtype
            )
            pipe = QwenImage21Pipeline(
                scheduler=scheduler,
                vae=vae,
                text_encoder=text_encoder,
                processor=processor,
                transformer=transformer,
                sample_sigmas=sample_sigmas,
            )
            # 先把主干和 VAE 放上 GPU；17.5 GB 的 Qwen3-VL 留在 CPU，避免加载期爆 32 GB V100 显存
            pipe.transformer.to(device)
            pipe.vae.to(device)
            pipe.set_progress_bar_config(disable=True)
            if verbose:
                alloc = torch.cuda.memory_allocated() / 2**30 if torch.cuda.is_available() else 0.0
                print(f"[load] {root.name} 整条 pipeline（含 TE，TE 驻留 CPU）"
                      f"{time.time() - t0:.1f} s | 显存 {alloc:.1f} GiB", flush=True)
            return pipe

        pipe = QwenImage21Pipeline(
            scheduler=scheduler,
            vae=vae,
            text_encoder=None,
            processor=processor,
            transformer=transformer,
            sample_sigmas=sample_sigmas,
        )
        pipe = pipe.to(device)
        pipe.set_progress_bar_config(disable=True)
        if verbose:
            alloc = torch.cuda.memory_allocated() / 2**30 if torch.cuda.is_available() else 0.0
            print(f"[load] {root.name} transformer+VAE（跳过 17.5 GB 的 TE）"
                  f"{time.time() - t0:.1f} s | 显存 {alloc:.1f} GiB", flush=True)
        return pipe

    def load_for_encoding(self, *, path: Any = None, model_dtype: torch.dtype = torch.bfloat16,
                          device: str = "cuda", verbose: bool = True):
        """只加载 Qwen3-VL text encoder + processor，不碰 14 GB 的 DiT 与 VAE。

        为什么单开一条路径：`cache embeds` 只需要 TE，但默认 `load(with_text_encoder=True)`
        会把 14 GB transformer 搬上 GPU、把 17.5 GB TE 搬进 30 GB 内存的 CPU —— 两头都白付，
        还容易把内存顶进 swap。TE 单独占 GPU（17.5 GB < 32 GB）编码一条 prompt 只要几秒，
        编完即随进程退出释放。
        """
        from diffusers import QwenImage21Pipeline
        from transformers import Qwen3VLForConditionalGeneration, Qwen3VLProcessor

        t0 = time.time()
        if _is_hub_repo_id(path):
            pipe = QwenImage21Pipeline.from_pretrained(
                str(path), dtype=model_dtype, transformer=None, vae=None
            )
        else:
            root = Path(path) if path is not None else self.default_path()
            te = Qwen3VLForConditionalGeneration.from_pretrained(
                root / "text_encoder", dtype=model_dtype
            )
            pipe = QwenImage21Pipeline(
                scheduler=None,
                vae=None,
                text_encoder=te,
                processor=Qwen3VLProcessor.from_pretrained(root / "processor"),
                transformer=None,
            )
        pipe.text_encoder.to(device)
        pipe.set_progress_bar_config(disable=True)
        if verbose:
            print(f"[load] text encoder only（跳过 DiT 与 VAE）{time.time() - t0:.1f} s | "
                  f"显存 {torch.cuda.memory_allocated() / 2**30:.1f} GiB"
                  if torch.cuda.is_available() else
                  f"[load] text encoder only（跳过 DiT 与 VAE）{time.time() - t0:.1f} s",
                  flush=True)
        return pipe

    def denoiser(self, pipe) -> torch.nn.Module:
        return pipe.transformer

    def decoder(self, pipe) -> torch.nn.Module | None:
        return getattr(pipe, "vae", None)

    def encode(self, pipe, prompt: str, device: str = "cuda") -> GenerationConditions:
        te = getattr(pipe, "text_encoder", None)
        if te is None:
            raise RuntimeError("pipeline 没有 text_encoder，无法编码文本条件")
        try:
            te_dev = next(te.parameters()).device
        except StopIteration:
            te_dev = torch.device(device)
        pe = pipe.encode_prompt(prompt=prompt, device=te_dev, num_images_per_prompt=1)
        if isinstance(pe, (tuple, list)):
            prompt_embeds = pe[0]
            prompt_embeds_mask = pe[1] if len(pe) > 1 else None
        else:
            prompt_embeds = pe
            prompt_embeds_mask = None
        extras: dict[str, Any] = {}
        if torch.is_tensor(prompt_embeds_mask):
            extras["prompt_embeds_mask"] = prompt_embeds_mask
        return GenerationConditions(prompt=prompt, tensors=[prompt_embeds], extras=extras).to(device)

    def run(self, pipe, conditions: GenerationConditions, *, size: int, steps: int,
            seed: int = 0, output_type: str = "pil", callback=None,
            width: int | None = None, height: int | None = None,
            guidance_scale: float | None = None, num_images: int = 1) -> list:
        dev = self.pipe_device(pipe)
        w = int(width or size)
        h = int(height or size)
        steps = int(steps)
        gs = self.default_guidance if guidance_scale is None else float(guidance_scale)

        kwargs: dict[str, Any] = dict(
            prompt=None,
            prompt_embeds=conditions.tensors[0].to(dev),
            height=h,
            width=w,
            num_inference_steps=steps,
            true_cfg_scale=gs,
            generator=torch.Generator(dev).manual_seed(seed),
            output_type=output_type,
            callback_on_step_end=callback,
            use_kv_cache=True,
            return_dict=False,
        )
        sigmas = _resolve_sigmas(pipe, steps)
        if sigmas is not None:
            kwargs["sigmas"] = sigmas
        if num_images > 1:
            kwargs["num_images_per_prompt"] = int(num_images)
        for key in ("prompt_embeds_mask", "negative_prompt_embeds", "negative_prompt_embeds_mask"):
            val = conditions.extras.get(key)
            if torch.is_tensor(val):
                kwargs[key] = val.to(dev)

        out = pipe(**kwargs)
        images = out[0] if isinstance(out, (tuple, list)) else out
        return list(images) if isinstance(images, (list, tuple)) else [images]
