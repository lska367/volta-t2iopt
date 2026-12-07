"""FLUX.1 适配器（12B bf16-native DiT，如 FLUX.1-schnell / FLUX.1-dev）。

FLUX.1 与 Z-Image-Turbo 面临完全相同的 Volta 硬件失配：权重与激活原生为 bf16，
在 V100 (sm_70) 上会掉进 fp32 SIMT 回退。接入本适配器后可直接复用
`hybrid_linear` + `attn_fp16` + `decoder_fp16` 整套优化 Pass。
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any, ClassVar

import torch

from .base import GenerationConditions, ModelAdapter


class FluxAdapter(ModelAdapter):
    name: ClassVar[str] = "flux-schnell"
    native_dtype: ClassVar[torch.dtype] = torch.bfloat16
    source_dirname: ClassVar[str] = "flux-schnell"
    cache_dirname: ClassVar[str] = ""
    default_size: ClassVar[int] = 1024
    default_steps: ClassVar[int] = 4
    default_guidance: ClassVar[float] = 0.0

    def load(self, *, path: Any = None, model_dtype: torch.dtype = torch.bfloat16,
             decoder_dtype: torch.dtype | None = None, device: str = "cuda",
             with_text_encoder: bool = True, text_encoder_quant: str | None = None,
             verbose: bool = True):
        from diffusers import FluxPipeline

        root = Path(path) if path is not None else self.default_path()
        t0 = time.time()
        kwargs: dict[str, Any] = {"torch_dtype": model_dtype}
        if not with_text_encoder:
            kwargs.update(text_encoder=None, text_encoder_2=None,
                          tokenizer=None, tokenizer_2=None)
        pipe = FluxPipeline.from_pretrained(root, **kwargs).to(device)
        pipe.set_progress_bar_config(disable=True)
        if decoder_dtype is not None and getattr(pipe, "vae", None) is not None:
            pipe.vae.to(decoder_dtype)
        if verbose:
            alloc = torch.cuda.memory_allocated() / 2**30 if torch.cuda.is_available() else 0.0
            print(f"[load] {root.name} ({self.name}) {time.time() - t0:.1f} s | "
                  f"显存 {alloc:.1f} GiB", flush=True)
        return pipe

    def denoiser(self, pipe) -> torch.nn.Module:
        return pipe.transformer

    def decoder(self, pipe) -> torch.nn.Module | None:
        return getattr(pipe, "vae", None)

    def encode(self, pipe, prompt: str, device: str = "cuda",
               image: Any = None) -> GenerationConditions:
        if image is not None:
            raise NotImplementedError(f"{self.name} 不支持参考图条件（条件 token）")
        out = pipe.encode_prompt(prompt=prompt, prompt_2=None, device=device,
                                 num_images_per_prompt=1)
        prompt_embeds = out[0]
        pooled_prompt_embeds = out[1] if len(out) > 1 else None
        extras: dict[str, Any] = {}
        if torch.is_tensor(pooled_prompt_embeds):
            extras["pooled_prompt_embeds"] = pooled_prompt_embeds
        return GenerationConditions(prompt=prompt, tensors=[prompt_embeds], extras=extras)

    def run(self, pipe, conditions: GenerationConditions, *, size: int, steps: int,
            seed: int = 0, output_type: str = "pil", callback=None,
            width: int | None = None, height: int | None = None,
            guidance_scale: float | None = None, num_images: int = 1) -> list:
        dev = self.pipe_device(pipe)
        w = int(width or size)
        h = int(height or size)
        gs = self.default_guidance if guidance_scale is None else float(guidance_scale)
        kwargs: dict[str, Any] = dict(
            prompt_embeds=conditions.tensors[0].to(dev),
            height=h,
            width=w,
            num_inference_steps=steps,
            guidance_scale=gs,
            generator=torch.Generator(dev).manual_seed(seed),
            output_type=output_type,
            callback_on_step_end=callback,
            return_dict=False,
        )
        if num_images > 1:
            kwargs["num_images_per_prompt"] = int(num_images)
        for k, v in conditions.extras.items():
            if torch.is_tensor(v):
                kwargs[k] = v.to(dev)
        out = pipe(**kwargs)
        images = out[0] if isinstance(out, (tuple, list)) else out
        return list(images) if isinstance(images, (list, tuple)) else [images]
