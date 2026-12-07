"""兜底适配器：任何 `vae + (transformer|unet)` 结构的 diffusers pipeline。

它只保证"能跑、能被 pass 优化"，不保证输出语义与官方 pipeline 一致
（不同模型的文本条件格式差异太大）。接入新模型时优先写一个专用适配器。
"""

from __future__ import annotations

from typing import Any, ClassVar

import torch

from .base import GenerationConditions, ModelAdapter


class GenericAdapter(ModelAdapter):
    name: ClassVar[str] = "generic"
    native_dtype: ClassVar[torch.dtype] = torch.bfloat16
    supports_reference_image: ClassVar[bool] = True   # 透传给 pipeline；不支持时 run_img2img 报错

    def load(self, *, path: Any = None, model_dtype: torch.dtype = torch.bfloat16,
             decoder_dtype: torch.dtype | None = None, device: str = "cuda",
             with_text_encoder: bool = True, text_encoder_quant: str | None = None,
             verbose: bool = True):
        from diffusers import DiffusionPipeline

        if path is None:
            raise ValueError("GenericAdapter 需要显式传 path")
        pipe = DiffusionPipeline.from_pretrained(path, torch_dtype=model_dtype).to(device)
        pipe.set_progress_bar_config(disable=True)
        if decoder_dtype is not None and self.decoder(pipe) is not None:
            self.decoder(pipe).to(decoder_dtype)
        return pipe

    def denoiser(self, pipe) -> torch.nn.Module:
        return getattr(pipe, "transformer", None) or pipe.unet

    def decoder(self, pipe) -> torch.nn.Module | None:
        return getattr(pipe, "vae", None)

    def encode(self, pipe, prompt: str, device: str = "cuda",
               image: Any = None) -> GenerationConditions:
        if image is not None:
            raise NotImplementedError(f"{self.name} 不支持参考图条件（条件 token）")
        out = pipe.encode_prompt(prompt, device=device, num_images_per_prompt=1,
                                 do_classifier_free_guidance=False)
        out = out if isinstance(out, (tuple, list)) else (out,)
        tensors = [t for t in out if torch.is_tensor(t)]
        return GenerationConditions(prompt=prompt, tensors=tensors)

    def run(self, pipe, conditions: GenerationConditions, *, size: int, steps: int,
            seed: int = 0, output_type: str = "pil", callback=None,
            width: int | None = None, height: int | None = None,
            guidance_scale: float | None = None, num_images: int = 1) -> list:
        dev = self.pipe_device(pipe)
        w = int(width or size)
        h = int(height or size)
        kwargs: dict[str, Any] = dict(
            height=h, width=w, num_inference_steps=steps,
            generator=torch.Generator(dev).manual_seed(seed),
            output_type=output_type, callback_on_step_end=callback, return_dict=False,
        )
        if guidance_scale is not None:
            kwargs["guidance_scale"] = float(guidance_scale)
        if num_images > 1:
            kwargs["num_images_per_prompt"] = int(num_images)
        if conditions.tensors:
            kwargs["prompt_embeds"] = conditions.tensors[0].to(dev)
        for k, v in conditions.extras.items():
            if torch.is_tensor(v):
                kwargs[k] = v.to(dev)
        out = pipe(**kwargs)
        images = out[0] if isinstance(out, (tuple, list)) else out
        return list(images) if isinstance(images, (list, tuple)) else [images]

    def run_img2img(self, pipe, conditions: GenerationConditions, *, image: Any, strength: float,
                    steps: int, width: int, height: int, seed: int = 0, output_type: str = "pil",
                    callback=None, guidance_scale: float | None = None, num_images: int = 1) -> list:
        import inspect

        params = inspect.signature(pipe.__call__).parameters
        if "image" not in params and not any(p.kind is p.VAR_KEYWORD for p in params.values()):
            raise NotImplementedError(f"{type(pipe).__name__} 不接受 image 参数，无法使用参考图")
        dev = self.pipe_device(pipe)
        kwargs: dict[str, Any] = dict(
            image=image, strength=float(strength), height=int(height), width=int(width),
            num_inference_steps=steps, generator=torch.Generator(dev).manual_seed(seed),
            output_type=output_type, callback_on_step_end=callback, return_dict=False,
        )
        if guidance_scale is not None:
            kwargs["guidance_scale"] = float(guidance_scale)
        if num_images > 1:
            kwargs["num_images_per_prompt"] = int(num_images)
        if conditions.tensors:
            kwargs["prompt_embeds"] = conditions.tensors[0].to(dev)
        for k, v in conditions.extras.items():
            if torch.is_tensor(v):
                kwargs[k] = v.to(dev)
        out = pipe(**kwargs)
        images = out[0] if isinstance(out, (tuple, list)) else out
        return list(images) if isinstance(images, (list, tuple)) else [images]
