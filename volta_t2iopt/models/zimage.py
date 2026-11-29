"""Z-Image-Turbo 适配器（6B DiT，bf16-native，Apache-2.0）。

几个只有踩过才知道的接口事实：

- `encode_prompt` **不接受** `num_images_per_prompt`，返回 `(list[Tensor], list[Tensor])`，
  文本条件是**多层特征列表**而不是单个 embedding；
- transformer 的输入 latent 是 5 维 `[B, C, F, H, W]`（F=帧数）；
- 9 步实际是 8–9 次 DiT forward，靠 `callback_on_step_end` 数，不要硬编码；
- `ZImagePipeline.__init__` 允许 text_encoder/tokenizer 为 None，只要调用时传 `prompt_embeds`。
  这是"跳过 7.5 GB TE 加载"的依据。
"""

from __future__ import annotations

from contextlib import contextmanager
from pathlib import Path
from typing import Any, ClassVar

import torch

from .base import GenerationConditions, ModelAdapter, WeightCacheSpec


class ZImageAdapter(ModelAdapter):
    name: ClassVar[str] = "z-image-turbo"
    native_dtype: ClassVar[torch.dtype] = torch.bfloat16
    source_dirname: ClassVar[str] = "z-image-turbo"
    cache_dirname: ClassVar[str] = "z-image-turbo-bf16"
    default_size: ClassVar[int] = 1024
    default_steps: ClassVar[int] = 9
    default_guidance: ClassVar[float] = 0.0
    supports_reference_image: ClassVar[bool] = True
    size_multiple: ClassVar[int] = 16   # vae_scale_factor(8) × patch(2)
    cache_spec: ClassVar[WeightCacheSpec] = WeightCacheSpec(
        components={
            "transformer": "diffusers.models.transformers:ZImageTransformer2DModel",
            "vae": "diffusers:AutoencoderKL",
        },
        copy_files=("model_index.json",),
        copy_dirs=("scheduler", "tokenizer", "text_encoder"),
    )

    def load(self, *, path: Any = None, model_dtype: torch.dtype = torch.bfloat16,
             decoder_dtype: torch.dtype | None = None, device: str = "cuda",
             with_text_encoder: bool = False, verbose: bool = True):
        import time

        from diffusers import AutoencoderKL, FlowMatchEulerDiscreteScheduler, ZImagePipeline
        from diffusers.models.transformers import ZImageTransformer2DModel

        root = Path(path) if path is not None else self.default_path()
        decoder_dtype = decoder_dtype or model_dtype
        t0 = time.time()

        if with_text_encoder:
            from transformers import AutoModel, AutoTokenizer

            transformer = ZImageTransformer2DModel.from_pretrained(
                root / "transformer", dtype=model_dtype
            ).to(device)
            vae = AutoencoderKL.from_pretrained(root / "vae", dtype=decoder_dtype).to(device)
            scheduler = FlowMatchEulerDiscreteScheduler.from_pretrained(root / "scheduler")
            tokenizer = AutoTokenizer.from_pretrained(root / "tokenizer")
            text_encoder = AutoModel.from_pretrained(
                root / "text_encoder", dtype=model_dtype
            )
            pipe = ZImagePipeline(
                scheduler=scheduler,
                vae=vae,
                text_encoder=text_encoder,
                tokenizer=tokenizer,
                transformer=transformer,
            )
            pipe.set_progress_bar_config(disable=True)
            if verbose:
                alloc = torch.cuda.memory_allocated() / 2**30 if torch.cuda.is_available() else 0.0
                print(f"[load] {root.name} 整条 pipeline（含 TE，分步加载）"
                      f"{time.time() - t0:.1f} s | 显存 {alloc:.1f} GiB", flush=True)
            return pipe

        transformer = ZImageTransformer2DModel.from_pretrained(root / "transformer", dtype=model_dtype)
        vae = AutoencoderKL.from_pretrained(root / "vae", dtype=decoder_dtype)
        scheduler = FlowMatchEulerDiscreteScheduler.from_pretrained(root / "scheduler")
        pipe = ZImagePipeline(scheduler=scheduler, vae=vae, text_encoder=None, tokenizer=None,
                              transformer=transformer)
        pipe = pipe.to(device)
        pipe.set_progress_bar_config(disable=True)
        if verbose:
            alloc = torch.cuda.memory_allocated() / 2**30 if torch.cuda.is_available() else 0.0
            print(f"[load] {root.name} transformer+VAE（跳过 7.5 GB 的 TE）"
                  f"{time.time() - t0:.1f} s | 显存 {alloc:.1f} GiB", flush=True)
        return pipe

    def denoiser(self, pipe) -> torch.nn.Module:
        return pipe.transformer

    def decoder(self, pipe) -> torch.nn.Module | None:
        return pipe.vae

    def encode(self, pipe, prompt: str, device: str = "cuda") -> GenerationConditions:
        pe = pipe.encode_prompt(prompt, device=device, do_classifier_free_guidance=False)
        feats = pe[0] if isinstance(pe, (tuple, list)) else pe
        assert isinstance(feats, (list, tuple)), f"预期 list[tensor]，拿到 {type(feats)}"
        return GenerationConditions(prompt=prompt, tensors=list(feats))

    def run(self, pipe, conditions: GenerationConditions, *, size: int, steps: int,
            seed: int = 0, output_type: str = "pil", callback=None,
            width: int | None = None, height: int | None = None,
            guidance_scale: float | None = None, num_images: int = 1) -> list:
        dev = self.pipe_device(pipe)
        tensors = [t.to(dev) if t.device != dev else t for t in conditions.tensors]
        w = int(width or size)
        h = int(height or size)
        gs = self.default_guidance if guidance_scale is None else float(guidance_scale)
        kwargs: dict[str, Any] = dict(
            prompt=None,
            prompt_embeds=tensors,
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
        out = pipe(**kwargs)
        images = out[0] if isinstance(out, (tuple, list)) else out
        return list(images) if isinstance(images, (list, tuple)) else [images]

    def _img2img_pipe(self, pipe):
        """用同一组已加载 / 已优化的组件构造 `ZImageImg2ImgPipeline`：零额外显存、Pass 照常生效。"""
        from diffusers import ZImageImg2ImgPipeline

        cached = getattr(self, "_i2i", None)
        if cached is not None and cached[0] is pipe:
            return cached[1]
        comps = pipe.components
        i2i = ZImageImg2ImgPipeline(
            scheduler=comps["scheduler"], vae=comps["vae"], text_encoder=comps.get("text_encoder"),
            tokenizer=comps.get("tokenizer"), transformer=comps["transformer"],
        )
        i2i.set_progress_bar_config(disable=True)
        self._i2i = (pipe, i2i)
        return i2i

    def run_img2img(self, pipe, conditions: GenerationConditions, *, image: Any, strength: float,
                    steps: int, width: int, height: int, seed: int = 0, output_type: str = "pil",
                    callback=None, guidance_scale: float | None = None, num_images: int = 1) -> list:
        i2i = self._img2img_pipe(pipe)
        dev = self.pipe_device(pipe)
        tensors = [t.to(dev) if t.device != dev else t for t in conditions.tensors]
        gs = self.default_guidance if guidance_scale is None else float(guidance_scale)
        kwargs: dict[str, Any] = dict(
            prompt=None,
            prompt_embeds=tensors,
            image=image,
            strength=float(strength),
            height=int(height),
            width=int(width),
            num_inference_steps=steps,
            guidance_scale=gs,
            generator=torch.Generator(dev).manual_seed(seed),
            output_type=output_type,
            callback_on_step_end=callback,
            return_dict=False,
        )
        if num_images > 1:
            kwargs["num_images_per_prompt"] = int(num_images)
        with _vae_encode_dtype_bridge(i2i.vae, tensors[0].dtype if tensors else self.native_dtype):
            out = i2i(**kwargs)
        images = out[0] if isinstance(out, (tuple, list)) else out
        return list(images) if isinstance(images, (list, tuple)) else [images]


@contextmanager
def _vae_encode_dtype_bridge(vae, latent_dtype: torch.dtype):
    """img2img 会把参考图按 *transformer* 精度（bf16）送进 `vae.encode`，
    但在 Volta 上 VAE 被 decoder_fp16 / 加载时转成了 fp16，直接调用会报 dtype 不匹配。
    这里临时包装 encode：输入转成 VAE 自身精度，输出的 latent 分布再转回去噪精度。
    """
    from diffusers.models.autoencoders.vae import DiagonalGaussianDistribution

    orig = vae.encode
    vae_dtype = next(vae.parameters()).dtype

    def encode(x, *args, **kwargs):
        out = orig(x.to(vae_dtype), *args, **kwargs)
        dist = getattr(out, "latent_dist", None)
        if dist is not None:
            out.latent_dist = DiagonalGaussianDistribution(dist.parameters.to(latent_dtype))
        return out

    vae.encode = encode
    try:
        yield
    finally:
        try:
            del vae.encode          # 恢复类方法（去掉实例属性）
        except AttributeError:
            vae.encode = orig
