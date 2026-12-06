"""适配器协议：pipeline 的"哪部分是 denoiser / 怎么出图"由模型自己说。

pass 层只关心三件事：denoiser 在哪、decoder 在哪、模型原生什么精度。
所以新模型接入 = 实现 5 个方法，不需要改任何 pass。
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Any, ClassVar, Iterator

import torch

from ..paths import cache_root


@contextmanager
def vae_encode_dtype_bridge(vae, latent_dtype: torch.dtype) -> Iterator[None]:
    """让「按 transformer 精度送进 VAE 的参考图」不因 VAE 已转 fp16 而 dtype 不匹配。

    去噪精度（bf16）与 decoder 精度（`decoder_fp16` → fp16）在这块卡上是刻意分开的，
    而 img2img / 条件图的字节流来自去噪精度那一侧。这里临时包装 `vae.encode`：
    **输入**转成 VAE 自身精度，**输出**的 latent 分布再转回去噪精度，两边都不改权重。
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


@dataclass
class WeightCacheSpec:
    """离线权重缓存的规格（哪些组件要转精度另存、哪些小件直接拷）。"""

    components: dict[str, str] = field(default_factory=dict)   # 组件名 -> "module:Class"
    copy_files: tuple[str, ...] = ("model_index.json",)
    copy_dirs: tuple[str, ...] = ("scheduler", "tokenizer", "text_encoder")


@dataclass
class GenerationConditions:
    """文本（+ 可选参考图）条件。层数/形状归一化到 `list[torch.Tensor]`，方便缓存与对比。

    `image` 是**参考图本身**（PIL），不是 latent：Qwen-Image-2.1 这类「条件图作为额外 token」
    的模型要在每次生成时由 VAE 现编码，而且 TE 侧的视觉塔要把同一张图当视觉上下文。
    把这个字段和文本条件放在一起，是为了让「图条件」也能像 prompt 一样离线缓存
    （TE 与 DiT 无法同时驻留的卡上，这是唯一能跑图生图的形态）。
    """

    prompt: str = ""
    tensors: list[torch.Tensor] = field(default_factory=list)
    extras: dict[str, Any] = field(default_factory=dict)
    image: Any = None

    def to(self, device: str | torch.device, dtype: torch.dtype | None = None) -> "GenerationConditions":
        self.tensors = [
            t.to(device=device, dtype=(dtype or t.dtype) if t.is_floating_point() else t.dtype)
            for t in self.tensors
        ]
        self.extras = {
            k: (v.to(device=device, dtype=(dtype or v.dtype) if v.is_floating_point() else v.dtype)
                if torch.is_tensor(v) else v)
            for k, v in self.extras.items()
        }
        return self

    def clone_cpu(self) -> "GenerationConditions":
        return GenerationConditions(
            prompt=self.prompt,
            tensors=[t.detach().to("cpu").clone() for t in self.tensors],
            extras={k: (v.detach().to("cpu").clone() if torch.is_tensor(v) else v)
                    for k, v in self.extras.items()},
            image=self.image,
        )


class ModelAdapter(ABC):
    """模型适配器基类。"""

    name: ClassVar[str] = "generic"
    native_dtype: ClassVar[torch.dtype] = torch.bfloat16   # 模型原生/磁盘精度
    source_dirname: ClassVar[str] = ""        # 原始权重目录名（在 cache_root 下）
    cache_dirname: ClassVar[str] = ""         # 转换后的权重目录名
    default_size: ClassVar[int] = 1024
    default_steps: ClassVar[int] = 9
    default_guidance: ClassVar[float] = 0.0
    cache_spec: ClassVar[WeightCacheSpec | None] = None
    supports_reference_image: ClassVar[bool] = False   # 是否支持「以参考图为起点」（strength 型图生图）
    supports_condition_image: ClassVar[bool] = False   # 是否支持「参考图当条件」（条件 token，无 strength）
    size_multiple: ClassVar[int] = 8                    # width/height 需要对齐的倍数

    # --- 加载 ---
    @abstractmethod
    def load(self, *, path: Any = None, model_dtype: torch.dtype = torch.bfloat16,
             decoder_dtype: torch.dtype | None = None, device: str = "cuda",
             with_text_encoder: bool = False, verbose: bool = True):
        """返回 pipeline。`with_text_encoder=False` 时 TE 为 None，调用必须传预计算的条件。"""

    def load_for_encoding(self, *, path: Any = None, model_dtype: torch.dtype = torch.bfloat16,
                          device: str = "cuda", verbose: bool = True):
        """只加载「能把 prompt 编码成条件」所需的最小集合（构建条件缓存专用）。

        默认实现就是整条 pipeline（含 TE）——对 TE 只有几 GB 的模型，多付一点加载时间没关系。
        大 TE + 大主干放不进同一张卡/同一份内存的模型（如 17.5 GB Qwen3-VL + 14 GB DiT
        在 32 GB V100 上）要覆盖这个方法，否则 `cache embeds` 会在加载阶段就 OOM/swap。
        """
        return self.load(path=path, model_dtype=model_dtype, decoder_dtype=model_dtype,
                         device=device, with_text_encoder=True, verbose=verbose)

    # --- 结构 ---
    @abstractmethod
    def denoiser(self, pipe) -> torch.nn.Module:
        """被 pass 优化的主干（DiT transformer 或 UNet）。"""

    @abstractmethod
    def decoder(self, pipe) -> torch.nn.Module | None:
        """VAE / decoder。"""

    # --- 条件与生成 ---
    @abstractmethod
    def encode(self, pipe, prompt: str, device: str = "cuda",
               image: Any = None) -> GenerationConditions:
        """跑文本编码器（需要 TE 已加载）。`image` 为参考图时由 `supports_condition_image` 的适配器处理。"""

    @abstractmethod
    def run(self, pipe, conditions: GenerationConditions, *, size: int, steps: int,
            seed: int = 0, output_type: str = "pil", callback=None,
            width: int | None = None, height: int | None = None,
            guidance_scale: float | None = None, num_images: int = 1) -> list:
        """跑一次生成，返回图片列表。

        `width`/`height` 缺省时回退到 `size`；`guidance_scale` 缺省时回退到 `default_guidance`。
        """

    def run_img2img(self, pipe, conditions: GenerationConditions, *, image: Any, strength: float,
                    steps: int, width: int, height: int, seed: int = 0, output_type: str = "pil",
                    callback=None, guidance_scale: float | None = None, num_images: int = 1) -> list:
        """以参考图为起点生成（图生图）。`image` 已缩放裁剪到 width×height 的 RGB PIL.Image。"""
        raise NotImplementedError(f"{self.name} 暂不支持参考图（图生图）")

    # --- 展示 ---
    def default_path(self, root=None) -> Any:
        return (root or cache_root()) / (self.cache_dirname or self.source_dirname)

    def pipe_device(self, pipe) -> torch.device:
        """推断 pipeline 所在设备（支持多卡与 CPU 测试，不硬编码 cuda:0）。"""
        dev = getattr(pipe, "device", None)
        if dev is not None:
            return torch.device(dev)
        try:
            return next(self.denoiser(pipe).parameters()).device
        except Exception:
            return torch.device("cuda" if torch.cuda.is_available() else "cpu")
