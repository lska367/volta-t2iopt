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
from contextlib import contextmanager, nullcontext
from pathlib import Path
from typing import Any, ClassVar

import numpy as np
import torch

from ..config import dtype_name
from .base import GenerationConditions, ModelAdapter, vae_encode_dtype_bridge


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


@contextmanager
def _inject_image_pad_mask(pipe: Any, mask: torch.Tensor | None):
    """把离线条件里的 `image_pad_mask` 注入 `pipe.encode_prompt`。

    `QwenImage21Pipeline.__call__` 没有 `image_pad_mask` 形参（它只在自己编码时算），
    于是「预计算条件 + image=」这条路会在 `encode_prompt` 里撞上
    "Pass `image_pad_mask` alongside `prompt_embeds`" 的检查。这里只在调用期间换一层
    bound method，不碰类。
    """
    if mask is None:
        yield
        return
    orig = pipe.encode_prompt

    def encode_prompt(*args, **kwargs):
        if kwargs.get("image_pad_mask") is None and kwargs.get("image") is not None:
            kwargs["image_pad_mask"] = mask
        elif len(args) >= 8 and args[7] is None:      # 位置参数形式：…, image_pad_mask, device
            args = args[:7] + (mask,) + tuple(args[8:])
        return orig(*args, **kwargs)

    pipe.encode_prompt = encode_prompt
    try:
        yield
    finally:
        try:
            del pipe.encode_prompt          # 恢复类方法
        except AttributeError:
            pipe.encode_prompt = orig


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
    supports_reference_image: ClassVar[bool] = True   # 参考图当条件（TI2I，没有 strength 语义）
    supports_condition_image: ClassVar[bool] = True
    #: 17.5 GB 的 Qwen3-VL 压到 4-bit（实测 5.96 GiB）后才能和 13.9 GiB 的主干同驻 32 GB 卡，
    #: 这是「任意 prompt 在线推理」的唯一可行路径（见 docs/EVIDENCE.md §9.11）。
    supports_text_encoder_quant: ClassVar[bool] = True
    size_multiple: ClassVar[int] = 32          # vae_scale_factor(16) × 2

    def load(self, *, path: Any = None, model_dtype: torch.dtype = torch.bfloat16,
             decoder_dtype: torch.dtype | None = None, device: str = "cuda",
             with_text_encoder: bool = False, text_encoder_quant: str | None = None,
             verbose: bool = True):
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
        self._last_root = root            # attach_text_encoder 复用同一个目录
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

    def attach_text_encoder(self, pipe, *, quant: str | None = None,
                            model_dtype: torch.dtype = torch.bfloat16, device: str = "cuda",
                            verbose: bool = True):
        """在**主干预处理完成之后**挂载 TE；`quant="nf4"` 时压到 4-bit 并常驻 GPU。

        4-bit TE 实测 5.96 GiB（原生 16.3 GiB），与 13.9 GiB 主干共 19.9 GiB，
        这是任意 prompt 在线编码的前提。权重缓存在 HF cache 里，第二次加载约 9 s。
        """
        from transformers import Qwen3VLForConditionalGeneration

        root = Path(getattr(self, "_last_root", None) or self.default_path())
        t0 = time.time()
        if quant:
            from transformers import BitsAndBytesConfig

            from ..paths import cache_root

            kind = str(quant).lower()
            if kind not in ("nf4", "4bit", "int4"):
                raise ValueError(f"不支持的 TE 量化 {quant!r}；本卡可用的是 nf4"
                                 f"（bnb int8 内核要求 sm_75+）")
            # 4-bit 权重落盘复用：每次启动现量化要 15 s（冷盘上百秒），落盘后重载只要 5 s。
            # 5.94 GiB 磁盘换掉启动等待，对常驻服务是划算的。
            quant_dir = cache_root() / f"{self.name}-te-{kind}"
            if (quant_dir / "config.json").exists():
                te = Qwen3VLForConditionalGeneration.from_pretrained(
                    quant_dir, device_map={"": device})
                if verbose:
                    print(f"[load] TE {kind} 从 {quant_dir} 复用（免量化）", flush=True)
            else:
                cfg = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                         bnb_4bit_compute_dtype=torch.float16,
                                         bnb_4bit_use_double_quant=True)
                te = Qwen3VLForConditionalGeneration.from_pretrained(
                    root / "text_encoder", quantization_config=cfg, device_map={"": device})
                try:
                    te.save_pretrained(quant_dir)
                    if verbose:
                        print(f"[load] TE {kind} 量化并缓存到 {quant_dir}", flush=True)
                except Exception as exc:      # 存不下来不影响本次服务
                    if verbose:
                        print(f"[warn] TE {kind} 落盘失败（{exc}），本次仍可服务", flush=True)
            pipe.text_encoder = te
        else:
            te = Qwen3VLForConditionalGeneration.from_pretrained(
                root / "text_encoder", dtype=model_dtype)
            pipe.text_encoder = te.to(device)
        if verbose:
            alloc = torch.cuda.memory_allocated() / 2**30 if torch.cuda.is_available() else 0.0
            print(f"[load] TE {quant or dtype_name(model_dtype)} 挂载到 {device} "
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

    def encode(self, pipe, prompt: str, device: str = "cuda", image: Any = None,
               output_resolution: int = 1024) -> GenerationConditions:
        """编码文本（`image` 给定时走 TI2I 模板，把参考图当视觉上下文）。

        两个必须自己做的预处理（pipeline 的 `__call__` 里做，这里不走它）：

        - **先按 `output_resolution²` 面积缩放**（与 `calculate_dimensions` 同一条公式，
          32 的倍数）。直接把原图塞进视觉塔会炸：3200×1120 的草图约 1.8 万 patch token，
          视觉塔注意力要一次分配 11.7 GiB；
        - **通道数保持 4（RGBA）**：这个 VAE 的 `in_channels = 4`，而 `VaeImageProcessor`
          的 `do_convert_rgb=False` 原样保留通道数 —— RGB 图会变 3 通道，VAE encode 形状不匹配。
        """
        te = getattr(pipe, "text_encoder", None)
        if te is None:
            raise RuntimeError("pipeline 没有 text_encoder，无法编码文本条件")
        try:
            te_dev = next(te.parameters()).device
        except StopIteration:
            te_dev = torch.device(device)
        if image is not None:
            from diffusers.pipelines.qwenimage21.pipeline_qwenimage21 import calculate_dimensions

            image = image if isinstance(image, list) else [image]
            resized = []
            for img in image:
                if getattr(img, "mode", "RGBA") != "RGBA":
                    img = img.convert("RGBA")
                w, h, _ = calculate_dimensions(output_resolution * output_resolution,
                                               img.size[0] / img.size[1])
                resized.append(pipe.image_processor.resize(img, width=w, height=h))
            image = resized
        # 必须 no_grad：17.5 GB 的 TE 在跑到视觉塔时若开 autograd，`1024²` 参考图那次 forward
        # 的中间激活要 14 GiB（实测：关掉后峰值 19.1 GiB，开着直接 OOM）。
        with torch.inference_mode():
            pe = pipe.encode_prompt(prompt=prompt, image=image, device=te_dev,
                                    num_images_per_prompt=1)
        if isinstance(pe, (tuple, list)):
            prompt_embeds = pe[0]
            prompt_embeds_mask = pe[1] if len(pe) > 1 else None
            image_pad_mask = pe[2] if len(pe) > 2 else None
        else:
            prompt_embeds, prompt_embeds_mask, image_pad_mask = pe, None, None
        extras: dict[str, Any] = {}
        if torch.is_tensor(prompt_embeds_mask):
            extras["prompt_embeds_mask"] = prompt_embeds_mask
        if image is not None and torch.is_tensor(image_pad_mask):
            extras["image_pad_mask"] = image_pad_mask
            # `image_pad_mask` 的槽位数由**编码时**的 `output_resolution` 决定（每个槽 = 2×2
            # 个 latent token），所以跑的时候必须沿用同一个值，不能按当前 size 重算。
            extras["output_resolution"] = int(output_resolution)
        return GenerationConditions(prompt=prompt, tensors=[prompt_embeds], extras=extras,
                                    image=(image[0] if image else None)).to(device)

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

        neg = conditions.extras.get("negative_prompt_embeds")
        neg_mask = conditions.extras.get("negative_prompt_embeds_mask")
        if gs > 1.0 and not torch.is_tensor(neg):
            # `true_cfg_scale > 1` 才会走 CFG（每步 2 次 forward）。官方 Turbo 不建议开，
            # 但这条消融口要能跑：负向条件走缓存（和正向一样，不需要 TE 驻留）。
            from ..runtime.cache import load_negative_conditions

            neg_cond = load_negative_conditions(self, dtype=conditions.tensors[0].dtype, device=dev)
            if neg_cond is None:
                raise RuntimeError(
                    f"true_cfg_scale={gs:g} > 1 需要负向条件，但没有负向缓存；"
                    f"先跑：volta-t2iopt cache embeds --model {self.name}"
                )
            neg = neg_cond.tensors[0]
            neg_mask = neg_cond.extras.get("prompt_embeds_mask", neg_mask)
        if torch.is_tensor(neg):
            kwargs["negative_prompt_embeds"] = neg.to(dev)
        if torch.is_tensor(neg_mask):
            kwargs["negative_prompt_embeds_mask"] = neg_mask.to(dev)
        if torch.is_tensor(conditions.extras.get("prompt_embeds_mask")):
            kwargs["prompt_embeds_mask"] = conditions.extras["prompt_embeds_mask"].to(dev)

        image = conditions.image
        if image is not None and gs > 1.0:
            raise RuntimeError(
                "参考图条件与 CFG 不能同时用：缓存的负向条件没有对应参考图的视觉上下文，"
                "注入同一个 `image_pad_mask` 会让两路 token 布局错位。"
            )
        if image is not None:
            # 参考图当条件（TI2I）：文本条件里已经带好了视觉上下文（`encode(image=...)`），
            # 这里只需要把同一张图交给 pipeline 让它用 VAE 编码成前置 latent token。
            # `output_resolution` 决定参考图被预处理到多大（按面积）：默认 1024 会让 512²
            # 目标的参考图仍是 1024² 面积（4096 token，反而比目标还多），所以按目标分辨率传。
            kwargs["image"] = image if isinstance(image, list) else [image]
            kwargs["output_resolution"] = int(
                conditions.extras.get("output_resolution") or size
            )
            # `image_pad_mask` 不是 `__call__` 的形参：它由 `_inject_image_pad_mask` 在
            # `encode_prompt` 那一层注入（见下方的上下文管理器）。

        # VAE 已按 `decoder_fp16` 转成 fp16，而参考图像素来自去噪精度那一侧（bf16）
        # 参考图这一路要同时补两件事：VAE 编码的 dtype 桥（VAE 是 fp16、像素来自 bf16 侧），
        # 以及 ensemble `encode_prompt` 的 `image_pad_mask` 注入。
        if image is not None:
            with vae_encode_dtype_bridge(pipe.vae, conditions.tensors[0].dtype), \
                    _inject_image_pad_mask(pipe, conditions.extras.get("image_pad_mask")):
                out = pipe(**kwargs)
        else:
            out = pipe(**kwargs)
        images = out[0] if isinstance(out, (tuple, list)) else out
        return list(images) if isinstance(images, (list, tuple)) else [images]

    def run_img2img(self, pipe, conditions: GenerationConditions, *, image: Any, strength: float,
                    steps: int, width: int, height: int, seed: int = 0,
                    output_type: str = "pil", callback=None,
                    guidance_scale: float | None = None, num_images: int = 1) -> list:
        """Qwen-Image-2.1 的参考图是**条件 token**，不是 strength 型初始 latent。

        这一条只能走离线条件（`cache cond`）：文本侧的视觉上下文必须由 17.5 GB 的 TE 产生，
        而它与 14 GB DiT 在 32 GB 卡上放不下 —— 引擎（常驻 DiT）里没有 TE 可调，
        照片就编不进条件。所以这里明确报错并给出可行做法，而不是静默降级成纯文生图。
        """
        raise NotImplementedError(
            "Qwen-Image-2.1 的参考图是条件 token（需要 TE 编码），不能在只加载 DiT 的引擎里临时指定。"
            "先用 `volta-t2iopt cache cond --model qwen-image-2.1-turbo --image <图片> --prompt <提示词>` "
            "离线生成条件文件，再用 `infer --cond <文件>`（或 `bench/validate --cond`）运行。"
        )
