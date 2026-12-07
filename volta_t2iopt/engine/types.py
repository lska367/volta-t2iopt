"""推理引擎核心数据类型与异常定义。"""

from __future__ import annotations

import base64
import io
import tomllib
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

import torch

from ..config import dtype_name
from ..runtime.timing import StageTiming

OutputType = Literal["pil", "latent", "png_bytes", "base64"]


class EngineError(RuntimeError):
    """推理引擎通用异常。"""


class EngineNotLoadedError(EngineError):
    """引擎尚未加载模型就发起推理。"""


class QueueFullError(EngineError):
    """请求队列已满（用于背压与 HTTP 429）。"""


class RequestValidationError(ValueError):
    """生成请求参数不合法（用于 HTTP 400）。"""


@dataclass
class EngineConfig:
    """Volta T2I 推理引擎配置。

    支持代码构造或从 TOML 文件（如 `configs/engine_v100.toml`）加载。
    """

    model: str = "z-image-turbo"
    path: str | Path | None = None
    preset: str = "auto"
    device: str = "cuda"
    model_dtype: str | torch.dtype | None = None
    with_text_encoder: bool = False
    offload_text_encoder: bool = False
    #: TE 量化档（"nf4" 目前只有 Qwen-Image-2.1 支持）。给定时 TE 与主干**同时驻留 GPU**，
    #: 任意 prompt 都能在线编码；此时 `offload_text_encoder` 会被忽略。
    text_encoder_quant: str | None = None
    use_disk_embed_cache: bool = True
    prompt_cache_size: int = 128
    warmup_on_load: bool = False
    warmup_size: int = 512
    warmup_steps: int = 1
    max_queue_size: int = 32
    default_timeout_s: float | None = None
    enable_vae_slicing: bool = False
    enable_vae_tiling: bool = False
    auto_empty_cache: bool = False
    measure_capability: bool = False
    verbose: bool = True

    @classmethod
    def from_toml(cls, path: str | Path) -> "EngineConfig":
        blob = tomllib.loads(Path(path).read_text())
        eng = blob.get("engine", blob)
        valid_fields = cls.__dataclass_fields__
        kwargs = {k: v for k, v in eng.items() if k in valid_fields}
        return cls(**kwargs)

    def to_dict(self) -> dict[str, Any]:
        return dict(
            model=self.model,
            path=str(self.path) if self.path is not None else None,
            preset=self.preset,
            device=self.device,
            model_dtype=(dtype_name(self.model_dtype)
                         if isinstance(self.model_dtype, torch.dtype) else self.model_dtype),
            with_text_encoder=self.with_text_encoder,
            offload_text_encoder=self.offload_text_encoder,
            text_encoder_quant=self.text_encoder_quant,
            use_disk_embed_cache=self.use_disk_embed_cache,
            prompt_cache_size=self.prompt_cache_size,
            warmup_on_load=self.warmup_on_load,
            warmup_size=self.warmup_size,
            warmup_steps=self.warmup_steps,
            max_queue_size=self.max_queue_size,
            default_timeout_s=self.default_timeout_s,
            enable_vae_slicing=self.enable_vae_slicing,
            enable_vae_tiling=self.enable_vae_tiling,
            auto_empty_cache=self.auto_empty_cache,
            measure_capability=self.measure_capability,
            verbose=self.verbose,
        )


@dataclass
class GenerationRequest:
    """单次文生图推理请求。"""

    prompt: str
    negative_prompt: str | None = None
    width: int | None = None
    height: int | None = None
    steps: int | None = None
    guidance_scale: float | None = None
    seed: int | None = None
    num_images: int = 1
    output_type: OutputType = "pil"
    request_id: str = field(default_factory=lambda: uuid.uuid4().hex[:12])
    # 参考图（图生图）：base64 或 data URL；strength ∈ (0, 1]，越大越偏离参考图
    image: str | None = field(default=None, repr=False)
    strength: float | None = None
    # 预先算好的条件（`cache cond` 产出）。给出时跳过文本编码——TE 与 DiT 无法同时驻留的
    # 模型（如 Qwen-Image-2.1-Turbo）只能走这条路把「参考图条件」带进推理。
    conditions: Any = field(default=None, repr=False)

    @property
    def has_reference(self) -> bool:
        return bool(self.image)

    def reference_pil(self) -> Any:
        """解码参考图为 RGB PIL.Image（结果缓存在实例上，避免重复解码）。"""
        cached = self.__dict__.get("_ref_pil")
        if cached is not None:
            return cached
        img = decode_reference_image(self.image or "")
        self.__dict__["_ref_pil"] = img
        return img

    def effective_strength(self, default: float = 0.6) -> float:
        return float(self.strength) if self.strength is not None else default

    def validate(self, *, default_size: int = 1024, default_steps: int = 9) -> tuple[int, int, int]:
        if not isinstance(self.prompt, str) or not self.prompt.strip():
            raise RequestValidationError("prompt 必须是非空字符串")
        w = int(self.width if self.width is not None else default_size)
        h = int(self.height if self.height is not None else default_size)
        s = int(self.steps if self.steps is not None else default_steps)
        if w < 64 or h < 64 or w > 4096 or h > 4096:
            raise RequestValidationError(f"分辨率超出范围 [64, 4096]：{w}x{h}")
        if w % 8 != 0 or h % 8 != 0:
            raise RequestValidationError(f"width/height 必须为 8 的倍数：{w}x{h}")
        if s < 1 or s > 200:
            raise RequestValidationError(f"steps 必须在 [1, 200] 之间：{s}")
        if self.num_images < 1 or self.num_images > 16:
            raise RequestValidationError(f"num_images 必须在 [1, 16] 之间：{self.num_images}")
        if self.output_type not in ("pil", "latent", "png_bytes", "base64"):
            raise RequestValidationError(f"不支持的 output_type：{self.output_type!r}")
        if self.guidance_scale is not None and self.guidance_scale < 0:
            raise RequestValidationError(f"guidance_scale 不能为负：{self.guidance_scale}")
        if self.has_reference:
            st = self.effective_strength()
            if not 0.0 < st <= 1.0:
                raise RequestValidationError(f"strength 必须在 (0, 1] 之间：{st}")
            if effective_img2img_steps(s, st) < 1:
                raise RequestValidationError(
                    f"steps × strength 过小（{s} × {st}），实际去噪步数为 0，请增大 steps 或 strength")
            self.reference_pil()  # 尽早暴露非法图片
        elif self.strength is not None:
            raise RequestValidationError("传了 strength 但没有参考图 image")
        return w, h, s

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "GenerationRequest":
        width = data.get("width")
        height = data.get("height")
        if "size" in data and data["size"] is not None:
            raw = data["size"]
            if isinstance(raw, str) and "x" in raw.lower():
                parts = raw.lower().split("x", 1)
                try:
                    width = width or int(parts[0])
                    height = height or int(parts[1])
                except ValueError as exc:
                    raise RequestValidationError(f"非法 size 格式：{raw!r}") from exc
            else:
                try:
                    sz = int(raw)
                except (TypeError, ValueError) as exc:
                    raise RequestValidationError(f"非法 size 值：{raw!r}") from exc
                width = width or sz
                height = height or sz
        return cls(
            prompt=data.get("prompt", ""),
            negative_prompt=data.get("negative_prompt"),
            width=int(width) if width is not None else None,
            height=int(height) if height is not None else None,
            steps=int(data["steps"]) if data.get("steps") is not None else None,
            guidance_scale=(float(data["guidance_scale"])
                            if data.get("guidance_scale") is not None else None),
            seed=int(data["seed"]) if data.get("seed") is not None else None,
            num_images=int(data.get("num_images", data.get("n", 1))),
            output_type=data.get("output_type", "pil"),
            request_id=str(data.get("request_id") or uuid.uuid4().hex[:12]),
            image=data.get("image") or None,
            strength=float(data["strength"]) if data.get("strength") is not None else None,
        )


@dataclass
class GenerationResponse:
    """单次文生图推理响应。"""

    request_id: str
    model: str
    prompt: str
    seed: int
    width: int
    height: int
    steps: int
    output_type: OutputType
    images: list[Any] = field(default_factory=list)
    timing: StageTiming = field(default_factory=StageTiming)
    queue_wait_ms: float = 0.0
    cache_hit: bool = False
    meta: dict[str, Any] = field(default_factory=dict)

    @property
    def image(self) -> Any:
        return self.images[0] if self.images else None

    def save(self, path: str | Path) -> list[Path]:
        """保存生成结果为 PNG 文件（支持单文件路径或输出目录）。"""
        target = Path(path)
        saved: list[Path] = []
        if len(self.images) == 1 and target.suffix.lower() in (".png", ".jpg", ".jpeg", ".webp"):
            target.parent.mkdir(parents=True, exist_ok=True)
            _write_image(self.images[0], self.output_type, target)
            return [target]

        target.mkdir(parents=True, exist_ok=True)
        for idx, img in enumerate(self.images):
            suffix = f"_{idx}" if len(self.images) > 1 else ""
            out = target / f"{self.model}_{self.width}x{self.height}_s{self.seed}_{self.request_id}{suffix}.png"
            _write_image(img, self.output_type, out)
            saved.append(out)
        return saved

    def to_dict(self, *, include_images: bool = False) -> dict[str, Any]:
        payload: dict[str, Any] = dict(
            request_id=self.request_id,
            model=self.model,
            prompt=self.prompt,
            seed=self.seed,
            width=self.width,
            height=self.height,
            steps=self.steps,
            output_type=self.output_type,
            num_images=len(self.images),
            queue_wait_ms=round(self.queue_wait_ms, 2),
            cache_hit=self.cache_hit,
            timing=self.timing.to_dict(),
            meta=self.meta,
        )
        if include_images:
            payload["images"] = [encode_image_base64(img, self.output_type) for img in self.images]
        return payload


MAX_REFERENCE_PIXELS = 4096 * 4096


def effective_img2img_steps(steps: int, strength: float) -> int:
    """与 diffusers img2img `get_timesteps` 一致：实际执行的去噪步数。"""
    init_timestep = min(steps * strength, steps)
    t_start = int(max(steps - init_timestep, 0))
    return steps - t_start


def decode_reference_image(data: str) -> Any:
    """解析 base64 / data URL 参考图为 RGB PIL.Image。"""
    from PIL import Image, UnidentifiedImageError

    if not isinstance(data, str) or not data:
        raise RequestValidationError("image 必须是 base64 字符串或 data URL")
    raw = data.split(",", 1)[1] if data.startswith("data:") else data
    try:
        blob = base64.b64decode(raw, validate=False)
    except (ValueError, TypeError) as exc:
        raise RequestValidationError(f"image base64 解码失败：{exc}") from exc
    try:
        img = Image.open(io.BytesIO(blob))
        if img.width * img.height > MAX_REFERENCE_PIXELS:
            raise RequestValidationError(f"参考图过大：{img.width}x{img.height}")
        img.load()
    except (UnidentifiedImageError, OSError) as exc:
        raise RequestValidationError("无法识别的参考图格式（支持 PNG / JPEG / WebP 等）") from exc
    if img.mode in ("RGBA", "LA", "P"):
        bg = Image.new("RGB", img.size, (255, 255, 255))
        rgba = img.convert("RGBA")
        bg.paste(rgba, mask=rgba.split()[-1])
        return bg
    return img.convert("RGB")


def fit_reference(img: Any, width: int, height: int) -> Any:
    """等比缩放 + 居中裁剪到目标尺寸（不拉伸变形）。"""
    from PIL import Image

    scale = max(width / img.width, height / img.height)
    nw, nh = max(width, round(img.width * scale)), max(height, round(img.height * scale))
    img = img.resize((nw, nh), Image.LANCZOS)
    left, top = (nw - width) // 2, (nh - height) // 2
    return img.crop((left, top, left + width, top + height))


def image_to_png_bytes(img: Any, output_type: str = "pil") -> bytes:
    if output_type == "png_bytes" and isinstance(img, (bytes, bytearray)):
        return bytes(img)
    if output_type == "base64" and isinstance(img, str):
        return base64.b64decode(img)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def encode_image_base64(img: Any, output_type: str = "pil") -> str:
    if output_type == "base64" and isinstance(img, str):
        return img
    return base64.b64encode(image_to_png_bytes(img, output_type)).decode("ascii")


def _write_image(img: Any, output_type: str, path: Path) -> None:
    if output_type == "pil":
        img.save(path)
    elif output_type == "png_bytes":
        path.write_bytes(bytes(img))
    elif output_type == "base64":
        path.write_bytes(base64.b64decode(img))
    elif output_type == "latent":
        pt = path.with_suffix(".pt")
        torch.save(img.detach().float().cpu(), pt)
    else:
        raise EngineError(f"无法保存 output_type={output_type!r}")
