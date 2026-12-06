"""离线产物缓存：把"每轮实验都要付的加载成本"一次性付清。

这台机器的真实约束：30 GB 内存 + 8 GB swap，顺序读盘约 100 MB/s。把整条 pipeline（20 GB）
读进 RAM 会直接把 swap 打满。所以缓存的每一步都**只加载需要的组件**。

两类产物（都落在 `cache_root()`，不进仓库）：

1. `z-image-turbo-bf16/`：bf16 权重。原盘是 23 GB 的 F32 存储，每次现转一遍要 2 分钟；
   注意**不再缓存 fp16 权重** —— bf16→fp16 在 GPU 上是就地精转（12 GB 显存带宽，<0.1 s），
   落 15 GB 到磁盘反而要多付 2.5 分钟的写盘。
2. `prompt_embeds_bf16.pt`：固定 prompt 的文本条件。Qwen3-4B 的 TE 在磁盘上 7.5 GB，
   而它只跑一次（0.33 s）；跳过它能把加载时间砍掉一大半。
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import torch

from ..config import dtype_from_str, dtype_name
from ..models.base import GenerationConditions, ModelAdapter, WeightCacheSpec
from ..paths import cache_root
from ..prompts import NEGATIVE_KEY, NEGATIVE_PROMPT, PROMPTS


class Tick:
    def __init__(self) -> None:
        self.t0 = time.time()

    def __call__(self, msg: str) -> float:
        dt = time.time() - self.t0
        print(f"[{dt:7.1f} s] {msg}", flush=True)
        self.t0 = time.time()
        return dt


def dir_size(d: Path) -> float:
    if not d.exists():
        return 0.0
    return sum(f.stat().st_size for f in d.rglob("*") if f.is_file()) / 2**30


def _resolve(spec: str):
    import importlib
    mod_name, _, cls_name = spec.partition(":")
    return getattr(importlib.import_module(mod_name), cls_name)


def build_weight_cache(adapter: ModelAdapter, src: Path | None = None, dst: Path | None = None,
                       dtype: torch.dtype = torch.bfloat16, force: bool = False,
                       verbose: bool = True) -> Path:
    """把原始 F32 仓库逐组件转成目标精度另存（只碰 spec 里列出的组件）。"""
    import shutil

    spec: WeightCacheSpec | None = adapter.cache_spec
    if spec is None:
        raise ValueError(f"{adapter.name} 不需要权重缓存（原生精度即可）")
    root = cache_root()
    src = Path(src or root / adapter.source_dirname)
    dst = Path(dst or root / adapter.cache_dirname)

    tick = Tick()
    dst.mkdir(parents=True, exist_ok=True)
    for f in spec.copy_files:
        if (src / f).exists():
            shutil.copy2(src / f, dst / f)
    for comp in spec.copy_dirs:
        if not (src / comp).exists() or (dst / comp).exists():
            continue
        shutil.copytree(src / comp, dst / comp, dirs_exist_ok=True)
        if verbose:
            print(f"    copy {comp} ({dir_size(dst / comp):.2f} GiB)", flush=True)

    for comp, spec_str in spec.components.items():
        target = dst / comp
        if not force and (target / "config.json").exists():
            if verbose:
                print(f"    {comp} 已存在（{dir_size(target):.1f} GiB），跳过", flush=True)
            continue
        cls = _resolve(spec_str)
        model = cls.from_pretrained(src / comp, dtype=dtype)
        model.save_pretrained(target, safe_serialization=True)
        del model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        tick(f"{comp} -> {dtype_name(dtype)} ({dir_size(target):.1f} GiB)")
    return dst


def embed_cache_path(adapter: ModelAdapter, dtype: torch.dtype) -> Path:
    return cache_root() / f"{adapter.name}-cache" / f"prompt_embeds_{dtype_name(dtype)}.pt"


def build_prompt_embeds(adapter: ModelAdapter, *, weights_dir: Path | None = None,
                        dtype: torch.dtype = torch.bfloat16, force: bool = False,
                        device: str = "cuda", verbose: bool = True) -> Path:
    """只加载 TE 跑一遍固定 prompt，把条件存成 .pt。"""
    path = embed_cache_path(adapter, dtype)
    if path.exists() and not force:
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    tick = Tick()
    pipe = adapter.load_for_encoding(path=weights_dir, model_dtype=dtype,
                                     device=device, verbose=verbose)
    tick("加载文本编码器")

    payload: dict[str, Any] = {"prompts": dict(PROMPTS), "from_dtype": dtype_name(dtype),
                               "embeds": {}}

    def _store(key: str, cond) -> None:
        payload["embeds"][key] = dict(
            tensors=[t.detach().to("cpu", dtype if t.is_floating_point() else t.dtype)
                     for t in cond.tensors],
            extras={k: (v.detach().to("cpu", dtype if v.is_floating_point() else v.dtype)
                        if torch.is_tensor(v) else v)
                    for k, v in cond.extras.items()},
        )

    for name, prompt in PROMPTS:
        cond = adapter.encode(pipe, prompt, device=device)
        _store(name, cond)
        if verbose:
            shapes = [tuple(t.shape) for t in cond.tensors[:2]]
            print(f"    {name:10s} {len(cond.tensors)} 层 {shapes}", flush=True)
    tick(f"编码 {len(PROMPTS)} 条 prompt")

    # 负向条件：`true_cfg_scale > 1` 时才会用到（Qwen-Image 2.1 官方就不开 CFG，这里只留消融口）。
    # 一次只多 0.5 s，但它让“CFG 到底值不值”能用 CLI 复现，而不是靠临时脚本。
    cond = adapter.encode(pipe, NEGATIVE_PROMPT, device=device)
    _store(NEGATIVE_KEY, cond)
    payload["prompts"][NEGATIVE_KEY] = NEGATIVE_PROMPT
    if verbose:
        print(f"    {NEGATIVE_KEY:10s} {tuple(cond.tensors[0].shape)} (CFG 用)", flush=True)

    torch.save(payload, path)
    if verbose:
        print(f"-> {path} ({path.stat().st_size / 2**20:.1f} MiB)", flush=True)
    return path


# 迁移期兼容：旧脚本（t2i/build_cache.py）的文件名与格式
_LEGACY_NAMES = {torch.bfloat16: "prompt_embeds_bf16.pt", torch.float16: "prompt_embeds_fp16.pt"}


def _find_embed_file(adapter: ModelAdapter, dtype: torch.dtype) -> Path | None:
    path = embed_cache_path(adapter, dtype)
    if path.exists():
        return path
    legacy = path.with_name(_LEGACY_NAMES.get(dtype, "prompt_embeds_bf16.pt"))
    return legacy if legacy.exists() else None


#: 缓存跨精度回退顺序：没有目标精度就退到最近的可用精度再上/下转。
#: 这条是为了 ``--model-dtype float32``（fp32 真值参考）能在只有 bf16 缓存时跑起来，
#: 而且**参考与候选两侧用的是同一份条件张量**，对比只反映 transformer 的精度差异。
_CAST_FALLBACK = (torch.bfloat16, torch.float16, torch.float32)
_CAST_NOTICE: set[str] = set()


def _find_embed_any(adapter: ModelAdapter, dtype: torch.dtype
                    ) -> tuple[Path, torch.dtype] | None:
    """先找精确精度的缓存；找不到就按回退顺序找别的精度。"""
    for cand in (dtype, *[d for d in _CAST_FALLBACK if d is not dtype]):
        path = _find_embed_file(adapter, cand)
        if path is not None:
            return path, cand
    return None


def load_conditions(adapter: ModelAdapter, prompt: str, *, dtype: torch.dtype | None = None,
                    device: str = "cuda") -> GenerationConditions:
    """从缓存读条件；缓存缺失就报错并给出构建命令（不静默回退到加载 TE）。

    `dtype` 缺缓存时会退到最近的可用精度并上转（一次提示），例如 `float32` ← `bfloat16`。
    """
    dt = dtype or torch.bfloat16
    found = _find_embed_any(adapter, dt)
    if found is None:
        raise FileNotFoundError(
            f"没有条件缓存 {embed_cache_path(adapter, dt)}；先跑："
            f"volta-t2iopt cache embeds --model {adapter.name}")
    path, src_dt = found
    if src_dt is not dt and (adapter.name, str(dt), str(src_dt)) not in _CAST_NOTICE:
        _CAST_NOTICE.add((adapter.name, str(dt), str(src_dt)))
        print(f"[cache] 没有 {dtype_name(dt)} 条件缓存，用 {path.name} 上转到 {dtype_name(dt)}"
              f"（两侧一致，不影响对拍）", flush=True)
    blob = torch.load(path, map_location="cpu", weights_only=True)
    key = prompt
    if key not in blob["embeds"]:
        from ..prompts import BY_NAME
        key = next((k for k, v in BY_NAME.items() if v == prompt), None)
    if key is None or key not in blob["embeds"]:
        avail = sorted(blob["embeds"])
        raise KeyError(f"条件缓存里没有这条 prompt（可用 {avail}）；或用完整 prompt 重建缓存")
    item = blob["embeds"][key]
    if isinstance(item, list):          # 旧格式：直接是 list[tensor]
        item = dict(tensors=item, extras={})

    def _move(t):                   # 上转只在 dtype 不同的时候发生（同精度是 no-op）；掩码保持整数/布尔
        if not torch.is_tensor(t):
            return t
        return t.to(device=device, dtype=dt) if t.is_floating_point() else t.to(device=device)

    return GenerationConditions(prompt=key,
                                tensors=[_move(t) for t in item["tensors"]],
                                extras={k: _move(v) for k, v in item.get("extras", {}).items()})


def pipe_model_dtype(pipe, adapter: ModelAdapter) -> torch.dtype:
    """条件张量该用什么精度：**跟随实际加载的模型**，而不是适配器的原生精度。

    否则 `--model-dtype float32`（fp32 真值参考）会拿着 bf16 条件张量去喂 fp32 权重，
    矩阵乘直接 dtype 不匹配 —— 这正是历史文档里“对 fp32 真值 SSIM”那条结论用当前 CLI
    复现不出来的原因。
    """
    try:
        denoiser = adapter.denoiser(pipe)
    except Exception:
        denoiser = getattr(pipe, "transformer", None) or getattr(pipe, "unet", None)
    for p in getattr(denoiser, "parameters", lambda: iter(()))():
        return p.dtype
    vae = getattr(pipe, "vae", None)
    for p in getattr(vae, "parameters", lambda: iter(()))():
        return p.dtype
    return getattr(adapter, "native_dtype", torch.bfloat16)


def prepare_conditions(pipe, adapter: ModelAdapter, prompt: str, *, use_cache: bool = True,
                       dtype: torch.dtype | None = None,
                       device: str = "cuda") -> GenerationConditions:
    """优先用缓存；没有缓存就走 TE（要求 pipe 里有 TE）。"""
    dt = dtype or pipe_model_dtype(pipe, adapter)
    if use_cache:
        try:
            return load_conditions(adapter, prompt, dtype=dt, device=device)
        except (FileNotFoundError, KeyError):
            pass
    if getattr(pipe, "text_encoder", None) is None:
        raise RuntimeError("pipeline 没有文本编码器，也没有条件缓存；"
                           "先跑 volta-t2iopt cache embeds")
    return adapter.encode(pipe, prompt, device=device).to(device)


def load_negative_conditions(adapter: ModelAdapter, *, dtype: torch.dtype | None = None,
                             device: str = "cuda") -> GenerationConditions | None:
    """CFG 用的负向条件；没有缓存就返回 None（由调用方决定报错还是退回不开 CFG）。"""
    try:
        return load_conditions(adapter, NEGATIVE_KEY, dtype=dtype, device=device)
    except (FileNotFoundError, KeyError):
        return None


# --------------------------------------------------------------------- 图条件（参考图）
def condition_dir(adapter: ModelAdapter) -> Path:
    return cache_root() / f"{adapter.name}-cache" / "cond"


def condition_path(adapter: ModelAdapter, prompt: str, image, size: int,
                   dtype: torch.dtype) -> Path:
    """条件文件按 (prompt, 图片字节, 目标分辨率, 精度) 哈希命名 —— 同图同词复用，不同则新建。"""
    import hashlib
    import io

    h = hashlib.sha1()
    h.update(prompt.encode("utf-8"))
    h.update(f"|{size}|{dtype_name(dtype)}".encode())
    if image is not None:
        buf = io.BytesIO()
        image.save(buf, format="PNG")
        h.update(buf.getvalue())
    return condition_dir(adapter) / f"cond_{h.hexdigest()[:16]}.pt"


def save_condition(adapter: ModelAdapter, cond: GenerationConditions, path: Path,
                   *, size: int, dtype: torch.dtype, verbose: bool = True) -> Path:
    """把一份条件（含参考图）落盘：TE 只需跑一次，之后推理不加载 TE。"""
    import io

    # `output_resolution` 决定参考图被编码到多大面积（→ `image_pad_mask` 的槽位数），
    # 必须和条件一起存：跑的时候若按目标分辨率重算，掩码与 latent 序列就错位。
    output_resolution = int(cond.extras.get("output_resolution") or size)
    payload: dict[str, Any] = {
        "prompt": cond.prompt,
        "size": int(size),
        "output_resolution": output_resolution,
        "dtype": dtype_name(dtype),
        "tensors": [t.detach().to("cpu", dtype if t.is_floating_point() else t.dtype)
                    for t in cond.tensors],
        "extras": {k: (v.detach().to("cpu", dtype if v.is_floating_point() else v.dtype)
                       if torch.is_tensor(v) else v)
                   for k, v in cond.extras.items()},
        "image_png": None,
    }
    if cond.image is not None:
        buf = io.BytesIO()
        cond.image.save(buf, format="PNG")
        payload["image_png"] = buf.getvalue()

    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, path)
    if verbose:
        kinds = [f"{k}{tuple(v.shape)}" for k, v in cond.extras.items() if torch.is_tensor(v)]
        print(f"-> {path} ({path.stat().st_size / 2**20:.2f} MiB)"
              f"{' 含参考图' if payload['image_png'] else ''} 条件 z: {kinds}", flush=True)
    return path


def load_condition(path: Path | str, *, device: str = "cuda",
                   dtype: torch.dtype | None = None) -> GenerationConditions:
    """读回 `save_condition` 的条件（`dtype` 给定就做一次精度转换，掩码保持整数/布尔）。"""
    import io

    from PIL import Image

    blob = torch.load(Path(path), map_location="cpu", weights_only=False)
    dt = dtype or dtype_from_str(blob.get("dtype", "bfloat16"))
    image = None
    if blob.get("image_png"):
        image = Image.open(io.BytesIO(blob["image_png"])).convert("RGBA")

    def _move(t):                    # 浮点张量按目标精度上卡；掩码保持整数/布尔
        return t.to(device=device, dtype=dt) if t.is_floating_point() else t.to(device=device)

    extras = {k: (_move(v) if torch.is_tensor(v) else v)
              for k, v in blob.get("extras", {}).items()}
    # 老文件没有这个字段：退回构建时的 size（当年就是按它编码的）
    extras.setdefault("output_resolution",
                      int(blob.get("output_resolution") or blob.get("size") or 0) or None)
    if extras.get("output_resolution") is None:
        extras.pop("output_resolution")

    return GenerationConditions(
        prompt=blob.get("prompt", ""),
        tensors=[_move(t) for t in blob["tensors"]],
        extras=extras,
        image=image,
    )


def build_condition(adapter: ModelAdapter, *, prompt: str, image=None, size: int | None = None,
                    weights_dir: Path | None = None, dtype: torch.dtype = torch.bfloat16,
                    device: str = "cuda", force: bool = False,
                    verbose: bool = True) -> Path:
    """只加载 TE 编一条条件（可选参考图）并落盘；已有的同哈希条件直接复用。"""
    size = int(size or adapter.default_size)
    path = condition_path(adapter, prompt, image, size, dtype)
    if path.exists() and not force:
        if verbose:
            print(f"[skip] 已存在条件文件：{path}", flush=True)
        return path

    tick = Tick()
    pipe = adapter.load_for_encoding(path=weights_dir, model_dtype=dtype,
                                     device=device, verbose=verbose)
    tick("加载文本编码器")
    with torch.inference_mode():
        cond = adapter.encode(pipe, prompt, device=device, image=image,
                              output_resolution=size)
    tick("编码条件" + ("（含参考图）" if image is not None else ""))
    return save_condition(adapter, cond, path, size=size, dtype=dtype, verbose=verbose)
