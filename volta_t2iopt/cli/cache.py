"""cache：离线产物（bf16 权重 / prompt 条件 / 图条件）。"""

from __future__ import annotations

from ..config import dtype_from_str
from ..models import get_adapter
from ..runtime.cache import (build_condition, build_prompt_embeds, build_weight_cache,
                             dir_size, embed_cache_path)
from ..paths import cache_root


def add_parser(sub, name: str = "cache") -> None:
    p = sub.add_parser(name, help="构建离线缓存（权重 / 文本条件）")
    p.add_argument("what", choices=["all", "weights", "embeds", "cond"], nargs="?", default="all",
                   help="all | weights | embeds | cond（cond = 单条 prompt/参考图条件，推理时不需要 TE）")
    p.add_argument("--model", default="z-image-turbo")
    p.add_argument("--src", default=None)
    p.add_argument("--dtype", default="bfloat16")
    p.add_argument("--force", action="store_true")
    p.add_argument("--prompt", default="portrait", help="cond：提示词（支持内置别名）")
    p.add_argument("--image", default=None, help="cond：参考图路径（RGBA/RGB 都收，内部转 RGBA）")
    p.add_argument("--size", type=int, default=None, help="cond：目标分辨率（默认用适配器默认值）")


def run(args) -> int:
    adapter = get_adapter(args.model)
    dtype = dtype_from_str(args.dtype)
    if args.what == "cond":
        from PIL import Image

        from ..prompts import resolve as resolve_prompt

        image = None
        if args.image:
            image = Image.open(args.image).convert("RGBA")
            print(f"参考图：{args.image} {image.size} (RGBA)", flush=True)
        path = build_condition(adapter, prompt=resolve_prompt(args.prompt), image=image,
                               size=args.size, weights_dir=args.src, dtype=dtype,
                               force=args.force)
        print(f"条件文件：{path}\n用法：volta-t2iopt infer --model {adapter.name} "
              f"--cond {path}", flush=True)
        return 0
    if args.what in ("all", "weights"):
        if adapter.cache_spec is None:
            print(f"{adapter.name} 不需要权重缓存（原生精度即可）")
        else:
            dst = build_weight_cache(adapter, src=args.src, force=args.force, dtype=dtype)
            print(f"权重缓存：{dst} ({dir_size(dst):.1f} GiB)")
    if args.what in ("all", "embeds"):
        path = build_prompt_embeds(adapter, dtype=dtype, force=args.force)
        print(f"条件缓存：{path} ({path.stat().st_size / 2**20:.1f} MiB)")
    print(f"cache_root = {cache_root()}")
    return 0
