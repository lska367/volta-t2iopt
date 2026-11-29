"""`volta-t2iopt infer`：使用 VoltaT2IEngine 执行单张/批量文生图推理。"""

from __future__ import annotations

import argparse
from pathlib import Path

from ..engine import EngineConfig, GenerationRequest, VoltaT2IEngine


def add_parser(sub: argparse._SubParsersAction, name: str) -> argparse.ArgumentParser:
    p = sub.add_parser(name, help="使用 VoltaT2IEngine 执行单张/批量文生图推理")
    p.add_argument("--config", default=None, help="引擎 TOML 配置文件（如 configs/engine_v100.toml）")
    p.add_argument("--model", default=None, help="模型名或本地权重目录（默认 z-image-turbo）")
    p.add_argument("--path", default=None, help="显式指定权重目录")
    p.add_argument("--preset", default=None, help="优化 preset（auto / v100_sm70 / s3 / s2 / noop / .toml）")
    p.add_argument("--device", default=None, help="设备（默认 cuda）")
    p.add_argument("--prompt", "-p", action="append", required=True,
                   help="提示词（可重复传入多次以批量生成，也支持内置别名 portrait/street/still）")
    p.add_argument("--negative-prompt", default=None, help="负向提示词")
    p.add_argument("--size", type=int, default=None, help="正方形分辨率（同时设置宽和高）")
    p.add_argument("--width", type=int, default=None, help="输出宽度（8 的倍数）")
    p.add_argument("--height", type=int, default=None, help="输出高度（8 的倍数）")
    p.add_argument("--steps", type=int, default=None, help="去噪步数")
    p.add_argument("--guidance", type=float, default=None, help="CFG guidance scale")
    p.add_argument("--seed", type=int, default=0, help="随机种子（批量时依次递增）")
    p.add_argument("--num-images", type=int, default=1, help="每条 prompt 生成张数")
    p.add_argument("--output", "-o", default="results/infer",
                   help="输出文件路径（单张）或目录（默认 results/infer）")
    p.add_argument("--with-te", action="store_true", help="常驻加载 Text Encoder（支持任意 prompt）")
    p.add_argument("--offload-te", action="store_true",
                   help="按需将 Text Encoder 从 CPU 换入 GPU 编码（32GB V100 推荐）")
    p.add_argument("--vae-slicing", action="store_true", help="启用 VAE slicing 降低峰值显存")
    p.add_argument("--vae-tiling", action="store_true", help="启用 VAE tiling 降低高分辨率显存")
    p.add_argument("--warmup", action="store_true", help="加载后先跑 1 步预热")
    return p


def _build_engine_config(args: argparse.Namespace) -> EngineConfig:
    cfg = EngineConfig.from_toml(args.config) if args.config else EngineConfig()
    if args.model is not None:
        cfg.model = args.model
    if args.path is not None:
        cfg.path = args.path
    if args.preset is not None:
        cfg.preset = args.preset
    if args.device is not None:
        cfg.device = args.device
    if args.with_te:
        cfg.with_text_encoder = True
    if args.offload_te:
        cfg.offload_text_encoder = True
    if args.vae_slicing:
        cfg.enable_vae_slicing = True
    if args.vae_tiling:
        cfg.enable_vae_tiling = True
    if args.warmup:
        cfg.warmup_on_load = True
    return cfg


def run(args: argparse.Namespace) -> int:
    cfg = _build_engine_config(args)
    width = args.width or args.size
    height = args.height or args.size
    out_path = Path(args.output)

    with VoltaT2IEngine(cfg) as engine:
        for i, prompt in enumerate(args.prompt):
            req = GenerationRequest(
                prompt=prompt,
                negative_prompt=args.negative_prompt,
                width=width,
                height=height,
                steps=args.steps,
                guidance_scale=args.guidance,
                seed=args.seed + i,
                num_images=args.num_images,
                output_type="pil",
            )
            resp = engine.generate(req)
            target = out_path if len(args.prompt) == 1 else out_path
            saved = resp.save(target)
            print(
                f"[{resp.model} {resp.width}x{resp.height}/{resp.steps}step seed={resp.seed}] "
                f"{resp.timing.summary_line()} | cache_hit={resp.cache_hit}",
                flush=True,
            )
            for p in saved:
                print(f"-> {p}", flush=True)
    return 0
