"""`volta-t2iopt serve`：启动面向 Volta 优化的文生图 HTTP 推理服务。"""

from __future__ import annotations

import argparse
import signal

from ..engine import EngineConfig, VoltaT2IEngine
from ..serving import T2IServer


def add_parser(sub: argparse._SubParsersAction, name: str) -> argparse.ArgumentParser:
    p = sub.add_parser(name, help="启动 HTTP 文生图推理服务（兼容 OpenAI Images API）")
    p.add_argument("--config", default=None, help="引擎 TOML 配置文件（如 configs/engine_v100.toml）")
    p.add_argument("--host", default="0.0.0.0", help="监听地址（默认 0.0.0.0）")
    p.add_argument("--port", type=int, default=8000, help="监听端口（默认 8000）")
    p.add_argument("--model", default=None, help="模型名或本地权重目录（默认 z-image-turbo）")
    p.add_argument("--path", default=None, help="显式指定权重目录")
    p.add_argument("--preset", default=None, help="优化 preset（默认 auto）")
    p.add_argument("--device", default=None, help="设备（默认 cuda）")
    p.add_argument("--with-te", action="store_true", help="常驻加载 Text Encoder")
    p.add_argument("--te-quant", default=None, choices=["nf4"],
                   help="TE 量化档（Qwen-Image-2.1：nf4 把 17.5 GB 的 Qwen3-VL 压到 5.96 GiB，"
                        "可与 13.9 GiB 主干同驻 → 支持任意 prompt 在线编码）")
    p.add_argument("--offload-te", action="store_true",
                   help="Text Encoder 驻留 CPU，缓存未命中时按需换入 GPU（32GB V100 推荐）")
    p.add_argument("--vae-slicing", action="store_true", help="启用 VAE slicing")
    p.add_argument("--vae-tiling", action="store_true", help="启用 VAE tiling")
    p.add_argument("--warmup", action="store_true", help="启动服务前先做一次预热")
    p.add_argument("--max-queue", type=int, default=None, help="最大排队请求数（默认 32）")
    p.add_argument("--prompt-cache-size", type=int, default=None, help="内存 LRU Prompt 缓存条数（默认 128）")
    p.add_argument("--quiet", action="store_true", help="关闭 HTTP 请求访问日志")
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
    if args.te_quant:
        cfg.text_encoder_quant = args.te_quant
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
    if args.max_queue is not None:
        cfg.max_queue_size = args.max_queue
    if args.prompt_cache_size is not None:
        cfg.prompt_cache_size = args.prompt_cache_size
    return cfg


def run(args: argparse.Namespace) -> int:
    cfg = _build_engine_config(args)
    engine = VoltaT2IEngine(cfg)
    engine.load()
    server = T2IServer(engine, host=args.host, port=args.port, log_requests=not args.quiet)

    def _handle_sig(signum, frame):
        raise KeyboardInterrupt

    signal.signal(signal.SIGTERM, _handle_sig)
    print(f"\n[volta-t2iopt serve] Listening on http://{args.host}:{args.port}", flush=True)
    print("  GET  /v1/health             - 健康检查", flush=True)
    print("  GET  /v1/models             - 模型与预设列表", flush=True)
    print("  GET  /v1/hardware           - Volta 硬件探针与 Pass 状态", flush=True)
    print("  GET  /v1/metrics            - 延迟/吞吐/缓存/显存指标", flush=True)
    print("  GET  /v1/progress/<id>      - 请求实时进度（去噪步数/阶段/ETA）", flush=True)
    print("  POST /v1/generate           - 原生 T2I 生成（b64_json / png）", flush=True)
    print("  GET  /v1/result/<id>        - 异步任务结果（generate 传 async=true）", flush=True)
    print("  POST /v1/images/generations - OpenAI Images API 兼容端点", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\n[volta-t2iopt serve] Shutting down...", flush=True)
    finally:
        server.shutdown()
        engine.close()
    return 0
