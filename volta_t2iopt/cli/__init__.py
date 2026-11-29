"""命令行入口：`volta-t2iopt <subcommand>`。

设计原则：CLI 只做参数解析 + 打印，所有逻辑在库里。
这样同一件事既能 `from volta_t2iopt import generate` 编程调用，也能在 shell 里复现。
"""

from __future__ import annotations

import argparse

from . import bench, cache, infer, matrix, microbench, probe, profile, report, serve, validate

COMMANDS = {
    "infer": infer,
    "serve": serve,
    "probe": probe,
    "bench": bench,
    "validate": validate,
    "profile": profile,
    "matrix": matrix,
    "report": report,
    "cache": cache,
    "microbench": microbench,
}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        prog="volta-t2iopt",
        description="面向 Volta / pre-Ampere GPU 优化的文生图（T2I）推理引擎",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""示例：
  volta-t2iopt infer -p portrait --size 1024 --steps 9 -o out.png     # 单张推理
  volta-t2iopt serve --model z-image-turbo --preset auto --port 8000  # 启动 HTTP 推理服务
  volta-t2iopt probe --measure                                        # 探测 GPU 张量核能力
  volta-t2iopt bench --preset auto --size 1024                        # 预热 + 3 轮计时（中位数）
  volta-t2iopt bench --compare noop v100_sm70 --size 1024 --steps 9   # A/B（每档一个子进程）
  volta-t2iopt validate --preset v100_sm70 --baseline results/val_... # 质量门限验收
  volta-t2iopt profile --preset v100_sm70 --size 1024                 # Kernel 归因
""")
    sub = ap.add_subparsers(dest="cmd", required=True, metavar="command")
    for name, mod in COMMANDS.items():
        mod.add_parser(sub, name)
    args = ap.parse_args(argv)
    return int(COMMANDS[args.cmd].run(args) or 0)


__all__ = ["main", "COMMANDS"]
