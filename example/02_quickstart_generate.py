"""案例 02：一键加载优化并生成图像（端到端快速上手）。

演示内容：
1. 使用 `vt.load_optimized()` 一步完成：加载模型 → 探测硬件 → 应用优化 Pass。
2. 打印 `sess.summary()`，清楚看到每个 Pass 启用或跳过的原因。
3. 使用 `vt.generate()` 运行文生图推理（支持 warmup + 多轮计时 + 自动落盘）。
4. 调用 `sess.revert()` 一键将模型与全局 CUDA 状态回滚到未优化前的原始状态。

前置条件：
    - 可用 CUDA GPU 与本地模型权重（默认读取 $VOLTA_T2IOPT_CACHE 或 ~/models）
    - 如使用默认 `with_text_encoder=False`，建议先执行 `volta-t2iopt cache all` 构建离线条件缓存；
      若想直接输入任意新 prompt，请传 `--with-text-encoder`。

运行方式：
    python example/02_quickstart_generate.py
    python example/02_quickstart_generate.py --preset v100_sm70 --size 512 --steps 9
    python example/02_quickstart_generate.py --with-text-encoder --prompt "a cyberpunk cat in neon rain"
"""

from __future__ import annotations

import argparse
from pathlib import Path

import volta_t2iopt as vt


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="一键加载优化并生成图像")
    parser.add_argument("--model", default="z-image-turbo", help="模型名或本地权重目录")
    parser.add_argument("--path", default=None, help="显式指定权重路径（可选）")
    parser.add_argument("--preset", default="auto", help="预设名（auto/v100_sm70/s3/s2/noop）或 .toml 路径")
    parser.add_argument("--prompt", default="portrait", help="内置 prompt 键名（portrait/landscape/zh_scene/text_en/text_zh）或完整文本")
    parser.add_argument("--size", type=int, default=1024, help="生成图像分辨率（正方形边长）")
    parser.add_argument("--steps", type=int, default=9, help="扩散采样步数")
    parser.add_argument("--seed", type=int, default=0, help="随机种子")
    parser.add_argument("--warmup", type=int, default=0, help="预热轮数（不计入最终统计）")
    parser.add_argument("--runs", type=int, default=1, help="正式测量轮数")
    parser.add_argument("--with-text-encoder", action="store_true", help="加载完整 Text Encoder 以支持任意自定义 prompt")
    parser.add_argument("--out-dir", type=Path, default=Path("results/example_02"), help="输出目录")
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    # 1. 加载模型并应用优化
    pipe, sess = vt.load_optimized(
        args.model,
        preset=args.preset,
        path=args.path,
        with_text_encoder=args.with_text_encoder,
    )
    print("\n=== 优化会话摘要 ===")
    print(sess.summary())

    # 2. 运行生成与计时
    res = vt.generate(
        pipe,
        sess.adapter,
        prompt=args.prompt,
        size=args.size,
        steps=args.steps,
        seed=args.seed,
        warmup=args.warmup,
        runs=args.runs,
        use_cache=not args.with_text_encoder,
        out_dir=args.out_dir,
        tag=args.preset,
        save=True,
    )

    print("\n=== 推理耗时与产物 ===")
    print("单轮明细 :", res.timing.summary_line())
    print("落盘文件 :", res.files)

    # 3. 演示一键回滚（恢复原始 nn.Linear / Attention / VAE / CUDA 全局标志）
    sess.revert()
    print(f"\n已回滚优化会话：sess.applied = {sess.applied}")


if __name__ == "__main__":
    main()
