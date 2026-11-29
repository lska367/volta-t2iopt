"""report：把落盘的 JSON 汇总成表（终端或 markdown）。

过滤口径：只有 `kind in {bench, validate}` 的结果进端到端表；`profile` / 微基准 / 老脚本产物
各归各表。老产物没有 `kind` 字段时按"有 total_ms 且没有 fwd_clean_ms"兜底识别（legacy）。
"""

from __future__ import annotations

from pathlib import Path

from ..analysis.report import (bench_table, compare_markdown_table, compare_table,
                               filter_kind, latency_value, load_jsons, measurement_count,
                               render_markdown_table, steps_compare_markdown_table,
                               steps_compare_table, suite_table)
from ..analysis.trace import analyze_trace, format_kernel_stats
from ..paths import results_root


def add_parser(sub, name: str = "report") -> None:
    p = sub.add_parser(name, help="汇总已落盘的结果")
    p.add_argument("--dir", default=None, help="结果目录（默认 results/）")
    p.add_argument("--what", choices=["auto", "bench", "profile", "trace"], default="auto")
    p.add_argument("--compare", action="store_true",
                   help="按 (分辨率, 步数) 分组打印 A/B 加速表")
    p.add_argument("--by-steps", action="store_true",
                   help="按 (model, size) 分组，输出多步数对比表（如 9/36/72/144/200 step）")
    p.add_argument("--baseline-preset", default=None, help="--compare 的基准档（默认该组第一行）")
    p.add_argument("--markdown", action="store_true")
    p.add_argument("--limit", type=int, default=20)


def collect_bench_rows(directory: Path | str) -> list[dict]:
    """端到端结果（新产物按 kind；老产物按字段形状兜底识别）。"""
    rows = load_jsons(directory, "*.json")
    out = filter_kind(rows, {"bench", "validate"}, legacy=True)
    return [r for r in out
            if "size" in r and ("total_ms" in r or "latency" in r)
            and "fwd_clean_ms" not in r]


def run(args) -> int:
    d = args.dir or str(results_root())
    if args.what in ("auto", "bench"):
        rows = collect_bench_rows(d)
        print("== 端到端 ==")
        print(bench_table(rows))
        if args.compare:
            groups: dict[tuple, list[dict]] = {}
            for r in rows:
                groups.setdefault((int(r.get("size") or 0), int(r.get("steps") or 0)),
                                  []).append(r)
            for (size, steps), group in sorted(groups.items()):
                if len(group) < 2:
                    continue
                print(f"\n== A/B  {size}px / {steps} step ==")
                print(compare_table(group, baseline=args.baseline_preset))
                if args.markdown:
                    print("\n" + compare_markdown_table(group, baseline=args.baseline_preset))
        if getattr(args, "by_steps", False):
            step_groups: dict[tuple[str, int], list[dict]] = {}
            for r in rows:
                step_groups.setdefault((str(r.get("model") or "?"), int(r.get("size") or 0)),
                                       []).append(r)
            for (model_name, size), group in sorted(step_groups.items()):
                print(f"\n== 多步数汇总  {model_name} | {size}px ==")
                print(steps_compare_table(group, baseline=args.baseline_preset))
                if args.markdown:
                    print("\n" + steps_compare_markdown_table(group, baseline=args.baseline_preset))
        if args.markdown:
            md = [dict(preset=r.get("preset") or r.get("mode") or "?",
                       size=r.get("size"), n=measurement_count(r),
                       ms_per_fwd=latency_value(r, "ms_per_fwd"),
                       peak_gib=latency_value(r, "peak_gib", "max") or latency_value(r, "peak_gib"))
                  for r in rows]
            print("\n" + render_markdown_table(md, ["preset", "size", "n", "ms_per_fwd",
                                                     "peak_gib"]))
    if args.what in ("auto", "profile"):
        rows = filter_kind(load_jsons(d, "*.json"), {"profile"}, legacy=True)
        rows = [r for r in rows if "fwd_clean_ms" in r or "fwd_profiled_ms" in r]
        print("\n== profile 矩阵 ==")
        print(suite_table(rows))
        if args.markdown:
            print("\n" + render_markdown_table(rows, ["preset", "size", "fwd_profiled_ms",
                                                       "fwd_clean_ms", "vae_ms", "peak_gib"]))
    if args.what == "trace":
        traces = sorted(Path(d).glob("trace_*.json*"))[: args.limit]
        for t in traces:
            print(f"\n== {t.name} ==")
            print(format_kernel_stats(analyze_trace(t)))
    return 0
