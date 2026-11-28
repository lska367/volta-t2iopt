"""bench：加载 → 预热 → 多次计时 → 出图 → 落盘（端到端）。

一次 bench 至少要知道四件事，否则数字不可复现：

1. **预热了几轮、测量了几轮**（`--warmup` / `--repeats`）：单次测量不是结果；
2. **每轮的分布**（中位数 / min–max / 离散度）：离散度大说明环境在动，结论不成立；
3. **跑的时候 GPU 什么状态**（SM 时钟 / 功耗 / 温度 / 降频位）：V100 空载 135 MHz、满载 1380 MHz；
4. **加载与条件准备花了多少**：它们不进 `ms/fwd`，但进用户真实等待时间。

`--compare` 让多档 A/B 各自在**子进程**里跑：显存/allocator 状态会互相污染，
同进程连跑会让后一档莫名变慢（`matrix` 也是同样的原因拆子进程）。
"""

from __future__ import annotations

import json
import subprocess
import sys
import time
from pathlib import Path

from ..analysis.report import compare_markdown_table, compare_table, latency_value
from ..config import preset_label
from ..models import get_adapter
from ..paths import results_root
from ..runtime.env import clock_line, clock_warnings, env_snapshot, gpu_snapshot
from ..runtime.generate import generate
from ..runtime.loader import load_optimized
from ._common import add_model_args


def add_parser(sub, name: str = "bench") -> None:
    p = sub.add_parser(name, help="端到端：加载 + 预热 + 多次计时（中位数）")
    add_model_args(p)
    p.add_argument("--warmup", type=int, default=1, help="预热轮数，不计入统计（默认 1）")
    p.add_argument("--repeats", type=int, default=3, help="测量轮数（默认 3；n<3 只能算冒烟）")
    p.add_argument("--runs", type=int, default=None,
                   help="兼容旧参数：等价于 --repeats（--warmup 仍按默认值）")
    p.add_argument("--compare", nargs="+", default=None, metavar="PRESET",
                   help="多档 A/B：每档一个子进程（显存状态互不污染），默认第一档为基准")
    p.add_argument("--sizes", type=int, nargs="+", default=None,
                   help="配合 --compare：一次跑多个分辨率（如 --sizes 512 768 1024）")
    p.add_argument("--baseline", default=None, help="--compare 的基准档（默认第一个）")
    p.add_argument("--assert-max-ms-per-fwd", type=float, default=None,
                   help="每 forward 中位数上限；超出返回非 0（CI 回归门限）")
    p.add_argument("--assert-min-speedup", type=float, default=None,
                   help="配合 --compare：基准/候选 的每 forward 加速下限")
    p.add_argument("--latents", action="store_true", help="抓最后一步 latent（用于对拍）")
    p.add_argument("--no-save", action="store_true")
    p.add_argument("--markdown", action="store_true", help="配合 --compare 输出 Markdown 对比表")
    p.add_argument("--json", action="store_true", help="只打印机器可读的 JSON")
    p.add_argument("--gpu-samples", type=int, default=0,
                   help="每轮后采样 GPU 状态（默认只在测量轮首尾各采一次）")


def _stem(model: str, preset: str, size: int, steps: int, tag: str) -> str:
    return f"bench_{model}_{preset_label(preset)}_{size}_{steps}step{('_' + tag) if tag else ''}"


def quality_checks(payload: dict) -> list[dict]:
    """出图本身的硬门限：快但图是 nan 的结果不能算 PASS。"""
    if payload.get("img_nan"):
        return [dict(name="image_finite", value="nan", threshold="无 nan", ok=False)]
    return []


def _run_single(args) -> int:
    warmup = max(int(args.warmup), 0)
    repeats = max(int(args.runs if args.runs is not None else args.repeats), 1)

    t_load = time.perf_counter()
    pipe, sess = load_optimized(args.model, preset=args.preset, path=args.path,
                                measure=args.measure, verbose=not args.quiet)
    load_s = time.perf_counter() - t_load
    if not args.quiet:
        print(sess.summary())

    size = args.size or sess.adapter.default_size
    steps = args.steps or sess.adapter.default_steps
    stem = _stem(sess.adapter.name, args.preset, size, steps, args.tag)

    gpu_before = gpu_snapshot()
    samples: list[dict] = []

    def on_run(run_i: int, timing, is_warmup: bool) -> None:
        if is_warmup:
            return
        # 在"刚跑完、还没开始下一轮"的时刻采样，不在计时窗口内
        measured = run_i - warmup
        if measured in (0, repeats - 1) or (args.gpu_samples > 0 and measured % args.gpu_samples == 0):
            samples.append(gpu_snapshot())

    meta = dict(kind="bench", preset=args.preset, device=sess.capability.device_name,
                sm=sess.capability.sm, passes=[r.line() for r in sess.reports],
                config=sess.config.to_dict(),
                load_s=round(load_s, 1), warmup=warmup, repeats=repeats,
                env=env_snapshot(), gpu_before=gpu_before)
    res = generate(pipe, sess.adapter, prompt=args.prompt, size=size, steps=steps,
                   seed=args.seed, runs=repeats, warmup=warmup,
                   capture_latents=args.latents, out_dir=args.out, stem=stem,
                   save=not args.no_save, verbose=not args.quiet, extra_meta=meta,
                   on_run=on_run)

    gpu_after = samples[-1] if samples else gpu_snapshot()
    gpu_during = samples[0] if samples else {}
    checks: list[dict] = []
    lat = res.stats.get("ms_per_fwd") or {}
    if args.assert_max_ms_per_fwd is not None and lat:
        checks.append(dict(name="ms_per_fwd", value=lat["median"],
                           threshold=f"<= {args.assert_max_ms_per_fwd:g}",
                           ok=lat["median"] <= args.assert_max_ms_per_fwd))
    checks.extend(quality_checks(res.to_dict()))

    payload = res.to_dict()
    payload.update(gpu_during=gpu_during, gpu_after=gpu_after, gpu_samples=samples,
                   assertions=checks)
    if res.files.get("json"):
        Path(res.files["json"]).write_text(json.dumps(payload, indent=2, ensure_ascii=False))

    if args.json:
        print(json.dumps(payload, ensure_ascii=False, indent=2))
    elif not args.quiet:
        print("\n" + "\n".join(bench_lines(payload, warmup=warmup, repeats=repeats,
                                          load_s=load_s)))
        if checks:
            print("\nGATE " + ("PASS" if all(c["ok"] for c in checks) else "FAIL") + "  " +
                  " ".join(f"{c['name']}={'ok' if c['ok'] else 'FAIL'}" for c in checks))
    return 0 if all(c["ok"] for c in checks) else 1


def bench_lines(payload: dict, *, warmup: int, repeats: int, load_s: float) -> list[str]:
    """把一次 bench 的结果渲染成人看的几行（数据全部来自落盘的 payload）。"""

    def med(key, which="median"):
        return latency_value(payload, key, which)

    lat = (payload.get("latency") or {}).get("ms_per_fwd") or {}
    lines = [
        "== bench ==",
        f"{payload.get('model')} | preset {payload.get('preset')} | "
        f"{payload.get('size')}px / {payload.get('steps')} step | "
        f"warmup {warmup} + repeats {repeats}",
        f"加载 {load_s:6.1f} s | 条件准备 {(payload.get('te_ms') or 0) / 1000:5.2f} s",
        clock_line(payload.get("gpu_before") or {}, "加载后"),
    ]
    during = payload.get("gpu_during") or {}
    if during.get("available"):
        lines.append(clock_line(during, "测量后"))
    env = payload.get("env") or {}
    if env.get("torch"):
        bits = [f"torch {env.get('torch')}", f"cuda {env.get('cuda') or '?'}",
                f"cudnn {env.get('cudnn') or '?'}"]
        if env.get("git"):
            bits.append(f"git {env['git']}")
        lines.append("软件栈：" + " | ".join(bits))
    lines.append(
        f"端到端 {(med('end_to_end_ms') or 0) / 1000:6.2f} s（中位，n={lat.get('n', 1)}）| "
        f"每 forward {med('ms_per_fwd') or 0:6.0f} ms | "
        f"VAE {(med('vae_ms') or 0) / 1000:5.2f} s | "
        f"峰值 {(med('peak_gib', 'max') or med('peak_gib') or 0):5.2f} GiB "
        f"(保留 {(med('peak_reserved_gib', 'max') or 0):5.2f})")
    if lat:
        lines.append(
            f"离散度 ±{lat.get('rsd_pct', 0):4.2f}%  "
            f"(min {lat.get('min', 0):.0f} / max {lat.get('max', 0):.0f} ms；"
            f"各轮 {payload.get('latency', {}).get('per_run_ms_per_fwd', [])})")
        steps = payload.get("latency", {}).get("step_ms") or {}
        first = payload.get("latency", {}).get("first_step_ms") or {}
        if steps:
            lines.append(f"每步中位 {steps.get('median', 0):.0f} ms | 首步 {first.get('median', 0):.0f} ms "
                         f"| 墙钟 {(med('wall_ms') or 0) / 1000:.2f} s")
    # 结论可信度自检：只对“真的会让数字不可信”的信号报警
    warn = []
    if lat and float(lat.get("rsd_pct") or 0) > 2.0:
        warn.append(f"离散度 {lat['rsd_pct']:.1f}% > 2%，环境在动")
    if lat and int(lat.get("n") or 0) < 3:
        warn.append("n < 3，只能当冒烟测试（结论行要求 n ≥ 3）")
    warn.extend(clock_warnings(payload.get("gpu_samples") or [during],
                              (lat or {}).get("rsd_pct")))
    lines.extend(f"⚠️ {w}" for w in warn)
    return lines


def _run_compare_one_size(args, *, adapter, size: int, steps: int, warmup: int,
                          repeats: int, out: str) -> tuple[int, list[dict], list[dict]]:
    rows: list[dict] = []
    child_rc = 0
    for preset in args.compare:
        jf = Path(out) / (_stem(adapter.name, preset, size, steps, args.tag) + ".json")
        prev_mtime = jf.stat().st_mtime_ns if jf.exists() else None
        cmd = [sys.executable, "-m", "volta_t2iopt.cli", "bench",
               "--model", str(args.model), "--preset", preset,
               "--size", str(size), "--steps", str(steps), "--seed", str(args.seed),
               "--prompt", args.prompt, "--warmup", str(warmup), "--repeats", str(repeats),
               "--out", out, "--quiet"]
        if args.path:
            cmd += ["--path", str(args.path)]
        if args.tag:
            cmd += ["--tag", args.tag]
        if args.latents:
            cmd.append("--latents")
        if args.measure:
            cmd.append("--measure")
        if args.gpu_samples > 0:
            cmd += ["--gpu-samples", str(args.gpu_samples)]
        print("+ " + " ".join(cmd), flush=True)
        rc = subprocess.run(cmd, check=False).returncode
        if rc != 0:
            child_rc = max(child_rc, rc)
            print(f"[warn] preset {preset} 退出码 {rc}（质量/断言不通过）；仍尝试汇总已落盘结果")
        if not jf.exists() or (prev_mtime is not None and rc != 0 and jf.stat().st_mtime_ns == prev_mtime):
            print(f"[error] 缺少本轮产出的 {jf}，无法汇总")
            return 2, rows, []
        rows.append(json.loads(jf.read_text()))

    print(f"\n== {adapter.name} | {size}px / {steps} step ==")
    print(compare_table(rows, baseline=args.baseline))
    if args.markdown:
        print("\n" + compare_markdown_table(rows, baseline=args.baseline))

    checks: list[dict] = []
    base = next((r for r in rows if str(r.get("preset")) == args.baseline), rows[0]) \
        if args.baseline else rows[0]
    base_ms = latency_value(base, "ms_per_fwd") or 0.0
    if args.assert_min_speedup is not None and base_ms:
        for r in rows:
            if r is base:
                continue
            ms = latency_value(r, "ms_per_fwd") or 0.0
            if not ms:
                continue
            gain = base_ms / ms
            checks.append(dict(name=f"speedup[{r.get('preset')}]", value=round(gain, 2),
                               threshold=f">= {args.assert_min_speedup:g}",
                               ok=gain >= args.assert_min_speedup))
    if args.assert_max_ms_per_fwd is not None:
        for r in rows:
            if r is base and len(rows) > 1:
                continue
            ms = latency_value(r, "ms_per_fwd") or 0.0
            checks.append(dict(name=f"ms_per_fwd[{r.get('preset')}]", value=ms,
                               threshold=f"<= {args.assert_max_ms_per_fwd:g}",
                               ok=bool(ms > 0 and ms <= args.assert_max_ms_per_fwd)))
    if child_rc:
        checks.append(dict(name="subprocess", value=str(child_rc), threshold="0", ok=False))
    ok = all(c["ok"] for c in checks)
    if checks:
        print("\nGATE " + ("PASS" if ok else "FAIL") + "  " +
              " ".join(f"{c['name']}={'ok' if c['ok'] else 'FAIL'}" for c in checks))

    # 落盘本次 A/B 汇总摘要（kind="compare"，不混入 bench 逐行表）
    summary_path = Path(out) / (
        f"compare_{adapter.name}_{size}_{steps}step{('_' + args.tag) if args.tag else ''}.json"
    )
    summary_payload = dict(kind="compare", model=adapter.name, size=size, steps=steps,
                           baseline=base.get("preset"), presets=list(args.compare),
                           warmup=warmup, repeats=repeats, rows=rows, checks=checks,
                           markdown=compare_markdown_table(rows, baseline=args.baseline))
    summary_path.write_text(json.dumps(summary_payload, indent=2, ensure_ascii=False))
    return (0 if ok else 1), rows, checks


def _run_compare(args) -> int:
    if args.no_save:
        print("--compare 需要落盘（去掉 --no-save）")
        return 2
    out = args.out or str(results_root())
    adapter = get_adapter(args.model)
    sizes = list(args.sizes) if args.sizes else [int(args.size or adapter.default_size)]
    steps = int(args.steps or adapter.default_steps)
    warmup = max(int(args.warmup), 0)
    repeats = max(int(args.runs if args.runs is not None else args.repeats), 1)

    all_rows: list[dict] = []
    all_checks: list[dict] = []
    overall_rc = 0
    for size in sizes:
        rc, rows, checks = _run_compare_one_size(
            args, adapter=adapter, size=size, steps=steps, warmup=warmup,
            repeats=repeats, out=out)
        overall_rc = max(overall_rc, rc)
        all_rows.extend(rows)
        all_checks.extend(checks)
    if args.json:
        print(json.dumps(dict(rows=all_rows, checks=all_checks), ensure_ascii=False, indent=2))
    return overall_rc


def run(args) -> int:
    if args.compare:
        return _run_compare(args)
    return _run_single(args)
