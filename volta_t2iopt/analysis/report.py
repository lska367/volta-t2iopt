"""把落盘的 JSON 汇总成表（终端 / markdown 两种）。

两条口径（都是被错误报表教出来的）：

1. **别把不同 kind 的结果混进同一张表**。`results/` 里同时躺着 profile、bench、validate、
   微基准的产物；早期报表把 `val_*.json` 既按模式匹配又按 `*.json` 再加载一遍，
   同一行会打印两遍（已修）。现在靠 `kind` 字段过滤，缺 `kind` 的老产物按"legacy"标出。
2. **延迟取中位数，并展示离散度**。单次测量的数字不能直接进结论；`latency` 段
   （见 `runtime/timing.summarize_runs`）才带 n / min / max / rsd。
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Iterable


def render_markdown_table(rows: list[dict], columns: list[str]) -> str:
    if not rows:
        return "(空)"
    head = "| " + " | ".join(columns) + " |"
    sep = "|" + "|".join("---" for _ in columns) + "|"
    body = ["| " + " | ".join(str(r.get(c, "")) for c in columns) + " |" for r in rows]
    return "\n".join([head, sep, *body])


def load_jsons(directory: Path | str, pattern: str = "*.json") -> list[dict]:
    """读目录下的 JSON；同一个文件只出现一次（按 `file` 去重）。"""
    rows: list[dict] = []
    seen: set[str] = set()
    for f in sorted(Path(directory).glob(pattern)):
        if f.name in seen:
            continue
        seen.add(f.name)
        try:
            blob = json.loads(f.read_text())
        except (json.JSONDecodeError, UnicodeDecodeError):
            continue
        if isinstance(blob, dict):
            blob.setdefault("file", f.name)
            rows.append(blob)
    return rows


def filter_kind(rows: Iterable[dict], kinds: Iterable[str] | None = None,
                *, legacy: bool = False) -> list[dict]:
    """按 `kind` 过滤；`legacy=True` 时把没有 `kind` 字段的老产物一起放进来。"""
    want = set(kinds) if kinds else None
    out = []
    for r in rows:
        k = r.get("kind")
        if k is None:
            if legacy:
                out.append(r)
            continue
        if want is None or k in want:
            out.append(r)
    return out


# --- 延迟字段的统一读取 ---
def latency_value(row: dict, key: str = "ms_per_fwd", which: str = "median") -> float | None:
    """优先读 `latency.<key>.<which>`（多次测量），退回旧的扁平字段（单次测量）。"""
    lat = row.get("latency")
    if isinstance(lat, dict):
        cell = lat.get(key)
        if isinstance(cell, dict) and cell.get(which) is not None:
            return float(cell[which])
    val = row.get(key)
    if isinstance(val, (int, float)):
        return float(val)
    return None


def measurement_count(row: dict) -> int:
    lat = row.get("latency")
    if isinstance(lat, dict) and lat.get("n"):
        return int(lat["n"])
    return 1


def _spread(row: dict) -> tuple[float | None, float | None, float | None]:
    lat = (row.get("latency") or {}).get("ms_per_fwd") or {}
    if not isinstance(lat, dict) or not lat:
        return None, None, None
    return lat.get("rsd_pct"), lat.get("min"), lat.get("max")


def _clock(row: dict) -> tuple[float | None, float | None, str]:
    """时钟 / 满频百分比 / 降频位（原始事实，不在报表层解释）。"""
    snap = (row.get("gpu_during") or row.get("gpu_after") or row.get("gpu_before") or {})
    if not isinstance(snap, dict) or not snap.get("available"):
        return None, None, "-"
    thr = snap.get("throttled") or []
    return (snap.get("sm_clock_mhz"), snap.get("clock_pct"),
            "-" if not thr else "+".join(_THR_SHORT.get(x, x) for x in thr))


_THR_SHORT = {"hw_slowdown": "hwslow", "hw_power_brake": "pwrbrk", "sw_power_cap": "swcap",
              "sw_thermal": "swtherm", "hw_thermal": "hwtherm", "app_clocks": "appclk",
              "gpu_idle": "idle", "sync_boost": "sync", "display_clock": "disp"}


def bench_row_kind(row: dict) -> str:
    return str(row.get("kind") or ("legacy" if "mode" in row else "?"))


def bench_table(rows: list[dict]) -> str:
    """端到端结果对照：preset × 分辨率 × 延迟（中位数 ± 离散度）× 质量指标。"""
    rows = [r for r in rows if ("total_ms" in r or "latency" in r) and "size" in r]
    if not rows:
        return "没有可汇总的端到端结果"
    rows.sort(key=lambda r: (-int(r.get("size") or 0), -int(r.get("steps") or 0),
                             latency_value(r, "ms_per_fwd") or 1e18,
                             str(r.get("preset") or "")))
    head = (f"{'preset':11s} {'model':14s} {'px':>5s} {'step':>4s} {'n':>2s} "
            f"{'总 s':>7s} {'ms/fwd':>7s} {'±%':>5s} {'min–max':>13s} "
            f"{'VAE s':>6s} {'峰值GiB':>7s} {'SM MHz':>7s} {'满频%':>5s} {'thr位':>15s} {'src':>7s}")
    lines = [head]
    for r in rows:
        med = latency_value(r, "ms_per_fwd")
        total = latency_value(r, "end_to_end_ms") or latency_value(r, "total_ms")
        vae = latency_value(r, "vae_ms")
        peak = latency_value(r, "peak_gib", "max") or latency_value(r, "peak_gib")
        rsd, lo, hi = _spread(r)
        clock, pct, thr = _clock(r)
        lines.append(
            f"{str(r.get('preset') or r.get('mode') or '?'):11s} "
            f"{str(r.get('model', '?')):14s} {int(r.get('size') or 0):5d} "
            f"{int(r.get('steps') or 0):4d} {measurement_count(r):2d} "
            f"{(total or 0) / 1000:7.2f} {(med or 0):7.0f} "
            f"{('-' if rsd is None else f'{rsd:5.1f}')} "
            f"{('-' if lo is None else f'{lo:.0f}–{hi:.0f}'):>13s} "
            f"{(vae or 0) / 1000:6.2f} {(peak or 0):7.2f} "
            f"{('' if clock is None else f'{clock:7.0f}')} "
            f"{('' if pct is None else f'{pct:5.0f}')} {thr:>15s} {bench_row_kind(r):>7s}")
    if any(measurement_count(r) < 3 for r in rows):
        lines.append("注：n < 3 的行没有统计意义，只能当冒烟测试；结论行要求 n ≥ 3。")
    return "\n".join(lines)


def _pick_by_preset(rows: list[dict]) -> list[dict]:
    """同一档有多条记录时只保留测量次数最多的那条，保持出现顺序。"""
    picked: dict[str, dict] = {}
    for r in rows:
        key = str(r.get("preset") or r.get("mode") or "?")
        if key not in picked or measurement_count(r) > measurement_count(picked[key]):
            picked[key] = r
    return list(picked.values())


def _pick_baseline(rows: list[dict], baseline: str | None = None) -> dict:
    if baseline:
        found = next((r for r in rows if str(r.get("preset") or r.get("mode")) == baseline), None)
        if found is not None:
            return found
    return rows[0]


def compare_table(rows: list[dict], baseline: str | None = None) -> str:
    """A/B 对照：以 baseline（默认第一行）为 1.00×，比较每 forward 与端到端。"""
    rows = [r for r in rows if latency_value(r, "ms_per_fwd") is not None]
    if not rows:
        return "没有可对比的 bench 结果"
    rows = _pick_by_preset(rows)
    base = _pick_baseline(rows, baseline)
    base_ms = latency_value(base, "ms_per_fwd") or 1.0
    base_total = latency_value(base, "end_to_end_ms") or latency_value(base, "total_ms") or 1.0

    head = (f"{'preset':12s} {'ms/fwd':>7s} {'±%':>5s} {'加速':>7s} "
            f"{'端到端 s':>8s} {'加载 s':>6s} {'VAE s':>6s} {'峰值GiB':>7s} {'SM MHz':>7s} {'满频%':>5s} "
            f"{'thr位':>15s} {'n':>2s}")
    lines = [head]
    for r in rows:
        med = latency_value(r, "ms_per_fwd") or 0.0
        total = latency_value(r, "end_to_end_ms") or latency_value(r, "total_ms") or 0.0
        rsd, _lo, _hi = _spread(r)
        clock, pct, thr = _clock(r)
        mark = " ←基准" if r is base else ""
        speedup = f"{base_ms / med:6.2f}×" if med > 0 else "    n/a"
        lines.append(
            f"{str(r.get('preset', '?')):12s} {med:7.0f} "
            f"{('-' if rsd is None else f'{rsd:5.1f}')} "
            f"{speedup} {total / 1000:8.2f} "
            f"{float(r.get('load_s') or 0):6.1f} "
            f"{(latency_value(r, 'vae_ms') or 0) / 1000:6.2f} "
            f"{(latency_value(r, 'peak_gib', 'max') or 0):7.2f} "
            f"{('' if clock is None else f'{clock:7.0f}')} "
            f"{('' if pct is None else f'{pct:5.0f}')} {thr:>15s} {measurement_count(r):2d}"
            f"{mark}")
    lines.append(f"基准：{base.get('preset')}（{base_ms:.0f} ms/fwd，"
                 f"端到端 {base_total / 1000:.2f} s）；加速按每 forward 中位数算。")
    return "\n".join(lines)


def compare_markdown_table(rows: list[dict], baseline: str | None = None) -> str:
    """将 A/B 对比结果渲染为可直接贴进 README 的 Markdown 表格。"""
    rows = [r for r in rows if latency_value(r, "ms_per_fwd") is not None]
    if not rows:
        return "(空)"
    rows = _pick_by_preset(rows)
    base = _pick_baseline(rows, baseline)
    base_ms = latency_value(base, "ms_per_fwd") or 0.0
    base_total = latency_value(base, "end_to_end_ms") or latency_value(base, "total_ms") or 0.0

    md_rows: list[dict] = []
    for r in rows:
        med = latency_value(r, "ms_per_fwd") or 0.0
        total = latency_value(r, "end_to_end_ms") or latency_value(r, "total_ms") or 0.0
        vae = latency_value(r, "vae_ms") or 0.0
        alloc = latency_value(r, "peak_gib", "max") or latency_value(r, "peak_gib") or 0.0
        resv = latency_value(r, "peak_reserved_gib", "max") or latency_value(r, "peak_reserved_gib") or 0.0
        rsd, _lo, _hi = _spread(r)
        clock, pct, _thr = _clock(r)
        preset = str(r.get("preset") or r.get("mode") or "?")
        if r is base:
            preset = f"`{preset}` (baseline)"
        else:
            preset = f"`{preset}`"
        fwd_gain = f"{base_ms / med:.2f}×" if (base_ms > 0 and med > 0) else "n/a"
        e2e_gain = f"{base_total / total:.2f}×" if (base_total > 0 and total > 0) else "n/a"
        vram = f"{alloc:.2f} / {resv:.2f}" if resv > 0 else f"{alloc:.2f}"
        clk = f"{clock:.0f} MHz ({pct:.0f}%)" if (clock is not None and pct is not None) else "-"
        md_rows.append({
            "Preset": preset,
            "端到端 (s)": f"{total / 1000:.2f}",
            "端到端加速": e2e_gain,
            "每 Forward (ms)": f"{med:.0f}",
            "Forward 加速": fwd_gain,
            "RSD": "-" if rsd is None else f"±{rsd:.2f}%",
            "VAE (s)": f"{vae / 1000:.2f}",
            "峰值显存 Alloc/Resv (GiB)": vram,
            "SM 时钟": clk,
            "n": str(measurement_count(r)),
        })
    cols = ["Preset", "端到端 (s)", "端到端加速", "每 Forward (ms)", "Forward 加速",
            "RSD", "VAE (s)", "峰值显存 Alloc/Resv (GiB)", "SM 时钟", "n"]
    return render_markdown_table(md_rows, cols)


def _group_by_steps(rows: list[dict]) -> list[tuple[int, list[dict]]]:
    groups: dict[int, list[dict]] = {}
    for r in rows:
        groups.setdefault(int(r.get("steps") or 0), []).append(r)
    return sorted(groups.items(), key=lambda kv: kv[0])


def _denoise_ms(row: dict, total_ms: float, vae_ms: float) -> float:
    val = latency_value(row, "denoise_ms")
    if val is not None:
        return val
    return max(total_ms - vae_ms, 0.0)


def steps_compare_table(rows: list[dict], baseline: str | None = None) -> str:
    """按采样步数升序汇总多步数 bench 结果，组内按 baseline 计算加速比。"""
    rows = [r for r in rows if latency_value(r, "ms_per_fwd") is not None]
    if not rows:
        return "没有可汇总的多步数 bench 结果"

    head = (f"{'step':>5s} {'preset':12s} {'ms/fwd':>7s} {'±%':>5s} {'fwd加速':>7s} "
            f"{'去噪 s':>8s} {'端到端 s':>8s} {'e2e加速':>7s} {'VAE s':>6s} "
            f"{'峰值GiB':>7s} {'SM MHz':>7s} {'满频%':>5s} {'n':>2s}")
    lines = [head]
    for step_cnt, group in _group_by_steps(rows):
        picked = _pick_by_preset(group)
        base = _pick_baseline(picked, baseline)
        base_ms = latency_value(base, "ms_per_fwd") or 0.0
        base_total = latency_value(base, "end_to_end_ms") or latency_value(base, "total_ms") or 0.0
        multi_preset = len(picked) > 1
        for r in picked:
            med = latency_value(r, "ms_per_fwd") or 0.0
            total = latency_value(r, "end_to_end_ms") or latency_value(r, "total_ms") or 0.0
            vae = latency_value(r, "vae_ms") or 0.0
            denoise = _denoise_ms(r, total, vae)
            peak = latency_value(r, "peak_gib", "max") or latency_value(r, "peak_gib") or 0.0
            rsd, _lo, _hi = _spread(r)
            clock, pct, _thr = _clock(r)
            fwd_gain = f"{base_ms / med:6.2f}×" if (base_ms > 0 and med > 0) else "    n/a"
            e2e_gain = f"{base_total / total:6.2f}×" if (base_total > 0 and total > 0) else "    n/a"
            mark = " ←基准" if (multi_preset and r is base) else ""
            lines.append(
                f"{step_cnt:5d} {str(r.get('preset') or r.get('mode') or '?'):12s} "
                f"{med:7.0f} {('-' if rsd is None else f'{rsd:5.1f}')} "
                f"{fwd_gain} {denoise / 1000:8.2f} {total / 1000:8.2f} {e2e_gain} "
                f"{vae / 1000:6.2f} {peak:7.2f} "
                f"{('' if clock is None else f'{clock:7.0f}')} "
                f"{('' if pct is None else f'{pct:5.0f}')} {measurement_count(r):2d}"
                f"{mark}"
            )
    lines.append("说明：按采样步数升序汇总；同一步数内以基准档为 1.00× 计算加速比（取各轮中位数）。")
    return "\n".join(lines)


def steps_compare_markdown_table(rows: list[dict], baseline: str | None = None) -> str:
    """将多步数 bench 对比结果渲染为 Markdown 表格（按步数升序）。"""
    rows = [r for r in rows if latency_value(r, "ms_per_fwd") is not None]
    if not rows:
        return "(空)"

    md_rows: list[dict] = []
    for step_cnt, group in _group_by_steps(rows):
        picked = _pick_by_preset(group)
        base = _pick_baseline(picked, baseline)
        base_ms = latency_value(base, "ms_per_fwd") or 0.0
        base_total = latency_value(base, "end_to_end_ms") or latency_value(base, "total_ms") or 0.0
        multi_preset = len(picked) > 1
        for r in picked:
            med = latency_value(r, "ms_per_fwd") or 0.0
            total = latency_value(r, "end_to_end_ms") or latency_value(r, "total_ms") or 0.0
            vae = latency_value(r, "vae_ms") or 0.0
            denoise = _denoise_ms(r, total, vae)
            alloc = latency_value(r, "peak_gib", "max") or latency_value(r, "peak_gib") or 0.0
            resv = latency_value(r, "peak_reserved_gib", "max") or latency_value(r, "peak_reserved_gib") or 0.0
            rsd, _lo, _hi = _spread(r)
            clock, pct, _thr = _clock(r)
            preset = str(r.get("preset") or r.get("mode") or "?")
            preset_cell = f"`{preset}` (baseline)" if (multi_preset and r is base) else f"`{preset}`"
            fwd_gain = f"{base_ms / med:.2f}×" if (base_ms > 0 and med > 0) else "n/a"
            e2e_gain = f"{base_total / total:.2f}×" if (base_total > 0 and total > 0) else "n/a"
            vram = f"{alloc:.2f} / {resv:.2f}" if resv > 0 else f"{alloc:.2f}"
            clk = f"{clock:.0f} MHz ({pct:.0f}%)" if (clock is not None and pct is not None) else "-"
            md_rows.append({
                "Steps": str(step_cnt),
                "Preset": preset_cell,
                "端到端 (s)": f"{total / 1000:.2f}",
                "端到端加速": e2e_gain,
                "Denoise (s)": f"{denoise / 1000:.2f}",
                "每 Forward (ms)": f"{med:.0f}",
                "Forward 加速": fwd_gain,
                "RSD": "-" if rsd is None else f"±{rsd:.2f}%",
                "VAE (s)": f"{vae / 1000:.2f}",
                "峰值显存 Alloc/Resv (GiB)": vram,
                "SM 时钟": clk,
                "n": str(measurement_count(r)),
            })
    cols = ["Steps", "Preset", "端到端 (s)", "端到端加速", "Denoise (s)",
            "每 Forward (ms)", "Forward 加速", "RSD", "VAE (s)",
            "峰值显存 Alloc/Resv (GiB)", "SM 时钟", "n"]
    return render_markdown_table(md_rows, cols)


def suite_table(rows: list[dict]) -> str:
    """profile / matrix 结果的对照表：档位 × 分辨率 × 时间 × 分类占比。"""
    rows = [r for r in rows if "size" in r and ("fwd_clean_ms" in r or "fwd_profiled_ms" in r)]
    if not rows:
        return "没有可汇总的 profile 结果"
    rows.sort(key=lambda r: (-int(r.get("size", 0)), str(r.get("preset", ""))))
    head = (f"{'档位':10s} {'分辨率':>6s} {'fwd(prof)':>10s} {'fwd(净)':>8s} {'kernel':>8s} "
            f"{'空转%':>6s} {'发射':>6s} {'VAE':>7s} {'峰值GiB':>7s} | 分类 ms")
    lines = [head]
    for r in rows:
        k = r.get("kernels", {}) or {}
        lines.append(f"{str(r.get('preset', '?')):10s} {int(r.get('size', 0)):6d} "
                     f"{r.get('fwd_profiled_ms', 0):10.1f} {r.get('fwd_clean_ms', 0):8.1f} "
                     f"{k.get('kernel_ms', 0):8.1f} {k.get('idle_pct', 0):6.1f} "
                     f"{k.get('launches', 0):6d} {r.get('vae_ms', 0):7.1f} "
                     f"{r.get('peak_gib', 0):7.2f} | {k.get('cat_ms', {})}")
    return "\n".join(lines)


__all__ = ["render_markdown_table", "load_jsons", "filter_kind", "latency_value",
           "measurement_count", "bench_table", "compare_table", "compare_markdown_table",
           "steps_compare_table", "steps_compare_markdown_table", "suite_table"]
