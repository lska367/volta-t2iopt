"""用 matplotlib 从 bench compare JSON 绘制汇总图表（单一事实源，不硬编码数字）。

用法：
    python -m volta_t2iopt.analysis.plot --dir results --out docs/assets/bench_v100_summary.png
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from .report import latency_value, measurement_count


def _load_compare(directory: Path, model: str, size: int, steps: int, tag: str) -> list[dict]:
    suffix = f"_{tag}" if tag else ""
    path = directory / f"compare_{model}_{size}_{steps}step{suffix}.json"
    if not path.exists():
        raise FileNotFoundError(f"缺少对比结果：{path}")
    blob = json.loads(path.read_text())
    return list(blob.get("rows", []))


def _load_steps_rows(directory: Path, model: str, size: int, steps_list: tuple[int, ...],
                     tag: str) -> list[dict]:
    """按优先级加载多步数 bench 记录（单一事实源）。"""
    suffix = f"_{tag}" if tag else ""
    rows: list[dict] = []

    summary_path = directory / f"compare_steps_{model}_{size}{suffix}.json"
    if summary_path.exists():
        blob = json.loads(summary_path.read_text())
        rows.extend(blob.get("rows", []))

    if not rows:
        for s in steps_list:
            cmp_path = directory / f"compare_{model}_{size}_{s}step{suffix}.json"
            if cmp_path.exists():
                blob = json.loads(cmp_path.read_text())
                rows.extend(blob.get("rows", []))
                continue
            pattern = f"bench_{model}_*_{size}_{s}step{suffix}.json"
            for f in sorted(directory.glob(pattern)):
                try:
                    blob = json.loads(f.read_text())
                except (json.JSONDecodeError, UnicodeDecodeError):
                    continue
                if isinstance(blob, dict) and blob.get("kind") == "bench":
                    rows.append(blob)

    if not rows:
        for f in sorted(directory.glob(f"bench_steps_{model}_*_{size}{suffix}.json")):
            try:
                blob = json.loads(f.read_text())
            except (json.JSONDecodeError, UnicodeDecodeError):
                continue
            if isinstance(blob, dict):
                rows.extend(blob.get("rows", []))

    want_steps = set(steps_list)
    filtered = [
        r for r in rows
        if isinstance(r, dict)
        and int(r.get("size") or 0) == size
        and int(r.get("steps") or 0) in want_steps
        and latency_value(r, "ms_per_fwd") is not None
    ]
    if not filtered:
        raise FileNotFoundError(
            f"在 {directory} 未找到 {model} ({size}px, steps={list(steps_list)}, tag={tag!r}) 的多步数结果"
        )
    return filtered


def _by_preset(rows: list[dict]) -> dict[str, dict]:
    return {str(r.get("preset") or r.get("mode") or "?"): r for r in rows}


def plot_bench_summary(results_dir: Path | str = "results",
                       out_path: Path | str = "docs/assets/bench_v100_summary.png",
                       *, model: str = "z-image-turbo", steps: int = 9,
                       tag: str = "full", sizes: tuple[int, ...] = (512, 768, 1024),
                       dpi: int = 180) -> Path:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    rdir = Path(results_dir)
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    rows_by_size = {s: _by_preset(_load_compare(rdir, model, s, steps, tag)) for s in sizes}
    ablation_size = max(sizes)
    ab_map = rows_by_size[ablation_size]
    ab_order = [p for p in ("noop", "s2", "s3", "v100_sm70") if p in ab_map]
    ab_labels = {
        "noop": "noop\n(bf16 base)",
        "s2": "s2\n(+Linear)",
        "s3": "s3\n(+Attn)",
        "v100_sm70": "v100_sm70\n(+VAE)",
    }

    # --- 统一风格 ---
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "axes.edgecolor": "#CBD5E1",
        "axes.linewidth": 0.9,
        "grid.color": "#E2E8F0",
        "grid.linestyle": "--",
        "grid.linewidth": 0.7,
    })

    fig, axes = plt.subplots(1, 3, figsize=(16.5, 5.2), dpi=dpi)
    fig.patch.set_facecolor("white")

    # =========================================================================
    # Panel A: 1024x1024 Ablation (Denoise + VAE stacked)
    # =========================================================================
    ax = axes[0]
    x = np.arange(len(ab_order))
    denoise_s = [
        (latency_value(ab_map[p], "denoise_ms") or 0.0) / 1000.0 for p in ab_order
    ]
    vae_s = [
        (latency_value(ab_map[p], "vae_ms") or 0.0) / 1000.0 for p in ab_order
    ]
    e2e_s = [
        (latency_value(ab_map[p], "end_to_end_ms") or latency_value(ab_map[p], "total_ms") or 0.0)
        / 1000.0
        for p in ab_order
    ]
    base_e2e = e2e_s[0] if e2e_s else 1.0

    bar_colors = ["#64748B", "#3B82F6", "#0EA5E9", "#10B981"]
    ax.bar(x, denoise_s, width=0.56, color=bar_colors[:len(ab_order)], label="Denoise (DiT)", zorder=3)
    ax.bar(x, vae_s, width=0.56, bottom=denoise_s, color="#F59E0B", label="VAE Decode", zorder=3)

    for i, total in enumerate(e2e_s):
        gain = base_e2e / total if total > 0 else 0.0
        txt = f"{total:.1f}s\n({gain:.2f}×)"
        ax.text(x[i], total + base_e2e * 0.02, txt, ha="center", va="bottom",
                fontsize=9.5, fontweight="bold" if i == len(ab_order) - 1 else "normal",
                color="#0F172A")

    ax.set_title(f"(a) {ablation_size}×{ablation_size} / {steps}-step Ablation",
                 fontsize=11.5, fontweight="bold", pad=12, color="#0F172A")
    ax.set_ylabel("End-to-End Latency (s, median n=3)", fontsize=10, color="#334155")
    ax.set_xticks(x)
    ax.set_xticklabels([ab_labels.get(p, p) for p in ab_order], fontsize=9.5)
    ax.set_ylim(0, base_e2e * 1.18)
    ax.yaxis.grid(True, zorder=0)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(frameon=False, fontsize=9, loc="upper right")

    # =========================================================================
    # Panel B: Multi-Resolution Scaling (noop vs v100_sm70)
    # =========================================================================
    ax = axes[1]
    sx = np.arange(len(sizes))
    w = 0.34
    base_vals = [
        (latency_value(rows_by_size[s]["noop"], "end_to_end_ms") or 0.0) / 1000.0
        for s in sizes
    ]
    opt_vals = [
        (latency_value(rows_by_size[s]["v100_sm70"], "end_to_end_ms") or 0.0) / 1000.0
        for s in sizes
    ]

    ax.bar(sx - w / 2, base_vals, width=w, color="#64748B", label="noop (bf16 baseline)", zorder=3)
    ax.bar(sx + w / 2, opt_vals, width=w, color="#10B981", label="v100_sm70 (optimized)", zorder=3)

    ymax_b = max(base_vals) if base_vals else 1.0
    for i, (bv, ov) in enumerate(zip(base_vals, opt_vals)):
        ax.text(sx[i] - w / 2, bv + ymax_b * 0.02, f"{bv:.1f}s", ha="center", va="bottom",
                fontsize=9, color="#475569")
        gain = bv / ov if ov > 0 else 0.0
        ax.text(sx[i] + w / 2, ov + ymax_b * 0.02, f"{ov:.1f}s\n({gain:.2f}×)",
                ha="center", va="bottom", fontsize=9.2, fontweight="bold", color="#047857")

    ax.set_title(f"(b) Multi-Resolution Scaling ({steps} steps)",
                 fontsize=11.5, fontweight="bold", pad=12, color="#0F172A")
    ax.set_ylabel("End-to-End Latency (s, median n=3)", fontsize=10, color="#334155")
    ax.set_xticks(sx)
    ax.set_xticklabels([f"{s}×{s}" for s in sizes], fontsize=10)
    ax.set_ylim(0, ymax_b * 1.18)
    ax.yaxis.grid(True, zorder=0)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(frameon=False, fontsize=9, loc="upper left")

    # =========================================================================
    # Panel C: Peak VRAM (Allocated vs Reserved) at 1024x1024
    # =========================================================================
    ax = axes[2]
    alloc_gib = [
        latency_value(ab_map[p], "peak_gib", "max") or latency_value(ab_map[p], "peak_gib") or 0.0
        for p in ab_order
    ]
    resv_gib = [
        latency_value(ab_map[p], "peak_reserved_gib", "max")
        or latency_value(ab_map[p], "peak_reserved_gib") or 0.0
        for p in ab_order
    ]

    ax.bar(x - w / 2, alloc_gib, width=w, color="#2563EB", label="Peak Allocated", zorder=3)
    ax.bar(x + w / 2, resv_gib, width=w, color="#93C5FD", label="Peak Reserved", zorder=3)
    ax.axhline(32.0, color="#EF4444", linestyle=":", linewidth=1.3, label="V100 Limit (32 GiB)", zorder=2)

    for i, (al, rs) in enumerate(zip(alloc_gib, resv_gib)):
        ax.text(x[i] - w / 2, al + 0.5, f"{al:.1f}", ha="center", va="bottom",
                fontsize=8.8, color="#1E3A8A")
        ax.text(x[i] + w / 2, rs + 0.5, f"{rs:.1f}", ha="center", va="bottom",
                fontsize=8.8, fontweight="bold" if i == len(ab_order) - 1 else "normal",
                color="#0F172A")

    if len(resv_gib) >= 2:
        saved = resv_gib[0] - resv_gib[-1]
        if saved > 0:
            ax.annotate(f"-{saved:.1f} GiB reserved",
                        xy=(x[-1] + w / 2, resv_gib[-1] + 2.2),
                        xytext=(x[-1] - 0.55, 29.0),
                        arrowprops=dict(arrowstyle="->", color="#059669", lw=1.3),
                        fontsize=9, fontweight="bold", color="#059669", ha="center")

    ax.set_title(f"(c) Peak VRAM at {ablation_size}×{ablation_size}",
                 fontsize=11.5, fontweight="bold", pad=12, color="#0F172A")
    ax.set_ylabel("GPU Memory (GiB)", fontsize=10, color="#334155")
    ax.set_xticks(x)
    ax.set_xticklabels([ab_labels.get(p, p) for p in ab_order], fontsize=9.5)
    ax.set_ylim(0, 40.5)
    ax.yaxis.grid(True, zorder=0)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(frameon=False, fontsize=8.5, loc="upper left", ncol=2)

    fig.suptitle(
        "volta-t2iopt on Tesla V100-PCIE-32GB (sm_70) · Z-Image-Turbo 6B DiT (warmup=1, repeats=3)",
        fontsize=13, fontweight="bold", y=0.99, color="#0F172A",
    )
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(out, dpi=dpi, facecolor="white")
    plt.close(fig)
    return out


def plot_steps_scaling(results_dir: Path | str = "results",
                       out_path: Path | str = "docs/assets/bench_v100_steps_scaling.png",
                       *, model: str = "z-image-turbo", size: int = 1024,
                       steps_list: tuple[int, ...] = (9, 36, 72, 144, 200),
                       presets: tuple[str, ...] | None = None,
                       tag: str = "steps", dpi: int = 180) -> Path:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    rdir = Path(results_dir)
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    rows = _load_steps_rows(rdir, model, size, steps_list, tag)
    cell_map: dict[tuple[int, str], dict] = {}
    found_presets: list[str] = []
    for r in rows:
        s = int(r.get("steps") or 0)
        p = str(r.get("preset") or r.get("mode") or "?")
        if p not in found_presets:
            found_presets.append(p)
        prev = cell_map.get((s, p))
        if prev is None or measurement_count(r) > measurement_count(prev):
            cell_map[(s, p)] = r

    if presets:
        preset_order = [p for p in presets if any((s, p) in cell_map for s in steps_list)]
    else:
        preferred = ["noop", "s2", "s3", "v100_sm70"]
        preset_order = [p for p in preferred if p in found_presets]
        preset_order.extend(p for p in found_presets if p not in preset_order)

    active_steps = [s for s in steps_list if any((s, p) in cell_map for p in preset_order)]
    if not preset_order or not active_steps:
        raise FileNotFoundError(f"没有匹配的有效多步数数据：presets={presets}, steps={steps_list}")

    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "axes.edgecolor": "#CBD5E1",
        "axes.linewidth": 0.9,
        "grid.color": "#E2E8F0",
        "grid.linestyle": "--",
        "grid.linewidth": 0.7,
    })

    palette = {
        "noop": "#64748B",
        "s2": "#3B82F6",
        "s3": "#0EA5E9",
        "v100_sm70": "#10B981",
    }
    fallback_colors = ["#8B5CF6", "#F59E0B", "#EC4899", "#14B8A6"]
    color_for = {}
    fi = 0
    for p in preset_order:
        if p in palette:
            color_for[p] = palette[p]
        else:
            color_for[p] = fallback_colors[fi % len(fallback_colors)]
            fi += 1

    fig, axes = plt.subplots(1, 3, figsize=(16.5, 5.2), dpi=dpi)
    fig.patch.set_facecolor("white")
    x = np.arange(len(active_steps))
    step_labels = [str(s) for s in active_steps]

    # (a) End-to-End Latency vs Sampling Steps
    ax = axes[0]
    series_e2e: dict[str, list[float | None]] = {}
    ymax_e2e = 0.0
    for p in preset_order:
        vals: list[float | None] = []
        for s in active_steps:
            row = cell_map.get((s, p))
            v = ((latency_value(row, "end_to_end_ms") or latency_value(row, "total_ms")) / 1000.0) if row else None
            vals.append(v)
            if v is not None:
                ymax_e2e = max(ymax_e2e, v)
        series_e2e[p] = vals

    base_p = preset_order[0]
    opt_p = preset_order[-1]
    for p in preset_order:
        vals = series_e2e[p]
        xs = [xi for xi, v in zip(x, vals) if v is not None]
        ys = [v for v in vals if v is not None]
        ax.plot(xs, ys, marker="o", linewidth=2.2, markersize=6, color=color_for[p], label=p, zorder=3)
        for xi, yi in zip(xs, ys):
            lbl = f"{yi:.1f}s"
            offset = (0, 7)
            va = "bottom"
            ha = "center"
            if len(preset_order) >= 2 and p == opt_p:
                bv = series_e2e[base_p][xi]
                if bv and yi > 0:
                    lbl = f"{yi:.1f}s ({bv / yi:.2f}×)"
                    if (bv - yi) < max(ymax_e2e, 1.0) * 0.12:
                        offset = (6, -11)
                        va = "top"
            ax.annotate(
                lbl, (xi, yi), xytext=offset, textcoords="offset points",
                ha=ha, va=va, fontsize=8.3,
                fontweight="bold" if (len(preset_order) >= 2 and p == opt_p) else "normal",
                color=color_for[p],
            )

    ax.set_title(f"(a) End-to-End Latency vs Steps ({size}×{size})",
                 fontsize=11.5, fontweight="bold", pad=12, color="#0F172A")
    ax.set_xlabel("Sampling Steps", fontsize=10, color="#334155")
    ax.set_ylabel("End-to-End Latency (s, median)", fontsize=10, color="#334155")
    ax.set_xticks(x)
    ax.set_xticklabels(step_labels, fontsize=9.5)
    ax.set_xlim(-0.35, len(active_steps) - 0.55)
    ax.set_ylim(-max(ymax_e2e, 1.0) * 0.11, max(ymax_e2e, 1.0) * 1.18)
    ax.yaxis.grid(True, zorder=0)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(frameon=False, fontsize=9, loc="upper left")

    # (b) Per-Forward Latency (ms/fwd) vs Sampling Steps
    ax = axes[1]
    series_fwd: dict[str, list[float | None]] = {}
    ymax_fwd = 0.0
    for p in preset_order:
        vals = []
        for s in active_steps:
            row = cell_map.get((s, p))
            v = latency_value(row, "ms_per_fwd") if row else None
            vals.append(v)
            if v is not None:
                ymax_fwd = max(ymax_fwd, v)
        series_fwd[p] = vals

    for p in preset_order:
        vals = series_fwd[p]
        xs = [xi for xi, v in zip(x, vals) if v is not None]
        ys = [v for v in vals if v is not None]
        ax.plot(xs, ys, marker="s", linewidth=2.2, markersize=6, color=color_for[p], label=p, zorder=3)
        for xi, yi in zip(xs, ys):
            ax.annotate(
                f"{yi:.0f}", (xi, yi), xytext=(0, 7), textcoords="offset points",
                ha="center", va="bottom", fontsize=8.3, color=color_for[p],
            )

    ax.set_title(f"(b) Per-Forward Latency vs Steps ({size}×{size})",
                 fontsize=11.5, fontweight="bold", pad=12, color="#0F172A")
    ax.set_xlabel("Sampling Steps", fontsize=10, color="#334155")
    ax.set_ylabel("Per-Forward Latency (ms/fwd, median)", fontsize=10, color="#334155")
    ax.set_xticks(x)
    ax.set_xticklabels(step_labels, fontsize=9.5)
    ax.set_xlim(-0.35, len(active_steps) - 0.65)
    ax.set_ylim(0, max(ymax_fwd, 1.0) * 1.28)
    ax.yaxis.grid(True, zorder=0)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(frameon=False, fontsize=9, loc="upper left", ncol=2)

    # (c) Peak VRAM (Allocated vs Reserved) vs Sampling Steps
    ax = axes[2]
    last_resv: dict[str, float] = {}
    right_labels: list[tuple[float, float, str, str, bool]] = []
    for p in preset_order:
        alloc_vals = []
        resv_vals = []
        for s in active_steps:
            row = cell_map.get((s, p))
            al = (latency_value(row, "peak_gib", "max") or latency_value(row, "peak_gib")) if row else None
            rs = (latency_value(row, "peak_reserved_gib", "max") or latency_value(row, "peak_reserved_gib")) if row else None
            alloc_vals.append(al)
            resv_vals.append(rs)
        xs_a = [xi for xi, v in zip(x, alloc_vals) if v is not None]
        ys_a = [v for v in alloc_vals if v is not None]
        xs_r = [xi for xi, v in zip(x, resv_vals) if v is not None and v > 0]
        ys_r = [v for v in resv_vals if v is not None and v > 0]
        if ys_r:
            ax.plot(xs_r, ys_r, marker="o", linewidth=2.0, color=color_for[p], label=f"{p} (resv)", zorder=3)
            last_resv[p] = ys_r[-1]
            right_labels.append((xs_r[-1], ys_r[-1], f"{ys_r[-1]:.1f}", color_for[p],
                                 len(preset_order) >= 2 and p == opt_p))
        if ys_a:
            ax.plot(xs_a, ys_a, marker="^", linewidth=1.6, linestyle="--", color=color_for[p],
                    alpha=0.75, label=f"{p} (alloc)", zorder=3)
            if not (ys_r and abs(ys_a[-1] - ys_r[-1]) < 1.2):
                right_labels.append((xs_a[-1], ys_a[-1], f"{ys_a[-1]:.1f}", color_for[p], False))

    # 右侧显存标签避让（例如 noop alloc 17.6 与 v100_sm70 resv 17.5）
    right_labels.sort(key=lambda item: item[1])
    prev_y: float | None = None
    for idx_lbl, (lx, ly, txt, col, bold) in enumerate(right_labels):
        y_off = 0
        va = "center"
        if prev_y is not None and abs(ly - prev_y) < 1.5:
            y_off = 5
            va = "bottom"
        elif idx_lbl + 1 < len(right_labels) and abs(right_labels[idx_lbl + 1][1] - ly) < 1.5:
            y_off = -5
            va = "top"
        ax.annotate(
            txt, (lx, ly), xytext=(6, y_off), textcoords="offset points",
            ha="left", va=va, fontsize=8.3,
            fontweight="bold" if bold else "normal", color=col,
        )
        prev_y = ly

    if len(preset_order) >= 2 and base_p in last_resv and opt_p in last_resv:
        saved = last_resv[base_p] - last_resv[opt_p]
        if saved > 1.0:
            mid_x = max(0.5, (len(active_steps) - 1) * 0.5)
            ax.annotate(
                f"-{saved:.1f} GiB reserved",
                xy=(mid_x, last_resv[opt_p] + 0.4),
                xytext=(mid_x, last_resv[base_p] - 3.0),
                arrowprops=dict(arrowstyle="->", color="#059669", lw=1.3),
                fontsize=9, fontweight="bold", color="#059669", ha="center",
            )

    ax.axhline(32.0, color="#EF4444", linestyle=":", linewidth=1.3, label="V100 Limit (32 GiB)", zorder=2)
    ax.set_title(f"(c) Peak VRAM vs Steps ({size}×{size})",
                 fontsize=11.5, fontweight="bold", pad=12, color="#0F172A")
    ax.set_xlabel("Sampling Steps", fontsize=10, color="#334155")
    ax.set_ylabel("GPU Memory (GiB)", fontsize=10, color="#334155")
    ax.set_xticks(x)
    ax.set_xticklabels(step_labels, fontsize=9.5)
    ax.set_xlim(-0.3, len(active_steps) - 0.35)
    ax.set_ylim(0, 40.0)
    ax.yaxis.grid(True, zorder=0)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(frameon=False, fontsize=8.0, loc="upper left", ncol=2)

    fig.suptitle(
        f"volta-t2iopt Multi-Step Scaling · {model} ({size}×{size}, steps={'/'.join(step_labels)})",
        fontsize=13, fontweight="bold", y=0.99, color="#0F172A",
    )
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(out, dpi=dpi, facecolor="white")
    plt.close(fig)
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m volta_t2iopt.analysis.plot")
    ap.add_argument("--mode", choices=["summary", "steps"], default="summary",
                    help="summary=三联消融/分辨率总图；steps=多步数趋势图")
    ap.add_argument("--dir", default="results", help="compare_*.json 所在目录")
    ap.add_argument("--out", default=None, help="输出 PNG 路径")
    ap.add_argument("--model", default="z-image-turbo")
    ap.add_argument("--size", type=int, default=1024, help="steps 模式的分辨率")
    ap.add_argument("--steps", type=int, default=9)
    ap.add_argument("--steps-list", type=int, nargs="+", default=[9, 36, 72, 144, 200],
                    help="steps 模式的步数列表")
    ap.add_argument("--presets", nargs="+", default=None, help="steps 模式下指定绘制的 preset 顺序")
    ap.add_argument("--tag", default=None)
    ap.add_argument("--dpi", type=int, default=180)
    args = ap.parse_args(argv)

    if args.mode == "steps":
        out = args.out or "docs/assets/bench_v100_steps_scaling.png"
        tag = "steps" if args.tag is None else args.tag
        path = plot_steps_scaling(
            args.dir, out, model=args.model, size=args.size,
            steps_list=tuple(args.steps_list),
            presets=tuple(args.presets) if args.presets else None,
            tag=tag, dpi=args.dpi,
        )
    else:
        out = args.out or "docs/assets/bench_v100_summary.png"
        tag = "full" if args.tag is None else args.tag
        path = plot_bench_summary(args.dir, out, model=args.model, steps=args.steps,
                                  tag=tag, dpi=args.dpi)
    print(f"-> {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
