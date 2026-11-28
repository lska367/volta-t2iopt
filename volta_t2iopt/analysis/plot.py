"""用 matplotlib 从 bench compare JSON 绘制汇总图表（单一事实源，不硬编码数字）。

用法：
    python -m volta_t2iopt.analysis.plot --dir results --out docs/assets/bench_v100_summary.png
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from .report import latency_value


def _load_compare(directory: Path, model: str, size: int, steps: int, tag: str) -> list[dict]:
    suffix = f"_{tag}" if tag else ""
    path = directory / f"compare_{model}_{size}_{steps}step{suffix}.json"
    if not path.exists():
        raise FileNotFoundError(f"缺少对比结果：{path}")
    blob = json.loads(path.read_text())
    return list(blob.get("rows", []))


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


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m volta_t2iopt.analysis.plot")
    ap.add_argument("--dir", default="results", help="compare_*.json 所在目录")
    ap.add_argument("--out", default="docs/assets/bench_v100_summary.png")
    ap.add_argument("--model", default="z-image-turbo")
    ap.add_argument("--steps", type=int, default=9)
    ap.add_argument("--tag", default="full")
    ap.add_argument("--dpi", type=int, default=180)
    args = ap.parse_args(argv)
    path = plot_bench_summary(args.dir, args.out, model=args.model, steps=args.steps,
                              tag=args.tag, dpi=args.dpi)
    print(f"-> {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
