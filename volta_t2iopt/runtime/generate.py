"""一次生成 = 条件 → 计时 → 出图 → 落盘。

`warmup` 与 `runs` 是分开的：warmup 只为了把时钟/分配器/JIT 推到稳态，它的数字**不参与统计**。
`result.stats` 只汇总测量轮（中位数/极值/离散度），`result.timing` 保留最后一个测量轮
（旧字段语义不变，gate 与旧报表照旧可读）。
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

import numpy as np
import torch

from ..models import detect_adapter, get_adapter
from ..models.base import GenerationConditions, ModelAdapter
from ..paths import results_root
from ..prompts import resolve as resolve_prompt
from .cache import prepare_conditions
from .timing import StageTiming, StepRecorder, spans_ms, summarize_runs, timed_decode


@dataclass
class RunResult:
    image: Any = None
    latents: torch.Tensor | None = None
    timing: StageTiming = field(default_factory=StageTiming)   # 最后一个测量轮
    timings: list[StageTiming] = field(default_factory=list)   # 所有测量轮
    stats: dict = field(default_factory=dict)                  # summarize_runs(timings)
    meta: dict = field(default_factory=dict)
    files: dict[str, str] = field(default_factory=dict)
    stem: str = ""

    def to_dict(self) -> dict:
        out: dict = dict(stem=self.stem)
        out.update(self.meta)          # 两者都有 forwards，timing 的优先（口径一致）
        out.update(self.timing.to_dict())
        if self.stats:
            out["latency"] = self.stats
        out["files"] = self.files
        return out


def generate(pipe, adapter: ModelAdapter | None = None, *, prompt: str = "portrait",
             conditions: GenerationConditions | None = None, size: int | None = None,
             steps: int | None = None, seed: int = 0, runs: int = 1, warmup: int = 0,
             guidance: float | None = None, output_type: str = "pil", capture_latents: bool = False,
             out_dir: Path | str | None = None, tag: str = "", stem: str | None = None,
             use_cache: bool = True, save: bool = True, verbose: bool = True,
             extra_meta: dict | None = None,
             on_run: Callable[[int, "StageTiming", bool], None] | None = None) -> RunResult:
    """跑生成并计时。

    - `warmup`：只预热，数字丢掉（把 SM 时钟、分配器、JIT 推到稳态）。
    - `runs`：测量轮数；`result.stats` 汇总全部测量轮，`result.timing` 是最后一轮。
    """
    adapter = adapter or detect_adapter(pipe)
    size = int(size or adapter.default_size)
    steps = int(steps or adapter.default_steps)
    warmup = max(int(warmup), 0)
    runs = max(int(runs), 1)

    prep_ms = 0.0
    if conditions is None:
        t_prep = time.perf_counter()
        conditions = prepare_conditions(pipe, adapter, resolve_prompt(prompt),
                                        use_cache=use_cache)
        prep_ms = (time.perf_counter() - t_prep) * 1e3

    result = RunResult()
    images = None
    timings: list[StageTiming] = []
    for run_i in range(warmup + runs):
        is_warmup = run_i < warmup
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
        # 只在最后一个测量轮抓 latent（前面几轮抓了也会被覆盖，白占显存）
        capture_at = (steps - 1) if (capture_latents and run_i == warmup + runs - 1) else None
        recorder = StepRecorder(capture_latents_at=capture_at)
        with timed_decode(pipe) as decode_spans:
            recorder.start()
            t_start = time.perf_counter()
            images = adapter.run(pipe, conditions, size=size, steps=steps, seed=seed,
                                 output_type=output_type, callback=recorder,
                                 guidance_scale=guidance)
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            wall_ms = (time.perf_counter() - t_start) * 1e3
        vae_ms = spans_ms(decode_spans)

        # 采样用 event 量（不含 host 抖动）；拿不到就用墙钟
        try:
            total_ms = recorder.marks[-1].since(recorder.marks[0]) + vae_ms
        except Exception:
            total_ms = wall_ms
        per_step = recorder.intervals()
        timing = StageTiming(
            total_ms=total_ms, denoise_ms=max(total_ms - vae_ms, 0.0), vae_ms=vae_ms,
            te_ms=prep_ms, wall_ms=wall_ms,
            per_step_ms=per_step, forwards=recorder.calls,
            peak_gib=(torch.cuda.max_memory_allocated() / 2**30) if torch.cuda.is_available() else 0.0,
            peak_reserved_gib=((torch.cuda.max_memory_reserved() / 2**30)
                               if torch.cuda.is_available() else 0.0),
        )
        label = (f"warmup {run_i + 1}/{warmup}" if is_warmup
                 else f"run {run_i - warmup + 1}/{runs}")
        if verbose:
            print(f"[{adapter.name} {size}px/{steps}step {label}] {timing.summary_line()}",
                  flush=True)
        if not is_warmup:
            timings.append(timing)
            result.timing, result.latents = timing, recorder.latents
        if on_run is not None:
            # 在每轮跑完、且不计时的时刻回调（bench 用它采样 GPU 时钟/降频状态）
            try:
                on_run(run_i, timing, is_warmup)
            except Exception as exc:  # pragma: no cover - 观测不能把主流程打挂
                if verbose:
                    print(f"[warn] on_run 回调失败：{exc}", flush=True)

    result.timings = timings
    result.stats = summarize_runs(timings)

    image = images[0] if images else None
    result.image = image
    result.meta = dict(model=adapter.name, size=size, steps=steps, seed=seed,
                       guidance=(None if guidance is None else float(guidance)),
                       prompt=conditions.prompt, forwards=result.timing.forwards,
                       warmup=warmup, runs_measured=len(timings),
                       prep_ms=round(prep_ms, 1), te_cached=bool(use_cache))
    if extra_meta:
        result.meta.update(extra_meta)
    if image is not None:
        arr = np.asarray(image.convert("RGB"), dtype=np.float32) / 255.0
        result.meta.update(img_mean=round(float(arr.mean()), 4),
                           img_std=round(float(arr.std()), 4),
                           img_nan=bool(np.isnan(arr).any()))

    if save:
        out = Path(out_dir) if out_dir is not None else results_root()
        out.mkdir(parents=True, exist_ok=True)
        stem = stem or f"{adapter.name}_{size}_{steps}step{('_' + tag) if tag else ''}"
        result.stem = stem
        png = out / f"{stem}.png"
        js = out / f"{stem}.json"
        if image is not None:
            image.save(png)
            result.files["png"] = str(png)
        if result.latents is not None:
            pt = out / f"{stem}.latent.pt"
            torch.save(result.latents.float().cpu(), pt)
            result.files["latent"] = str(pt)
        js.write_text(json.dumps(result.to_dict(), indent=2, ensure_ascii=False))
        result.files["json"] = str(js)
        if verbose:
            print(f"-> {png}" if image is not None else "-> (无图)", flush=True)
    return result
