"""bench 的口径：预热/重复统计、GPU 状态留痕、报表过滤与 A/B。"""

from __future__ import annotations

import argparse
import json
import time

import pytest
import torch
from PIL import Image

from volta_t2iopt.analysis.report import (bench_table, compare_table, filter_kind,
                                          latency_value, load_jsons, measurement_count)
from volta_t2iopt.cli import bench as bench_cli
from volta_t2iopt.cli import report as report_cli
from volta_t2iopt.models.base import GenerationConditions, ModelAdapter
from volta_t2iopt.runtime import env as env_mod
from volta_t2iopt.runtime.env import clock_line, clock_warnings, decode_throttle
from volta_t2iopt.runtime.generate import generate
from volta_t2iopt.runtime.timing import StageTiming, stat, summarize_runs


# --- 统计口径 ---
def test_stat_reports_median_and_spread():
    s = stat([1000.0, 1004.0, 996.0])
    assert s["n"] == 3
    assert s["median"] == pytest.approx(1000.0)
    assert s["min"] == 996.0 and s["max"] == 1004.0
    assert s["rsd_pct"] == pytest.approx(0.33, abs=0.01)


def test_stat_single_measurement_is_explicit():
    s = stat([42.0])
    assert s["n"] == 1 and s["std"] == 0.0 and s["median"] == 42.0
    assert stat([]) == {}


def test_summarize_runs_keeps_every_run_and_step_stats():
    timings = [
        StageTiming(total_ms=1000, denoise_ms=900, vae_ms=100, te_ms=10,
                    per_step_ms=[90, 100], forwards=2, peak_gib=1.0),
        StageTiming(total_ms=1100, denoise_ms=1000, vae_ms=100, te_ms=10,
                    per_step_ms=[100, 110], forwards=2, peak_gib=1.2),
    ]
    out = summarize_runs(timings)
    assert out["n"] == 2
    assert out["ms_per_fwd"]["median"] == pytest.approx(475.0)
    assert out["end_to_end_ms"]["median"] == pytest.approx(1060.0)
    assert out["peak_gib"]["max"] == 1.2
    assert out["step_ms"]["n"] == 4
    assert out["first_step_ms"]["median"] == pytest.approx(95.0)
    assert out["per_run_ms_per_fwd"] == [450.0, 500.0]


# --- GPU 状态留痕 ---
def test_decode_throttle_bits():
    assert decode_throttle(0) == []
    # 0x88 = hw_slowdown(bit3) + hw_power_brake(bit7)
    assert decode_throttle(0x88) == ["hw_slowdown", "hw_power_brake"]


def test_gpu_snapshot_without_nvidia_smi(monkeypatch):
    monkeypatch.setattr(env_mod.shutil, "which", lambda _name: None)
    assert env_mod.gpu_snapshot() == {"available": False}
    assert "未采集" in clock_line({})


def test_clock_line_prints_facts():
    snap = dict(available=True, sm_clock_mhz=1380, sm_clock_max_mhz=1380, clock_pct=100.0,
                mem_clock_mhz=877, temp_c=40, power_w=80, power_limit_w=250,
                throttled=[])
    text = clock_line(snap, "测量中")
    assert text.startswith("测量中：")
    assert "SM 1380/1380 MHz (100%)" in text
    assert "降频位：无" in text


def test_clock_warnings_flag_drift_and_low_clock():
    hi = dict(available=True, clock_pct=100.0, power_w=80, power_limit_w=250, temp_c=40)
    lo = dict(available=True, clock_pct=40.0, power_w=240, power_limit_w=250, temp_c=90)
    assert clock_warnings([hi, hi]) == []
    # 时钟跳变只有在延迟也乘散时才算真信号
    assert not any("漂移" in w for w in clock_warnings([hi, lo], rsd_pct=0.2))
    warns = " ".join(clock_warnings([hi, lo], rsd_pct=3.0))
    assert "漂移" in warns and "满频" in warns and "功耗墙" in warns and "温度墙" in warns


# --- 报表：过滤 / 去重 / A/B ---
def _bench_json(**kw) -> dict:
    base = dict(kind="bench", preset="v100_sm70", model="z-image-turbo", size=1024, steps=9,
                te_ms=100.0, total_ms=40000.0, end_to_end_ms=40100.0, vae_ms=900.0,
                peak_gib=14.1, peak_reserved_gib=15.0,
                latency=dict(n=3, ms_per_fwd=dict(n=3, median=4500.0, min=4400.0,
                                                  max=4600.0, rsd_pct=1.5),
                             end_to_end_ms=dict(n=3, median=40100.0),
                             vae_ms=dict(n=3, median=900.0),
                             peak_gib=dict(n=3, max=14.1)),
                gpu_during=dict(available=True, sm_clock_mhz=1380, clock_pct=100.0,
                                throttled=[]))
    base.update(kw)
    return base


def test_latency_prefers_median_over_single_run():
    row = _bench_json()
    assert latency_value(row, "ms_per_fwd") == 4500.0
    assert measurement_count(row) == 3
    legacy = dict(kind="validate", ms_per_fwd=5000.0, total_ms=45000.0, size=512, steps=2)
    assert latency_value(legacy, "ms_per_fwd") == 5000.0
    assert measurement_count(legacy) == 1


def test_load_jsons_deduplicates_by_filename(tmp_path):
    (tmp_path / "val_a.json").write_text(json.dumps(dict(kind="validate", size=512,
                                                         total_ms=1.0)))
    rows = load_jsons(tmp_path, "*.json") + load_jsons(tmp_path, "*.json")
    assert len(rows) == 2                      # 每次调用各自的集合
    assert len({r["file"] for r in rows}) == 1


def test_filter_kind_separates_bench_from_legacy():
    rows = [dict(kind="bench", total_ms=1.0, size=512),
            dict(kind="profile", fwd_clean_ms=1.0, size=512),
            dict(mode="bf16", total_ms=2.0, size=512)]
    assert [r.get("kind") for r in filter_kind(rows, {"bench"})] == ["bench"]
    assert len(filter_kind(rows, {"bench"}, legacy=True)) == 2


def test_bench_table_marks_n_and_never_duplicates_rows(tmp_path):
    (tmp_path / "bench_a.json").write_text(json.dumps(_bench_json()))
    (tmp_path / "bench_b.json").write_text(json.dumps(_bench_json(preset="noop")))
    (tmp_path / "suite_old.json").write_text(json.dumps(dict(size=1024, fwd_clean_ms=1.0)))
    rows = report_cli.collect_bench_rows(tmp_path)
    table = bench_table(rows)
    # 每个结果只出现一次（早期 bug：val_*.json 被两个 pattern 各加载一遍，整行打印两遍）
    assert table.count("z-image-turbo") == 2
    assert "4500" in table
    assert "1.5" in table                     # rsd 列
    assert "legacy" not in table


def test_collect_bench_rows_excludes_profile_artifacts(tmp_path):
    (tmp_path / "profile_x.json").write_text(json.dumps(dict(kind="profile", size=1024,
                                                             fwd_clean_ms=4500.0)))
    (tmp_path / "bench_x.json").write_text(json.dumps(_bench_json()))
    (tmp_path / "val_y.json").write_text(json.dumps(dict(mode="bf16", size=512, total_ms=1.0)))
    rows = report_cli.collect_bench_rows(tmp_path)
    kinds = sorted(r.get("kind") or "legacy" for r in rows)
    assert kinds == ["bench", "legacy"]


def test_compare_table_computes_speedup_and_keeps_one_row_per_preset():
    base = _bench_json(preset="noop",
                       latency=dict(n=3, ms_per_fwd=dict(n=3, median=6000.0, min=5900.0,
                                                         max=6100.0, rsd_pct=1.0)))
    opt = _bench_json(preset="v100_sm70")
    dup = _bench_json(preset="v100_sm70", latency=dict(n=1, ms_per_fwd=dict(n=1, median=1.0)))
    table = compare_table([base, opt, dup])
    assert "1.33×" in table
    assert table.count("←基准") == 1
    assert "v100_sm70       4500" in table      # 保留了 n=3 的那条，不是 n=1 的 1 ms
    assert table.count("\n") == 3               # 表头 + 2 行 + 说明


# --- generate 的预热/重复 ---
class FakeAdapter(ModelAdapter):
    name = "fake"
    native_dtype = torch.bfloat16
    default_size = 16
    default_steps = 2

    def __init__(self) -> None:
        self.calls: list[int] = []

    def load(self, **kw):  # pragma: no cover - 测试不走加载
        raise NotImplementedError

    def denoiser(self, pipe=None):
        return torch.nn.Linear(1, 1)

    def decoder(self, pipe=None):
        return None

    def encode(self, pipe, prompt, device="cuda", image=None):
        return GenerationConditions(prompt=prompt)

    def run(self, pipe, conditions, *, size, steps, seed=0, output_type="pil", callback=None,
            width=None, height=None, guidance_scale=None, num_images=1):
        self.calls.append(steps)
        for step in range(steps):
            time.sleep(0.001)
            if callback is not None:
                callback(pipe=None, step=step, timestep=step, kwargs={})
        return [Image.new("RGB", (size, size), (10, 20, 30))]


def test_generate_separates_warmup_from_measurement(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    adapter = FakeAdapter()
    res = generate(object(), adapter, prompt="x", conditions=GenerationConditions(prompt="x"),
                   size=16, steps=2, runs=2, warmup=1, save=False, verbose=False)
    assert len(adapter.calls) == 3                 # 1 预热 + 2 测量
    assert len(res.timings) == 2
    assert res.stats["n"] == 2
    assert res.meta["warmup"] == 1 and res.meta["runs_measured"] == 2
    as_dict = res.to_dict()
    assert as_dict["latency"]["n"] == 2
    assert as_dict["per_step_ms"] and len(as_dict["per_step_ms"]) == 2
    assert as_dict["end_to_end_ms"] == pytest.approx(as_dict["total_ms"], abs=1e-6)


def test_generate_survives_broken_on_run_hook(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)

    def boom(*_a):
        raise RuntimeError("hook failed")

    res = generate(object(), FakeAdapter(), prompt="x",
                   conditions=GenerationConditions(prompt="x"), size=16, steps=1,
                   runs=1, save=False, verbose=False, on_run=boom)
    assert res.stats["n"] == 1


# --- CLI 参数 ---
def _bench_args(argv):
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    bench_cli.add_parser(sub, "bench")
    return ap.parse_args(argv)


def test_bench_defaults_require_repeats_and_warmup():
    args = _bench_args(["bench"])
    assert args.warmup == 1 and args.repeats == 3 and args.runs is None
    assert args.compare is None and args.assert_min_speedup is None


def test_bench_legacy_runs_alias():
    args = _bench_args(["bench", "--runs", "5", "--compare", "noop", "v100_sm70"])
    assert args.runs == 5
    assert args.compare == ["noop", "v100_sm70"]


def test_bench_lines_flags_low_sample_count():
    payload = _bench_json(latency=dict(n=1, ms_per_fwd=dict(n=1, median=4500.0, rsd_pct=0.0),
                                       end_to_end_ms=dict(n=1, median=40100.0),
                                       vae_ms=dict(n=1, median=900.0),
                                       peak_gib=dict(n=1, max=14.1)))
    text = "\n".join(bench_cli.bench_lines(payload, warmup=1, repeats=1, load_s=8.0))
    assert "n < 3" in text
    assert "warmup 1 + repeats 1" in text


def test_quality_checks_fail_on_nan_image():
    assert bench_cli.quality_checks(dict(img_nan=False)) == []
    bad = bench_cli.quality_checks(dict(img_nan=True))
    assert bad and bad[0]["name"] == "image_finite" and bad[0]["ok"] is False


def test_compare_table_handles_zero_latency_without_crashing():
    base = _bench_json(preset="noop")
    zero = _bench_json(preset="broken", latency=dict(n=1, ms_per_fwd=dict(n=1, median=0.0)))
    table = compare_table([base, zero])
    assert "n/a" in table


def test_bench_gpu_samples_default_only_samples_first_and_last(monkeypatch, tmp_path):
    """默认 --gpu-samples 0 只在测量轮首尾各采一次，不应每轮都采。"""
    from types import SimpleNamespace

    from volta_t2iopt.capability import Capability
    from volta_t2iopt.config import OptimizerConfig

    adapter = FakeAdapter()
    sess = SimpleNamespace(
        adapter=adapter,
        capability=Capability("fake", 70, 32, "2.8.0"),
        config=OptimizerConfig(preset="noop", device="cpu"),
        reports=[],
        summary=lambda: "ok",
    )
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(bench_cli, "load_optimized", lambda *a, **k: (object(), sess))
    monkeypatch.setattr(bench_cli, "env_snapshot", lambda: {"torch": "2.8.0"})

    snap_calls = 0

    def fake_snap():
        nonlocal snap_calls
        snap_calls += 1
        return {"available": True, "sm_clock_mhz": 1380, "sm_clock_max_mhz": 1380,
                "clock_pct": 100.0, "throttled": []}

    import sys

    monkeypatch.setattr(bench_cli, "gpu_snapshot", fake_snap)
    monkeypatch.setattr(sys.modules["volta_t2iopt.runtime.generate"], "prepare_conditions",
                        lambda *a, **k: GenerationConditions(prompt="x"))

    args = _bench_args(["bench", "--warmup", "1", "--repeats", "4", "--out", str(tmp_path),
                        "--quiet"])
    rc = bench_cli.run(args)
    assert rc == 0
    # 1 次 gpu_before + 首轮(0) + 末轮(3) = 3 次（不是 1 + 4 = 5 次）
    assert snap_calls == 3


def test_bench_compare_forwards_flags_and_skips_baseline_for_max_ms(monkeypatch, tmp_path):
    seen_cmds: list[list[str]] = []

    def fake_run(cmd, check=False):
        seen_cmds.append(cmd)
        preset = cmd[cmd.index("--preset") + 1]
        out = cmd[cmd.index("--out") + 1]
        ms = 20000.0 if preset == "noop" else 4000.0
        jf = tmp_path / f"bench_z-image-turbo_{preset}_1024_9step.json"
        jf.write_text(json.dumps(_bench_json(
            preset=preset,
            latency=dict(n=3, ms_per_fwd=dict(n=3, median=ms, min=ms, max=ms, rsd_pct=0.0)),
        )))
        assert out == str(tmp_path)
        return type("R", (), {"returncode": 0})()

    monkeypatch.setattr(bench_cli.subprocess, "run", fake_run)
    args = _bench_args(["bench", "--compare", "noop", "v100_sm70", "--out", str(tmp_path),
                        "--gpu-samples", "2", "--measure",
                        "--assert-max-ms-per-fwd", "5000"])
    rc = bench_cli.run(args)
    assert rc == 0
    assert len(seen_cmds) == 2
    for cmd in seen_cmds:
        assert "--measure" in cmd
        assert "--gpu-samples" in cmd and "2" in cmd


def test_cache_cli_converts_dtype_for_weights_and_embeds(monkeypatch, tmp_path):
    from volta_t2iopt.cli import cache as cache_cli

    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    cache_cli.add_parser(sub, "cache")
    args = ap.parse_args(["cache", "all", "--dtype", "float16"])

    got: dict[str, object] = {}
    dummy_file = tmp_path / "embeds.pt"
    dummy_file.write_bytes(b"0")

    monkeypatch.setattr(cache_cli, "build_weight_cache",
                        lambda adapter, src=None, force=False, dtype=None: (
                            got.setdefault("weights", dtype), tmp_path)[1])
    monkeypatch.setattr(cache_cli, "build_prompt_embeds",
                        lambda adapter, dtype=None, force=False: (
                            got.setdefault("embeds", dtype), dummy_file)[1])

    rc = cache_cli.run(args)
    assert rc == 0
    assert got["weights"] is torch.float16
    assert got["embeds"] is torch.float16


def test_generate_synchronizes_cuda_before_reading_events(monkeypatch):
    events: list[str] = []

    class FakeEvent:
        def __init__(self, enable_timing=False):
            pass

        def record(self):
            events.append("record")

        def elapsed_time(self, other):
            events.append("elapsed")
            return 1.0

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "Event", FakeEvent)
    monkeypatch.setattr(torch.cuda, "reset_peak_memory_stats", lambda: None)
    monkeypatch.setattr(torch.cuda, "max_memory_allocated", lambda: 0)
    monkeypatch.setattr(torch.cuda, "max_memory_reserved", lambda: 0)
    monkeypatch.setattr(torch.cuda, "synchronize", lambda: events.append("sync"))

    generate(object(), FakeAdapter(), prompt="x",
             conditions=GenerationConditions(prompt="x"),
             size=16, steps=1, runs=1, warmup=0, save=False, verbose=False)
    assert "sync" in events and "elapsed" in events
    assert events.index("sync") < events.index("elapsed")


def test_gemm_microbench_fp32_acc_flag_polarity(monkeypatch, capsys):
    from volta_t2iopt.benchmarks import gemm as gemm_bench

    recorded_flags: list[tuple[str, bool]] = []

    monkeypatch.setattr(gemm_bench, "SHAPES", [("s0", 4, 4, 4), ("s1", 4, 4, 4), ("s2", 4, 4, 4)])
    monkeypatch.setattr(gemm_bench, "clocks", lambda: "n/a")
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda _i=0: "fake-gpu")
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)

    orig_randn = torch.randn
    monkeypatch.setattr(torch, "randn", lambda *a, **k: orig_randn(*a, **{**k, "device": "cpu"}))

    # 让 3 个形状返回不同时间，校验 base 取中位数而非最小值
    ms_iter = iter([10.0, 2.0, 1.0, 1.0] * 3)
    labels = ["fp16 +fp32acc", "fp16 -fp32acc", "bf16", "fp32"]
    idx = 0

    def fake_bench(fn, reps):
        nonlocal idx
        lbl = labels[idx % 4]
        idx += 1
        if lbl.startswith("fp16"):
            recorded_flags.append((lbl, torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction))
        return next(ms_iter)

    monkeypatch.setattr(gemm_bench, "bench", fake_bench)
    rc = gemm_bench.main(["--reps", "1"])
    assert rc == 0
    # +fp32acc 必须对应 allow_fp16_reduced_precision_reduction=False，-fp32acc 对应 True
    for lbl, flag in recorded_flags:
        if lbl == "fp16 +fp32acc":
            assert flag is False
        elif lbl == "fp16 -fp32acc":
            assert flag is True
    out = capsys.readouterr().out
    assert "fp16 +fp32acc" in out and "× 1.00" in out


def test_linear_stats_remove_unhooks_all_modules():
    from volta_t2iopt.analysis.layer_stats import LinearStats

    model = torch.nn.Sequential(torch.nn.Linear(8, 4), torch.nn.Linear(4, 2))
    stats = LinearStats()
    assert stats.attach(model) == 2
    assert len(model[0]._forward_hooks) == 1 and len(model[0]._forward_pre_hooks) == 1
    model(torch.randn(2, 8))
    assert len(stats.rows) == 2
    stats.remove()
    assert len(model[0]._forward_hooks) == 0 and len(model[0]._forward_pre_hooks) == 0
    assert len(model[1]._forward_hooks) == 0 and len(model[1]._forward_pre_hooks) == 0


def test_profile_run_restores_forward_and_hooks_on_error(monkeypatch, tmp_path):
    from volta_t2iopt.analysis.profiler import profile_run

    denoiser = torch.nn.Sequential(torch.nn.Linear(4, 4))
    orig_fwd = denoiser.forward

    class FailingAdapter(FakeAdapter):
        def denoiser(self, pipe=None):
            return denoiser

        def run(self, *a, **k):
            raise RuntimeError("oom")

    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr("volta_t2iopt.analysis.profiler.prepare_conditions",
                        lambda *a, **k: GenerationConditions(prompt="x"))

    with pytest.raises(RuntimeError, match="oom"):
        profile_run(object(), FailingAdapter(), out_dir=tmp_path, tag="./foo/bar.toml",
                    verbose=False)
    assert denoiser.forward == orig_fwd
    assert len(denoiser[0]._forward_hooks) == 0


def test_gpu_snapshot_respects_cuda_visible_devices(monkeypatch):
    seen: list[list[str]] = []

    def fake_smi(args, timeout=5.0):
        seen.append(args)
        return None

    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "2,3")
    monkeypatch.setattr(env_mod, "_smi", fake_smi)
    env_mod.gpu_snapshot()
    env_mod.gpu_snapshot("cuda:1")
    assert "--id=2" in seen[0]
    assert "--id=3" in seen[1]


def test_prepare_conditions_uses_adapter_native_dtype(monkeypatch):
    from volta_t2iopt.models.sdxl import SDXLAdapter
    from volta_t2iopt.runtime import cache as cache_mod

    seen: list[torch.dtype] = []

    def fake_load(adapter, prompt, *, dtype=None, device="cuda"):
        seen.append(dtype)
        return GenerationConditions(prompt=prompt)

    monkeypatch.setattr(cache_mod, "load_conditions", fake_load)
    cache_mod.prepare_conditions(object(), SDXLAdapter(), "portrait", device="cpu")
    assert seen == [torch.float16]


def test_cache_root_defaults_to_user_home(monkeypatch):
    from pathlib import Path
    from volta_t2iopt.paths import CACHE_ENV, cache_root

    monkeypatch.delenv(CACHE_ENV, raising=False)
    assert cache_root() == Path.home() / "models"


def test_compare_markdown_table_renders_speedups_and_vram():
    from volta_t2iopt.analysis.report import compare_markdown_table

    base = _bench_json(
        preset="noop",
        latency=dict(
            n=3,
            ms_per_fwd=dict(n=3, median=24000.0, min=23900.0, max=24100.0, rsd_pct=0.3),
            end_to_end_ms=dict(n=3, median=220000.0),
            vae_ms=dict(n=3, median=5200.0),
            peak_gib=dict(n=3, max=16.5),
            peak_reserved_gib=dict(n=3, max=19.2),
        ),
    )
    opt = _bench_json(
        preset="v100_sm70",
        latency=dict(
            n=3,
            ms_per_fwd=dict(n=3, median=4500.0, min=4490.0, max=4510.0, rsd_pct=0.2),
            end_to_end_ms=dict(n=3, median=42000.0),
            vae_ms=dict(n=3, median=890.0),
            peak_gib=dict(n=3, max=14.1),
            peak_reserved_gib=dict(n=3, max=17.5),
        ),
    )
    md = compare_markdown_table([base, opt], baseline="noop")
    assert "| Preset |" in md
    assert "`noop` (baseline)" in md
    assert "5.33×" in md
    assert "5.24×" in md
    assert "14.10 / 17.50" in md


def test_bench_compare_supports_multiple_sizes_and_markdown(monkeypatch, tmp_path, capsys):
    def fake_run(cmd, check=False):
        preset = cmd[cmd.index("--preset") + 1]
        size = int(cmd[cmd.index("--size") + 1])
        ms = 10000.0 if preset == "noop" else 2000.0
        jf = tmp_path / f"bench_z-image-turbo_{preset}_{size}_9step.json"
        jf.write_text(json.dumps(_bench_json(
            preset=preset, size=size,
            latency=dict(n=3, ms_per_fwd=dict(n=3, median=ms, min=ms, max=ms, rsd_pct=0.1),
                         end_to_end_ms=dict(n=3, median=ms * 9),
                         vae_ms=dict(n=3, median=500.0),
                         peak_gib=dict(n=3, max=14.0)),
        )))
        return type("R", (), {"returncode": 0})()

    monkeypatch.setattr(bench_cli.subprocess, "run", fake_run)
    args = _bench_args(["bench", "--compare", "noop", "v100_sm70",
                        "--sizes", "512", "1024", "--out", str(tmp_path), "--markdown"])
    rc = bench_cli.run(args)
    assert rc == 0
    assert (tmp_path / "compare_z-image-turbo_512_9step.json").exists()
    assert (tmp_path / "compare_z-image-turbo_1024_9step.json").exists()
    out = capsys.readouterr().out
    assert "512px / 9 step" in out and "1024px / 9 step" in out
    assert "| Preset |" in out


# --- 多步数测算 / 断点续跑 / dry-run / 绘图 ---
def test_bench_steps_list_and_invalid_values(tmp_path, capsys):
    args = _bench_args([
        "bench", "--compare", "noop", "v100_sm70",
        "--steps-list", "9", "36", "72", "144", "200",
        "--skip-existing", "--dry-run",
    ])
    assert args.steps_list == [9, 36, 72, 144, 200]
    assert args.skip_existing is True
    assert args.dry_run is True

    bad = _bench_args(["bench", "--steps-list", "9", "0", "--out", str(tmp_path)])
    assert bench_cli.run(bad) == 2
    assert "正整数" in capsys.readouterr().out


def test_bench_compare_multi_steps_runs_and_summarizes(monkeypatch, tmp_path, capsys):
    seen_cmds: list[list[str]] = []

    def fake_run(cmd, check=False):
        seen_cmds.append(cmd)
        preset = cmd[cmd.index("--preset") + 1]
        size = int(cmd[cmd.index("--size") + 1])
        steps = int(cmd[cmd.index("--steps") + 1])
        ms = 20000.0 if preset == "noop" else 4000.0
        jf = tmp_path / f"bench_z-image-turbo_{preset}_{size}_{steps}step_steps.json"
        jf.write_text(json.dumps(_bench_json(
            preset=preset, size=size, steps=steps,
            latency=dict(n=3,
                         ms_per_fwd=dict(n=3, median=ms, min=ms, max=ms, rsd_pct=0.1),
                         denoise_ms=dict(n=3, median=ms * steps),
                         end_to_end_ms=dict(n=3, median=ms * steps + 900.0),
                         vae_ms=dict(n=3, median=900.0),
                         peak_gib=dict(n=3, max=14.1),
                         peak_reserved_gib=dict(n=3, max=17.5)),
        )))
        return type("R", (), {"returncode": 0})()

    monkeypatch.setattr(bench_cli.subprocess, "run", fake_run)
    args = _bench_args([
        "bench", "--compare", "noop", "v100_sm70",
        "--size", "1024", "--steps-list", "9", "36", "72", "144", "200",
        "--tag", "steps", "--out", str(tmp_path), "--markdown",
    ])
    rc = bench_cli.run(args)
    assert rc == 0
    assert len(seen_cmds) == 10
    for s in (9, 36, 72, 144, 200):
        assert (tmp_path / f"compare_z-image-turbo_1024_{s}step_steps.json").exists()
    summary_file = tmp_path / "compare_steps_z-image-turbo_1024_steps.json"
    assert summary_file.exists()
    summary = json.loads(summary_file.read_text())
    assert summary["kind"] == "compare_steps"
    assert summary["steps_list"] == [9, 36, 72, 144, 200]
    assert len(summary["rows"]) == 10
    out = capsys.readouterr().out
    assert "多步数汇总 (9,36,72,144,200 step)" in out
    assert "| Steps | Preset |" in out


def test_bench_single_preset_multi_steps_sweep(monkeypatch, tmp_path, capsys):
    seen_steps: list[int] = []

    def fake_run(cmd, check=False):
        steps = int(cmd[cmd.index("--steps") + 1])
        seen_steps.append(steps)
        jf = tmp_path / f"bench_z-image-turbo_v100_sm70_1024_{steps}step.json"
        jf.write_text(json.dumps(_bench_json(
            preset="v100_sm70", size=1024, steps=steps,
            latency=dict(n=3,
                         ms_per_fwd=dict(n=3, median=4500.0, min=4490.0, max=4510.0, rsd_pct=0.2),
                         denoise_ms=dict(n=3, median=4500.0 * steps),
                         end_to_end_ms=dict(n=3, median=4500.0 * steps + 900.0),
                         vae_ms=dict(n=3, median=900.0),
                         peak_gib=dict(n=3, max=14.1)),
        )))
        return type("R", (), {"returncode": 0})()

    monkeypatch.setattr(bench_cli.subprocess, "run", fake_run)
    args = _bench_args([
        "bench", "--preset", "v100_sm70", "--size", "1024",
        "--steps-list", "9", "36", "72", "144", "200",
        "--out", str(tmp_path), "--markdown",
    ])
    rc = bench_cli.run(args)
    assert rc == 0
    assert seen_steps == [9, 36, 72, 144, 200]
    summary_file = tmp_path / "bench_steps_z-image-turbo_v100_sm70_1024.json"
    assert summary_file.exists()
    summary = json.loads(summary_file.read_text())
    assert summary["kind"] == "bench_steps"
    assert len(summary["rows"]) == 5
    out = capsys.readouterr().out
    assert "| Steps | Preset |" in out


def test_bench_skip_existing_reuses_valid_and_reruns_invalid(monkeypatch, tmp_path):
    # 9step: 有效缓存 (n=3, img_nan=False) -> 应跳过
    (tmp_path / "bench_z-image-turbo_v100_sm70_1024_9step.json").write_text(
        json.dumps(_bench_json(preset="v100_sm70", size=1024, steps=9, img_nan=False))
    )
    # 36step: repeats 不足 (n=1 < 3) -> 应重跑
    (tmp_path / "bench_z-image-turbo_v100_sm70_1024_36step.json").write_text(
        json.dumps(_bench_json(preset="v100_sm70", size=1024, steps=36,
                               latency=dict(n=1, ms_per_fwd=dict(n=1, median=4500.0))))
    )
    # 72step: img_nan=True -> 应重跑
    (tmp_path / "bench_z-image-turbo_v100_sm70_1024_72step.json").write_text(
        json.dumps(_bench_json(preset="v100_sm70", size=1024, steps=72, img_nan=True))
    )

    rerun_steps: list[int] = []

    def fake_run(cmd, check=False):
        steps = int(cmd[cmd.index("--steps") + 1])
        rerun_steps.append(steps)
        jf = tmp_path / f"bench_z-image-turbo_v100_sm70_1024_{steps}step.json"
        jf.write_text(json.dumps(_bench_json(preset="v100_sm70", size=1024, steps=steps, img_nan=False)))
        return type("R", (), {"returncode": 0})()

    monkeypatch.setattr(bench_cli.subprocess, "run", fake_run)
    args = _bench_args([
        "bench", "--preset", "v100_sm70", "--size", "1024",
        "--steps-list", "9", "36", "72", "--repeats", "3",
        "--skip-existing", "--out", str(tmp_path),
    ])
    rc = bench_cli.run(args)
    assert rc == 0
    assert rerun_steps == [36, 72]


def test_bench_dry_run_skips_model_load_and_subprocess(monkeypatch, tmp_path, capsys):
    def fail(*_a, **_k):
        raise AssertionError("dry-run 不应加载模型或启动子进程")

    monkeypatch.setattr(bench_cli, "load_optimized", fail)
    monkeypatch.setattr(bench_cli.subprocess, "run", fail)

    rc_single = bench_cli.run(_bench_args(["bench", "--preset", "v100_sm70", "--dry-run"]))
    rc_compare = bench_cli.run(_bench_args([
        "bench", "--compare", "noop", "v100_sm70",
        "--steps-list", "9", "36", "72", "144", "200", "--out", str(tmp_path), "--dry-run",
    ]))
    assert rc_single == 0 and rc_compare == 0
    out = capsys.readouterr().out
    assert "[dry-run]" in out
    assert out.count("--steps 200") == 2


def test_steps_compare_tables_and_report_by_steps(tmp_path, capsys):
    from volta_t2iopt.analysis.report import steps_compare_markdown_table, steps_compare_table

    rows = []
    for steps in (200, 9, 36):  # 故意乱序输入，校验按步数升序
        rows.append(_bench_json(
            preset="noop", size=1024, steps=steps,
            latency=dict(n=3, ms_per_fwd=dict(n=3, median=20000.0, min=19900.0, max=20100.0, rsd_pct=0.2),
                         denoise_ms=dict(n=3, median=20000.0 * steps),
                         end_to_end_ms=dict(n=3, median=20000.0 * steps + 5000.0),
                         vae_ms=dict(n=3, median=5000.0), peak_gib=dict(n=3, max=17.6)),
        ))
        rows.append(_bench_json(
            preset="v100_sm70", size=1024, steps=steps,
            latency=dict(n=3, ms_per_fwd=dict(n=3, median=4000.0, min=3990.0, max=4010.0, rsd_pct=0.1),
                         denoise_ms=dict(n=3, median=4000.0 * steps),
                         end_to_end_ms=dict(n=3, median=4000.0 * steps + 900.0),
                         vae_ms=dict(n=3, median=900.0), peak_gib=dict(n=3, max=14.1),
                         peak_reserved_gib=dict(n=3, max=17.5)),
        ))

    txt = steps_compare_table(rows, baseline="noop")
    md = steps_compare_markdown_table(rows, baseline="noop")
    assert txt.index("    9 ") < txt.index("   36 ") < txt.index("  200 ")
    assert "5.00×" in txt
    assert "| 9 | `noop` (baseline) |" in md
    assert "| 200 | `v100_sm70` |" in md

    # 汇总 JSON（compare_steps / bench_steps）不应混入 collect_bench_rows
    for i, r in enumerate(rows):
        (tmp_path / f"bench_{i}.json").write_text(json.dumps(r))
    (tmp_path / "compare_steps_z-image-turbo_1024.json").write_text(
        json.dumps(dict(kind="compare_steps", size=1024, total_ms=1.0, rows=rows))
    )
    (tmp_path / "bench_steps_z-image-turbo_v100_sm70_1024.json").write_text(
        json.dumps(dict(kind="bench_steps", size=1024, total_ms=1.0, rows=rows))
    )
    collected = report_cli.collect_bench_rows(tmp_path)
    assert len(collected) == 6

    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    report_cli.add_parser(sub, "report")
    r_args = ap.parse_args(["report", "--dir", str(tmp_path), "--what", "bench",
                            "--by-steps", "--markdown", "--baseline-preset", "noop"])
    assert report_cli.run(r_args) == 0
    out = capsys.readouterr().out
    assert "多步数汇总  z-image-turbo | 1024px" in out
    assert "| Steps | Preset |" in out


def test_plot_steps_scaling_generates_png(tmp_path):
    pytest.importorskip("matplotlib")
    from volta_t2iopt.analysis.plot import plot_steps_scaling

    rows = []
    for steps in (9, 36, 72, 144, 200):
        for preset, ms, alloc, resv in (
            ("noop", 24000.0, 17.6, 27.3),
            ("v100_sm70", 4600.0, 14.1, 17.5),
        ):
            rows.append(_bench_json(
                preset=preset, size=1024, steps=steps,
                latency=dict(n=3,
                             ms_per_fwd=dict(n=3, median=ms, min=ms, max=ms, rsd_pct=0.1),
                             denoise_ms=dict(n=3, median=ms * steps),
                             end_to_end_ms=dict(n=3, median=ms * steps + 900.0),
                             vae_ms=dict(n=3, median=900.0),
                             peak_gib=dict(n=3, max=alloc),
                             peak_reserved_gib=dict(n=3, max=resv)),
            ))
    (tmp_path / "compare_steps_z-image-turbo_1024_steps.json").write_text(
        json.dumps(dict(kind="compare_steps", size=1024, rows=rows))
    )
    out_png = tmp_path / "steps_scaling.png"
    res = plot_steps_scaling(tmp_path, out_png, steps_list=(9, 36, 72, 144, 200), tag="steps")
    assert res == out_png
    assert out_png.exists() and out_png.stat().st_size > 1024
