"""质量指标与门限。"""

from __future__ import annotations

import numpy as np
import pytest
import torch

from volta_t2iopt.validate.gate import GateCriteria, check_gate
from volta_t2iopt.validate.metrics import psnr, rel_l2, ssim


def test_ssim_of_identical_images_is_one():
    a = np.random.default_rng(0).random((32, 32, 3), dtype=np.float32)
    assert ssim(a, a) == pytest.approx(1.0, abs=1e-9)


def test_ssim_drops_with_noise():
    rng = np.random.default_rng(1)
    a = rng.random((32, 32, 3), dtype=np.float32)
    b = np.clip(a + rng.normal(0, 0.2, a.shape).astype(np.float32), 0, 1)
    assert 0.0 < ssim(a, b) < 0.99


def test_rel_l2_and_psnr():
    a = np.zeros((4, 4), dtype=np.float32)
    b = np.zeros((4, 4), dtype=np.float32)
    assert rel_l2(a, b) == 0.0
    assert psnr(np.ones((4, 4)), np.ones((4, 4))) > 100


def _fake_result(lat, img, ms_per_fwd=1000.0):
    return dict(latents=torch.as_tensor(lat), image=img,
                timing=dict(ms_per_fwd=ms_per_fwd))


def test_latent_rel_l2_is_advisory_by_default():
    img = np.ones((16, 16, 3), dtype=np.float32)
    base = _fake_result(np.ones((1, 4)), img)
    other = _fake_result(np.full((1, 4), 3.0), img)
    gate = check_gate(base, other)          # 默认不判 relL2
    assert gate.passed
    assert "latent_rel_l2" in gate.metrics
    assert not any(c["name"] == "latent_relL2" for c in gate.checks)
    strict = check_gate(base, other, GateCriteria(max_rel_l2=2e-3))
    assert not strict.passed


def test_gate_pass_and_fail():
    img = np.random.default_rng(2).random((32, 32, 3), dtype=np.float32)
    base = _fake_result(np.ones((1, 4)), img)
    good = _fake_result(np.ones((1, 4)), img)
    gate = check_gate(base, good)
    assert gate.passed, gate.format()

    bad = _fake_result(np.full((1, 4), 9.0), np.zeros_like(img))
    gate = check_gate(base, bad)
    assert not gate.passed
    assert not all(c["ok"] for c in gate.checks)


def test_latency_ratio_is_checked_when_requested():
    img = np.ones((16, 16, 3), dtype=np.float32)
    base = _fake_result(np.ones((1, 2)), img, ms_per_fwd=1000.0)
    slow = _fake_result(np.ones((1, 2)), img, ms_per_fwd=700.0)
    crit = GateCriteria(max_latency_ratio=0.9)
    gate = check_gate(base, slow, crit)
    assert gate.metrics["latency_ratio"] == "0.700×"
    assert gate.passed


def test_check_gate_reads_latency_from_run_result():
    from volta_t2iopt.runtime.generate import RunResult
    from volta_t2iopt.runtime.timing import StageTiming, summarize_runs

    img = np.ones((16, 16, 3), dtype=np.float32)
    t_base = StageTiming(total_ms=2000.0, denoise_ms=2000.0, forwards=2)   # 1000 ms/fwd
    t_cand = StageTiming(total_ms=1200.0, denoise_ms=1200.0, forwards=2)   # 600 ms/fwd
    base = RunResult(image=img, latents=torch.ones(1, 2), timing=t_base)
    cand = RunResult(image=img, latents=torch.ones(1, 2), timing=t_cand)
    gate = check_gate(base, cand, GateCriteria(max_latency_ratio=0.7))
    assert gate.metrics["latency_ratio"] == "0.600×"
    assert gate.passed

    # 有多轮 stats 时优先取中位数
    cand_multi = RunResult(
        image=img, latents=torch.ones(1, 2),
        timing=StageTiming(total_ms=1800.0, denoise_ms=1800.0, forwards=2),
        stats=summarize_runs([t_cand, t_cand, StageTiming(total_ms=1800.0, denoise_ms=1800.0, forwards=2)]),
    )
    gate_multi = check_gate(base, cand_multi, GateCriteria(max_latency_ratio=0.7))
    assert gate_multi.metrics["latency_ratio"] == "0.600×"
    assert gate_multi.passed


def test_compare_files_handles_dotted_stem(tmp_path):
    import json
    from PIL import Image
    from volta_t2iopt.validate.gate import compare_files

    for name in ("val_v1.2", "val_v1.3"):
        Image.new("RGB", (16, 16), (120, 130, 140)).save(tmp_path / f"{name}.png")
        torch.save(torch.ones(1, 4), tmp_path / f"{name}.latent.pt")
        (tmp_path / f"{name}.json").write_text(json.dumps({"ms_per_fwd": 100.0}))

    gate = compare_files(tmp_path / "val_v1.2", tmp_path / "val_v1.3")
    assert gate.passed
    assert "ssim" in gate.metrics and "latent_rel_l2" in gate.metrics
