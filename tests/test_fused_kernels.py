"""融合点算子（Triton）的数值契约与降级行为。

两条要钉住的约定：

1. **无 CUDA / 无 Triton 时必须逐位退回 PyTorch 实现**（本库的 118 个测试都跑在 CPU 上，
   融合 kernel 不能成为"必须上卡才能开发"的前提）。
2. **融合路径的语义与 PyTorch 路径等价**：`(x·2^-k)→fp16` 是精确的 2 的幂移位，
   `(o·2^k+bias)→bf16` 是单次舍入，RMSNorm 比 diffusers 版少一次舍入（更准，不是更糙）。
"""

from __future__ import annotations

import pytest
import torch

from volta_t2iopt.runtime import kernels


@pytest.fixture(autouse=True)
def _reset_fast_flag():
    yield
    kernels.set_fast(False)


def _rel(a: torch.Tensor, b: torch.Tensor) -> float:
    return (a.float() - b.float()).norm().item() / b.float().norm().item()


def test_fast_path_requires_cuda_tensor_and_triton():
    """即使把开关打开（本机有 CUDA），CPU 张量也必须走回退路径。"""
    kernels.set_fast(True)
    x = torch.randn(64, 32, dtype=torch.bfloat16)
    assert kernels.fast_ok(x) is False
    assert kernels.amax_abs(x).item() == pytest.approx(x.abs().amax().item())
    if not kernels.available():          # 纯 CPU 机器上开关自己就该关掉
        assert kernels.fast_enabled() is False


def test_amax_matches_reference():
    x = (torch.randn(128, 64, dtype=torch.bfloat16) * 1e3)
    assert kernels.amax_abs(x).item() == pytest.approx(x.abs().amax().item())


def test_cast_scale_is_exact_power_of_two_shift():
    x = (torch.randn(256, 128, dtype=torch.bfloat16) * 1e4)   # 超 fp16 上限
    k = torch.tensor(4.0)
    got = kernels.cast_scale_f16(x, k)                        # CPU → 退回 PyTorch 实现
    ref = (x * torch.exp2(-k).to(torch.bfloat16)).to(torch.float16)
    assert torch.equal(got, ref)
    assert torch.isfinite(got).all()


def test_unscale_cast_adds_bias_in_fp32():
    o = (torch.randn(64, 32, dtype=torch.float16) * 1e3)
    bias = (torch.randn(32, dtype=torch.bfloat16) * 0.5)
    k = torch.tensor(3.0)
    got = kernels.unscale_cast(o, k, bias, dtype=torch.bfloat16)
    ref = (o.float() * 8.0 + bias.float()).to(torch.bfloat16)
    assert got.dtype is torch.bfloat16
    assert torch.equal(got, ref)


def test_unscale_cast_honours_requested_dtype():
    """输出 dtype 必须跟输入一致，不能从 bias 推断（bias 恒是 bf16）。

    这是 `t_embedder` 分叉的根因：它的输入是 fp16（因为 `HybridLinear.weight` 是 fp16，
    diffusers 用 `weight.dtype` 决定 cast），若这里返回 bf16，端到端出图就变了。
    """
    for dt in (torch.float16, torch.bfloat16, torch.float32):
        o = torch.randn(32, 16, dtype=torch.float16) * 100
        bias = torch.randn(16, dtype=torch.bfloat16)
        got = kernels.unscale_cast(o, torch.tensor(1.0), bias, dtype=dt)
        assert got.dtype is dt


def test_rmsnorm_is_bit_identical_to_diffusers():
    """融合 RMSNorm 必须**逐位**等于 diffusers 原实现。

    这条是硬契约，不是"差不多就行"：第一版把方差也放进 Triton（1.9 → 0.18 ms，11×），
    归约顺序不同导致 var 差 ~1e-7，经 bf16 舍入放大后，同种子出图对 fp32 真值的 SSIM
    从 0.9822 掉到 0.9748 —— 直接把 0.98 的验收门限踩破。所以方差留在 torch 里算。
    """
    from diffusers.models.normalization import RMSNorm

    for shape, dim in (((2, 16, 128), 128), ((3, 40), 40), ((5, 4096), 4096)):
        norm = RMSNorm(dim, eps=1e-5).to(torch.bfloat16)   # 与真实模型一致：weight 是 bf16
        x = (torch.randn(*shape, dtype=torch.bfloat16) * 50)
        ref = norm(x)
        got = kernels.rmsnorm(x, norm.weight, norm.eps, torch.bfloat16)
        assert got.shape == ref.shape and got.dtype is ref.dtype
        assert torch.equal(got, ref), (shape, (got.float() - ref.float()).abs().max().item())


def test_rmsnorm_without_affine():
    x = torch.randn(4, 8, dtype=torch.float32)
    got = kernels.rmsnorm(x, None, 1e-6, torch.float32)
    ref = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + 1e-6)
    assert _rel(got, ref) < 1e-5


def test_fused_pass_reports_why_it_is_skipped_without_kernels(monkeypatch):
    from volta_t2iopt.passes.fused_ops import FusedKernelsPass
    from tests.test_passes import make_ctx

    monkeypatch.setattr(kernels, "available", lambda: False)
    model = torch.nn.Sequential(torch.nn.Linear(8, 4))
    ok, reason = FusedKernelsPass(make_ctx(model, sm=70)).applicable()
    assert not ok
    assert "Triton" in reason or "CUDA" in reason


def test_fused_pass_refuses_on_ampere():
    from volta_t2iopt.passes.fused_ops import FusedKernelsPass
    from tests.test_passes import make_ctx

    model = torch.nn.Sequential(torch.nn.Linear(8, 4))
    ok, reason = FusedKernelsPass(make_ctx(model, sm=80)).applicable()
    assert not ok and "bf16" in reason
