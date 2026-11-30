"""S5 pass：用 Triton 向量化点算子替掉 PyTorch 在 sm_70 上的非向量化慢路径。

## 为什么这是 S2/S3 之后唯一还有肉的一块

`v100_sm70` 的单次 forward（1024²，实测 4570 ms）按**算子**拆开（`scripts/deep_block.py`，
单 block @4160 token × 32 ≈ forward）：

| 段 | ms/block | ms/forward | 说明 |
|---|---|---|---|
| 4 个 GEMM 段（含包装开销） | 92.6 | 2963 | GEMM 本体已是 18~19 TFLOPS（V100 fp16 峰值的 ~70%） |
| attention（cutlass fmha） | 33.2 | 1061 | 已换过内核 |
| **Linear 包装（预缩放 + 两次 dtype 转换）** | **16.2** | **518** | ← 本 pass 打这里 |
| **RMSNorm ×6** | **11.5** | **368** | ← 本 pass 打这里 |
| 其余元素级（adaLN 标量乘、silu-mul、残差） | 4.0 | 128 | 留给下一步 |

根因（实测，`volta_t2iopt/runtime/kernels.py` 头部表格）：PyTorch 在这台卡上
**0 维 CUDA 张量当标量**走通用 broadcast（213 GB/s）、**bf16↔fp16 copy** 走
`unrolled_elementwise_kernel<direct_copy>` 非向量化路径（178 GB/s），
而同样大小的 `x * 2.0`（Python 标量）是 510 GB/s。RMSNorm 则是 6 次 fp32 上采样的往返。

## 做了什么

1. `hybrid_linear` 的预缩放/反缩放改走融合 kernel（`runtime/kernels.py`），
   语义不变（仍是"先乘再转"、fp32 中间量、2 的幂精确移位）。
2. `diffusers.models.normalization.RMSNorm.forward` 换成单趟 fp32 RMSNorm kernel。

**注意**：这一条**不是**"换内核换精度"，两处都是等价或更精确（单次舍入）。

## 明确不走的路（都实测过）

- `torch.compile(mode="default")` 包整个 block：**1.00×（142.8 vs 141.9 ms）**，没有收益。
- 把 0 维 scale 取回 host 当 Python 标量：`.item()` 会同步，把流水线打断，得不偿失。
- 只把反缩放从 fp32 改成 bf16 移位（`o.to(bf16)*2^k` vs `o.float()*2^k → to(bf16)`）：
  **0.536 vs 0.543 ms，打平** —— 真正贵的是那两次非向量化转换，不是精度路径。
"""

from __future__ import annotations

from typing import Any, ClassVar

import torch

from ..runtime import kernels

from .base import Context, Pass, PatchResult, register


def _rmsnorm_forward_factory(orig):
    """生成 RMSNorm.forward 的替身：形状条件不满足时退回原实现。"""

    def forward(self, hidden_states):  # noqa: D401
        weight = self.weight
        if not kernels.fast_ok(hidden_states):
            return orig(self, hidden_states)
        # diffusers 语义：weight 是半精度就按 weight 的 dtype 输出，否则回输入 dtype
        out_dtype = (weight.dtype if weight is not None
                     and weight.dtype in (torch.float16, torch.bfloat16)
                     else hidden_states.dtype)
        return kernels.rmsnorm(hidden_states, weight, self.eps, out_dtype)

    return forward


@register
class FusedKernelsPass(Pass):
    """向量化点算子：Linear 预缩放/反缩放 + RMSNorm。"""

    name: ClassVar[str] = "fused_kernels"

    def __init__(self, ctx: Context) -> None:
        super().__init__(ctx)
        self._cls: Any = None
        self._orig: Any = None

    def applicable(self) -> tuple[bool, str]:
        if not kernels.available():
            return False, "没有 Triton 或没有 CUDA，本 pass 无意义"
        cap = self.ctx.capability
        # 只在"PyTorch 会走非向量化慢路径"的卡上开：Ampere+ 上 bf16 有张量核，
        # 模型根本不会切成 fp16，这条链上的两次转换也就不会出现。
        if cap.bf16_tensorcore and not bool(
                self.ctx.config.pass_config(self.name).get("force", False)):
            return False, f"sm_{cap.sm} 有 bf16 张量核，模型不会走 fp16 转换链，本 pass 无收益"
        return True, ""

    def apply(self) -> PatchResult:
        from diffusers.models.normalization import RMSNorm

        kernels.set_fast(True)
        kernels.reset_stats()
        self._cls = RMSNorm
        self._orig = RMSNorm.forward
        if getattr(self._orig, "_vt2_fused", False):
            return PatchResult(pass_name=self.name, applied=False, reason="已打过补丁（幂等跳过）")
        patched = _rmsnorm_forward_factory(self._orig)
        patched._vt2_fused = True             # type: ignore[attr-defined]
        patched._vt2_orig = self._orig        # type: ignore[attr-defined]
        RMSNorm.forward = patched

        cfg = self.ctx.config.pass_config(self.name)
        return PatchResult(
            pass_name=self.name, applied=True, modules=1,
            details=dict(linear_epilogue=True, rmsnorm=True,
                         triton=str(__import__("triton").__version__),
                         enable_flag=str(cfg.get("enabled", True))),
            notes=["Linear 预缩放/反缩放 + RMSNorm 走融合 kernel（单次向量化往返，fp32 中间量）",
                   "语义不变：仍是先乘再转 fp16、2 的幂精确移位、单次舍入（比原路径更准）",
                   "torch.compile 包 block 实测 1.00×，所以这里是手写 kernel 而不是 compile"],
        )

    def revert(self) -> None:
        kernels.set_fast(False)
        if self._cls is not None and self._orig is not None:
            if getattr(self._cls.forward, "_vt2_fused", False):
                self._cls.forward = self._orig
        self._cls = self._orig = None
