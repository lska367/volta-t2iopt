"""VAE 显存优化 pass：在 16GB/32GB Volta 显卡上按需启用 VAE slicing / tiling。

高分辨率（>=1024²）或多图 batch 解码时，VAE 中间特征图会瞬间推高峰值显存；
启用 slicing（按 batch 切片解码）与 tiling（空间分块解码）可显著压低峰值 VRAM，
并支持一键 `revert()` 复原。
"""

from __future__ import annotations

from typing import ClassVar

from .base import Context, Pass, PatchResult, register


@register
class VaeMemoryPass(Pass):
    name: ClassVar[str] = "vae_memory"

    def __init__(self, ctx: Context) -> None:
        super().__init__(ctx)
        self._enabled_slicing: bool = False
        self._enabled_tiling: bool = False

    def applicable(self) -> tuple[bool, str]:
        vae = self.ctx.decoder
        if vae is None:
            return False, "这个 pipeline 没有 decoder（VAE）组件"
        cfg = self.ctx.config.pass_config(self.name)
        want_slicing = bool(cfg.get("slicing", True))
        want_tiling = bool(cfg.get("tiling", False))
        if not want_slicing and not want_tiling:
            return False, "slicing 与 tiling 均未开启"
        has_any = ((want_slicing and hasattr(vae, "enable_slicing"))
                   or (want_tiling and hasattr(vae, "enable_tiling")))
        if not has_any:
            return False, "当前 VAE 不支持 enable_slicing / enable_tiling 接口"
        return True, ""

    def apply(self) -> PatchResult:
        vae = self.ctx.decoder
        cfg = self.ctx.config.pass_config(self.name)
        want_slicing = bool(cfg.get("slicing", True))
        want_tiling = bool(cfg.get("tiling", False))

        actions: list[str] = []
        if want_slicing and hasattr(vae, "enable_slicing"):
            if not getattr(vae, "use_slicing", False):
                vae.enable_slicing()
                self._enabled_slicing = True
            actions.append("slicing")
        if want_tiling and hasattr(vae, "enable_tiling"):
            if not getattr(vae, "use_tiling", False):
                vae.enable_tiling()
                self._enabled_tiling = True
            actions.append("tiling")

        return PatchResult(
            pass_name=self.name,
            applied=bool(actions),
            modules=len(actions),
            reason="" if actions else "无可用的 VAE 显存优化开关",
            details=dict(slicing="slicing" in actions, tiling="tiling" in actions),
            notes=[f"已启用 VAE {', '.join(actions)}（降低高分辨率 / 多图解码峰值显存）"]
            if actions else [],
        )

    def revert(self) -> None:
        vae = self.ctx.decoder
        if vae is None:
            return
        if self._enabled_slicing and hasattr(vae, "disable_slicing"):
            vae.disable_slicing()
            self._enabled_slicing = False
        if self._enabled_tiling and hasattr(vae, "disable_tiling"):
            vae.disable_tiling()
            self._enabled_tiling = False
