"""请求级实时进度追踪：排队 → 文本编码 → 逐步去噪 → VAE 解码 → 完成/失败。

数据来源均为真实执行过程：
- 去噪进度来自 diffusers `callback_on_step_end` 的每步回调（与 `StepRecorder` 同一钩子）；
- 解码阶段通过包装 `pipe.vae.decode` 感知开始时刻；
- ETA 基于本请求已完成步的平均耗时外推。

注意：回调在 Host 侧触发，CUDA 内核异步执行时 Host 可能略微领先 GPU；
大多数 diffusers scheduler 每步存在隐式同步，实际偏差通常在一步以内。
"""

from __future__ import annotations

import threading
import time
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Any, Callable, Iterator

STAGES = ("queued", "encoding", "denoising", "decoding", "done", "error")
_TERMINAL = ("done", "error")


@dataclass
class ProgressState:
    request_id: str
    total_steps: int
    stage: str = "queued"
    step: int = 0
    created_at: float = field(default_factory=time.time)
    started_at: float | None = None        # 开始执行（出队）的时刻
    denoise_started_at: float | None = None
    step_times: list[float] = field(default_factory=list)
    updated_at: float = field(default_factory=time.time)
    finished_at: float | None = None
    message: str = ""

    def to_dict(self, queue_position: int | None = None) -> dict[str, Any]:
        now = time.time()
        end = self.finished_at or now
        mean_step_ms = None
        eta_ms = None
        if self.step_times and self.denoise_started_at is not None:
            n = len(self.step_times)
            # ≥2 步时用步间间隔（排除首步前的 latent 准备等一次性开销），否则退化为首步耗时
            mean_step_ms = ((self.step_times[-1] - self.step_times[0]) / (n - 1) if n >= 2
                            else self.step_times[0] - self.denoise_started_at) * 1e3
            if self.stage == "denoising":
                eta_ms = max(self.total_steps - self.step, 0) * mean_step_ms
        # 0~1 的综合进度：去噪占主体，编码/解码各留一点余量
        if self.stage == "done":
            fraction = 1.0
        elif self.stage == "decoding":
            fraction = 0.97
        elif self.stage == "denoising" and self.total_steps > 0:
            fraction = 0.03 + 0.92 * min(self.step / self.total_steps, 1.0)
        elif self.stage == "encoding":
            fraction = 0.02
        else:
            fraction = 0.0
        out: dict[str, Any] = dict(
            request_id=self.request_id,
            stage=self.stage,
            step=self.step,
            total_steps=self.total_steps,
            fraction=round(fraction, 4),
            elapsed_ms=round((end - (self.started_at or self.created_at)) * 1e3, 1),
            queued_ms=round(((self.started_at or end) - self.created_at) * 1e3, 1),
            mean_step_ms=round(mean_step_ms, 1) if mean_step_ms is not None else None,
            eta_ms=round(eta_ms, 1) if eta_ms is not None else None,
            message=self.message,
        )
        if queue_position is not None:
            out["queue_position"] = queue_position
        return out


class ProgressTracker:
    """线程安全的请求进度表；终态记录保留 `ttl_s` 秒供客户端拉取最终状态。"""

    def __init__(self, *, ttl_s: float = 120.0, max_entries: int = 512) -> None:
        self.ttl_s = float(ttl_s)
        self.max_entries = int(max_entries)
        self._lock = threading.Lock()
        self._states: dict[str, ProgressState] = {}

    # --- 写入 ---
    def register(self, request_id: str, total_steps: int) -> None:
        with self._lock:
            self._gc_locked()
            self._states[request_id] = ProgressState(request_id=request_id, total_steps=int(total_steps))

    def _update(self, request_id: str, fn: Callable[[ProgressState], None]) -> None:
        with self._lock:
            st = self._states.get(request_id)
            if st is None:
                return
            fn(st)
            st.updated_at = time.time()

    def set_stage(self, request_id: str, stage: str, message: str = "") -> None:
        assert stage in STAGES, stage
        now = time.time()

        def _apply(st: ProgressState) -> None:
            if st.stage in _TERMINAL:
                return
            st.stage = stage
            if message:
                st.message = message
            if stage != "queued" and st.started_at is None:
                st.started_at = now
            if stage == "denoising" and st.denoise_started_at is None:
                st.denoise_started_at = now
            if stage in _TERMINAL:
                st.finished_at = now
                if stage == "done":
                    st.step = max(st.step, st.total_steps)

        self._update(request_id, _apply)

    def step(self, request_id: str, step_index: int) -> None:
        now = time.time()

        def _apply(st: ProgressState) -> None:
            if st.stage in _TERMINAL:
                return
            st.stage = "denoising"
            st.step = min(max(st.step, step_index + 1), max(st.total_steps, step_index + 1))
            st.step_times.append(now)

        self._update(request_id, _apply)

    # --- 读取 ---
    def get(self, request_id: str) -> dict[str, Any] | None:
        with self._lock:
            st = self._states.get(request_id)
            if st is None:
                return None
            pos = None
            if st.stage == "queued":
                pos = sum(1 for s in self._states.values()
                          if s.stage == "queued" and s.created_at < st.created_at)
                pos += sum(1 for s in self._states.values()
                           if s.stage in ("encoding", "denoising", "decoding"))
            return st.to_dict(queue_position=pos)

    def active(self) -> list[dict[str, Any]]:
        with self._lock:
            ids = [rid for rid, s in self._states.items() if s.stage not in _TERMINAL]
        return [d for d in (self.get(rid) for rid in ids) if d is not None]

    def _gc_locked(self) -> None:
        now = time.time()
        stale = [rid for rid, s in self._states.items()
                 if s.finished_at is not None and now - s.finished_at > self.ttl_s]
        for rid in stale:
            del self._states[rid]
        if len(self._states) >= self.max_entries:
            for rid in sorted(self._states, key=lambda r: self._states[r].updated_at)[
                    : len(self._states) - self.max_entries + 1]:
                del self._states[rid]


def progress_callback(recorder: Any, tracker: ProgressTracker, request_id: str) -> Callable:
    """把 `StepRecorder` 包一层，在每步回调时同步更新进度（签名与返回值保持 diffusers 约定）。"""

    def _cb(pipe=None, step: int = 0, timestep: Any = None, kwargs: dict | None = None):
        out = recorder(pipe, step, timestep, kwargs)
        tracker.step(request_id, int(step))
        return out

    return _cb


@contextmanager
def track_decode(pipe: Any, tracker: ProgressTracker, request_id: str) -> Iterator[None]:
    """包装 `pipe.vae.decode`：首次调用时把阶段切到 decoding。"""
    vae = getattr(pipe, "vae", None)
    if vae is None or not hasattr(vae, "decode"):
        yield
        return
    orig = vae.decode

    def wrapped(*args, **kwargs):
        tracker.set_stage(request_id, "decoding")
        return orig(*args, **kwargs)

    vae.decode = wrapped
    try:
        yield
    finally:
        vae.decode = orig
