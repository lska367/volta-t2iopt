"""单卡串行化推理调度器：有界 FIFO 队列 + 异步 Future + 背压保护。

为什么单卡需要串行队列：
在 32 GB V100 上运行 6B DiT 时，两个并发 forward 同时分配激活显存会直接 OOM，
且全局 attention patch / CUDA allocator 状态也不适合多线程竞态。
调度器把所有 GPU 执行串行化到单个 worker 线程，同时对外支持多线程/HTTP 并发提交、
排队等待时间统计与队列满背压（`QueueFullError` → HTTP 429）。
"""

from __future__ import annotations

import queue
import threading
import time
from concurrent.futures import Future
from dataclasses import dataclass
from typing import Any, Callable, TypeVar

from .types import QueueFullError

T = TypeVar("T")


@dataclass
class _Task:
    fn: Callable[[float], Any]
    future: Future
    enqueued_at: float


class InferenceScheduler:
    """有界 FIFO 单 Worker 调度器。"""

    def __init__(self, max_queue_size: int = 32, *, name: str = "volta-t2i-worker") -> None:
        self.max_queue_size = max(int(max_queue_size), 1)
        self._queue: queue.Queue[_Task | None] = queue.Queue(maxsize=self.max_queue_size)
        self._lock = threading.Lock()
        self._running = False
        self._active = 0
        self._completed = 0
        self._failed = 0
        self._rejected = 0
        self._name = name
        self._thread: threading.Thread | None = None

    def start(self) -> None:
        with self._lock:
            if self._running:
                return
            self._running = True
            self._thread = threading.Thread(target=self._worker_loop, name=self._name, daemon=True)
            self._thread.start()

    def submit(self, fn: Callable[[float], T]) -> Future[T]:
        """提交任务 `fn(queue_wait_ms)` 到执行队列；队列满时抛 `QueueFullError`。"""
        with self._lock:
            if not self._running:
                self.start()
        fut: Future[T] = Future()
        task = _Task(fn=fn, future=fut, enqueued_at=time.perf_counter())
        try:
            self._queue.put_nowait(task)
        except queue.Full as exc:
            with self._lock:
                self._rejected += 1
            raise QueueFullError(
                f"推理队列已满（max_queue_size={self.max_queue_size}），请稍后重试"
            ) from exc
        return fut

    def _worker_loop(self) -> None:
        while True:
            task = self._queue.get()
            if task is None:
                self._queue.task_done()
                break
            if task.future.set_running_or_notify_cancel():
                wait_ms = (time.perf_counter() - task.enqueued_at) * 1e3
                with self._lock:
                    self._active = 1
                try:
                    res = task.fn(wait_ms)
                except BaseException as exc:
                    with self._lock:
                        self._failed += 1
                    task.future.set_exception(exc)
                else:
                    with self._lock:
                        self._completed += 1
                    task.future.set_result(res)
                finally:
                    with self._lock:
                        self._active = 0
            self._queue.task_done()

    def shutdown(self, *, wait: bool = True, timeout: float = 10.0) -> None:
        with self._lock:
            if not self._running:
                return
            self._running = False
            thread = self._thread
        # 清空未开始的排队任务并通知取消，随后塞入哨兵
        while True:
            try:
                pending = self._queue.get_nowait()
            except queue.Empty:
                break
            if pending is not None and not pending.future.done():
                pending.future.cancel()
            self._queue.task_done()
        try:
            self._queue.put(None, timeout=1.0)
        except queue.Full:
            pass
        if wait and thread is not None and thread.is_alive():
            thread.join(timeout=timeout)

    def stats(self) -> dict[str, Any]:
        with self._lock:
            return dict(
                running=self._running,
                active=self._active,
                queued=self._queue.qsize(),
                max_queue_size=self.max_queue_size,
                completed=self._completed,
                failed=self._failed,
                rejected=self._rejected,
            )
