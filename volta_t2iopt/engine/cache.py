"""线程安全的内存 LRU 文本条件缓存（L1 Cache）。

在推理服务场景下，同一批风格模板 / 热点 Prompt 会反复命中；
将编码后的 `GenerationConditions` 缓存在 CPU 内存中（单条仅数 MB），
可跳过 Text Encoder 前向与 CPU↔GPU 权重换入换出开销。
"""

from __future__ import annotations

import threading
from collections import OrderedDict
from typing import Any

from ..models.base import GenerationConditions


class PromptEmbedCache:
    """基于 `OrderedDict` 的线程安全 LRU 条件缓存（CPU 存储，不占显存）。"""

    def __init__(self, max_size: int = 128) -> None:
        self.max_size = max(int(max_size), 0)
        self._store: OrderedDict[tuple[str, str, str, str], GenerationConditions] = OrderedDict()
        self._lock = threading.Lock()
        self._hits = 0
        self._misses = 0

    @staticmethod
    def _key(model: str, dtype: str, prompt: str, negative_prompt: str | None = None
             ) -> tuple[str, str, str, str]:
        return (model, dtype, prompt, negative_prompt or "")

    def get(self, model: str, dtype: str, prompt: str,
            negative_prompt: str | None = None) -> GenerationConditions | None:
        if self.max_size <= 0:
            with self._lock:
                self._misses += 1
            return None
        key = self._key(model, dtype, prompt, negative_prompt)
        with self._lock:
            val = self._store.get(key)
            if val is None:
                self._misses += 1
                return None
            self._store.move_to_end(key)
            self._hits += 1
            return val.clone_cpu()

    def put(self, model: str, dtype: str, prompt: str, conditions: GenerationConditions,
            negative_prompt: str | None = None) -> None:
        if self.max_size <= 0:
            return
        key = self._key(model, dtype, prompt, negative_prompt)
        cached = conditions.clone_cpu()
        with self._lock:
            self._store[key] = cached
            self._store.move_to_end(key)
            while len(self._store) > self.max_size:
                self._store.popitem(last=False)

    def clear(self) -> None:
        with self._lock:
            self._store.clear()

    def stats(self) -> dict[str, Any]:
        with self._lock:
            total = self._hits + self._misses
            return dict(
                size=len(self._store),
                max_size=self.max_size,
                hits=self._hits,
                misses=self._misses,
                hit_rate=round(self._hits / total, 4) if total else 0.0,
            )
