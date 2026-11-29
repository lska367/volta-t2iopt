"""零外部依赖的 HTTP 推理客户端（基于 Python 标准库 urllib）。"""

from __future__ import annotations

import base64
import io
import json
import urllib.error
import urllib.request
from typing import Any
from urllib.parse import urlparse

from PIL import Image


def _opener_for(url: str) -> urllib.request.OpenerDirector:
    host = (urlparse(url).hostname or "").lower()
    if host in ("127.0.0.1", "localhost", "::1", "0.0.0.0"):
        return urllib.request.build_opener(urllib.request.ProxyHandler({}))
    return urllib.request.build_opener()


class T2IClient:
    """调用 `volta-t2iopt serve` HTTP 服务的轻量客户端。"""

    def __init__(self, base_url: str = "http://127.0.0.1:8000", *, timeout: float = 300.0) -> None:
        self.base_url = base_url.rstrip("/")
        self.timeout = float(timeout)
        self._opener = _opener_for(self.base_url)

    def _request_json(self, method: str, path: str, payload: dict[str, Any] | None = None
                      ) -> dict[str, Any]:
        url = f"{self.base_url}{path}"
        data = json.dumps(payload).encode("utf-8") if payload is not None else None
        headers = {"Content-Type": "application/json"} if data is not None else {}
        req = urllib.request.Request(url, data=data, headers=headers, method=method)
        try:
            with self._opener.open(req, timeout=self.timeout) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            body = exc.read().decode("utf-8", errors="replace")
            raise RuntimeError(f"HTTP {exc.code} {path}: {body}") from exc

    def health(self) -> dict[str, Any]:
        return self._request_json("GET", "/v1/health")

    def models(self) -> dict[str, Any]:
        return self._request_json("GET", "/v1/models")

    def hardware(self) -> dict[str, Any]:
        return self._request_json("GET", "/v1/hardware")

    def metrics(self, *, gpu: bool = False) -> dict[str, Any]:
        suffix = "?gpu=1" if gpu else ""
        return self._request_json("GET", f"/v1/metrics{suffix}")

    def generate(self, prompt: str, *, negative_prompt: str | None = None,
                 width: int | None = None, height: int | None = None,
                 steps: int | None = None, guidance_scale: float | None = None,
                 seed: int | None = None, num_images: int = 1,
                 decode_pil: bool = True) -> dict[str, Any]:
        """调用 `POST /v1/generate`；`decode_pil=True` 时自动把 base64 解码为 `PIL.Image`。"""
        payload: dict[str, Any] = {
            "prompt": prompt,
            "num_images": num_images,
            "response_format": "b64_json",
        }
        if negative_prompt is not None:
            payload["negative_prompt"] = negative_prompt
        if width is not None:
            payload["width"] = int(width)
        if height is not None:
            payload["height"] = int(height)
        if steps is not None:
            payload["steps"] = int(steps)
        if guidance_scale is not None:
            payload["guidance_scale"] = float(guidance_scale)
        if seed is not None:
            payload["seed"] = int(seed)

        res = self._request_json("POST", "/v1/generate", payload)
        if decode_pil and "images" in res:
            res["pil_images"] = [
                Image.open(io.BytesIO(base64.b64decode(b64))).copy()
                for b64 in res["images"]
            ]
        return res

    def switch_model(self, model: str, *, path: str | None = None,
                     preset: str | None = None) -> dict[str, Any]:
        payload: dict[str, Any] = {"model": model}
        if path is not None:
            payload["path"] = path
        if preset is not None:
            payload["preset"] = preset
        return self._request_json("POST", "/v1/models/switch", payload)
