"""零外部依赖的 HTTP 推理服务层（基于 Python 标准库 ThreadingHTTPServer）。

提供两套接口：
1. 原生 T2I 接口：
   - `GET  /health`, `GET /v1/health`       健康检查与就绪态
   - `GET  /v1/models`                      当前模型 + 支持的适配器与预设
   - `GET  /v1/hardware`                    GPU 能力探针与已启用 Pass 摘要
   - `GET  /v1/metrics`                     延迟 / 吞吐 / 缓存命中率 / 队列 / 显存指标
   - `GET  /v1/progress[/<request_id>]`     请求实时进度（排队位置 / 去噪第 i 步 / 解码 / ETA）
   - `POST /v1/generate`                    富参数文生图（支持 b64_json 与原生 image/png 返回）
                                            传 `"async": true` 时立即返回 202 + request_id（适合长任务）
   - `GET  /v1/result/<request_id>`         拉取异步任务结果：未完成 202 + 进度，完成 200 + 图像
   - `POST /v1/models/switch`               运行时热切换模型与预设
2. OpenAI Images API 兼容接口：
   - `POST /v1/images/generations`          兼容 `size="1024x1024"`, `n`, `response_format="b64_json"`
"""

from __future__ import annotations

import json
import threading
import time
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any
from urllib.parse import parse_qs, urlparse

from ..config import PRESET_DIR
from ..engine import (
    EngineNotLoadedError,
    GenerationRequest,
    QueueFullError,
    RequestValidationError,
    VoltaT2IEngine,
    encode_image_base64,
    image_to_png_bytes,
)
from ..models import REGISTRY as MODEL_REGISTRY


class T2IServer:
    """封装 `VoltaT2IEngine` 的多线程 HTTP 推理服务器。"""

    def __init__(self, engine: VoltaT2IEngine, *, host: str = "0.0.0.0", port: int = 8000,
                 max_body_bytes: int = 32 * 1024 * 1024, log_requests: bool = True) -> None:
        self.engine = engine
        self.host = host
        self.port = int(port)
        self.max_body_bytes = int(max_body_bytes)
        self.log_requests = log_requests
        self._httpd: ThreadingHTTPServer | None = None
        self._thread: threading.Thread | None = None
        # 异步任务表：request_id -> (Future, 完成时刻)；结果保留 job_ttl_s 秒供客户端拉取
        self.job_ttl_s = 1800.0
        self._jobs: dict[str, list[Any]] = {}
        self._jobs_lock = threading.Lock()

    def _put_job(self, request_id: str, fut: Any) -> None:
        now = time.time()
        with self._jobs_lock:
            for rid in [r for r, (f, t) in self._jobs.items()
                        if f.done() and t is not None and now - t > self.job_ttl_s]:
                del self._jobs[rid]
            entry: list[Any] = [fut, None]
            self._jobs[request_id] = entry
        fut.add_done_callback(lambda _f: entry.__setitem__(1, time.time()))

    def _get_job(self, request_id: str) -> Any:
        with self._jobs_lock:
            entry = self._jobs.get(request_id)
        return entry[0] if entry else None

    @property
    def bound_port(self) -> int:
        if self._httpd is not None:
            return int(self._httpd.server_address[1])
        return self.port

    @property
    def url(self) -> str:
        host = "127.0.0.1" if self.host in ("0.0.0.0", "::", "") else self.host
        return f"http://{host}:{self.bound_port}"

    def _build_httpd(self) -> ThreadingHTTPServer:
        server_ref = self

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, fmt: str, *args: Any) -> None:
                if server_ref.log_requests:
                    super().log_message(fmt, *args)

            def _send_json(self, status: int, payload: dict[str, Any]) -> None:
                body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
                self.send_response(status)
                self.send_header("Content-Type", "application/json; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.send_header("Access-Control-Allow-Origin", "*")
                self.end_headers()
                self.wfile.write(body)

            def _send_png(self, status: int, data: bytes, headers: dict[str, str] | None = None) -> None:
                self.send_response(status)
                self.send_header("Content-Type", "image/png")
                self.send_header("Content-Length", str(len(data)))
                self.send_header("Access-Control-Allow-Origin", "*")
                for k, v in (headers or {}).items():
                    self.send_header(k, v)
                self.end_headers()
                self.wfile.write(data)

            def _send_error_json(self, status: int, message: str, err_type: str = "error") -> None:
                self._send_json(status, {"error": {"message": message, "type": err_type}})

            def _read_json(self) -> dict[str, Any]:
                length_raw = self.headers.get("Content-Length")
                if not length_raw:
                    return {}
                try:
                    length = int(length_raw)
                except ValueError as exc:
                    raise RequestValidationError("非法 Content-Length") from exc
                if length < 0 or length > server_ref.max_body_bytes:
                    raise RequestValidationError(
                        f"请求体大小超出限制（max={server_ref.max_body_bytes} bytes）"
                    )
                raw = self.rfile.read(length) if length > 0 else b"{}"
                try:
                    obj = json.loads(raw.decode("utf-8"))
                except json.JSONDecodeError as exc:
                    raise RequestValidationError(f"JSON 解析失败：{exc}") from exc
                if not isinstance(obj, dict):
                    raise RequestValidationError("请求体必须是 JSON 对象")
                return obj

            def do_OPTIONS(self) -> None:
                self.send_response(HTTPStatus.NO_CONTENT)
                self.send_header("Access-Control-Allow-Origin", "*")
                self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
                self.send_header("Access-Control-Allow-Headers", "Content-Type, Authorization")
                self.send_header("Content-Length", "0")
                self.end_headers()

            def do_GET(self) -> None:
                parsed = urlparse(self.path)
                route = parsed.path.rstrip("/") or "/"
                qs = parse_qs(parsed.query)
                eng = server_ref.engine

                if route in ("/", "/health", "/v1/health"):
                    health = eng.health()
                    code = HTTPStatus.OK if health["loaded"] else HTTPStatus.SERVICE_UNAVAILABLE
                    self._send_json(code, health)
                    return

                if route == "/v1/models":
                    presets = sorted(p.stem for p in PRESET_DIR.glob("*.toml")) + ["auto"]
                    active = eng.adapter.name if eng.adapter else eng.config.model
                    self._send_json(HTTPStatus.OK, {
                        "object": "list",
                        "active_model": active,
                        "data": [
                            {
                                "id": active,
                                "object": "model",
                                "owned_by": "volta-t2iopt",
                                "loaded": eng.is_loaded,
                                "preset": (eng.session.config.preset
                                           if eng.session else eng.config.preset),
                            }
                        ],
                        "available_adapters": sorted(MODEL_REGISTRY),
                        "available_presets": presets,
                    })
                    return

                if route == "/v1/hardware":
                    self._send_json(HTTPStatus.OK, {
                        "capability": eng.capability.summary() if eng.capability else None,
                        "session": eng.session.to_dict() if eng.session else None,
                    })
                    return

                if route == "/v1/metrics":
                    telemetry = qs.get("gpu", ["0"])[0] in ("1", "true", "yes")
                    self._send_json(HTTPStatus.OK, eng.metrics(include_gpu_telemetry=telemetry))
                    return

                if route == "/v1/progress":
                    self._send_json(HTTPStatus.OK, {"object": "list", "data": eng.progress.active()})
                    return

                if route.startswith("/v1/result/"):
                    self._handle_result(eng, route[len("/v1/result/"):])
                    return

                if route.startswith("/v1/progress/"):
                    rid = route[len("/v1/progress/"):]
                    state = eng.get_progress(rid)
                    if state is None:
                        self._send_error_json(HTTPStatus.NOT_FOUND, f"未知或已过期的 request_id：{rid}",
                                              "not_found")
                    else:
                        self._send_json(HTTPStatus.OK, state)
                    return

                self._send_error_json(HTTPStatus.NOT_FOUND, f"未知路由：{route}", "not_found")

            def do_POST(self) -> None:
                parsed = urlparse(self.path)
                route = parsed.path.rstrip("/") or "/"
                eng = server_ref.engine

                try:
                    body = self._read_json()
                    if route == "/v1/generate":
                        self._handle_generate(eng, body)
                        return
                    if route == "/v1/images/generations":
                        self._handle_openai_images(eng, body)
                        return
                    if route == "/v1/models/switch":
                        self._handle_switch_model(eng, body)
                        return
                    self._send_error_json(HTTPStatus.NOT_FOUND, f"未知路由：{route}", "not_found")
                except RequestValidationError as exc:
                    self._send_error_json(HTTPStatus.BAD_REQUEST, str(exc), "invalid_request_error")
                except QueueFullError as exc:
                    self._send_error_json(HTTPStatus.TOO_MANY_REQUESTS, str(exc), "queue_full")
                except EngineNotLoadedError as exc:
                    self._send_error_json(HTTPStatus.SERVICE_UNAVAILABLE, str(exc), "engine_not_loaded")
                except TimeoutError as exc:
                    self._send_error_json(HTTPStatus.GATEWAY_TIMEOUT, str(exc), "timeout")
                except Exception as exc:
                    self._send_error_json(
                        HTTPStatus.INTERNAL_SERVER_ERROR,
                        f"{type(exc).__name__}: {exc}",
                        "internal_error",
                    )

            def _handle_generate(self, eng: VoltaT2IEngine, body: dict[str, Any]) -> None:
                resp_fmt = str(body.get("response_format", "b64_json")).lower()
                if resp_fmt not in ("b64_json", "png"):
                    raise RequestValidationError(
                        f"response_format 仅支持 'b64_json' 或 'png'，收到 {resp_fmt!r}"
                    )
                req_data = dict(body)
                req_data["output_type"] = "png_bytes" if resp_fmt == "png" else "base64"
                req = GenerationRequest.from_dict(req_data)
                if body.get("async"):
                    if server_ref._get_job(req.request_id) is not None:
                        raise RequestValidationError(f"request_id 已存在：{req.request_id}")
                    req.output_type = "base64"
                    server_ref._put_job(req.request_id, eng.submit(req))
                    self._send_json(HTTPStatus.ACCEPTED, {
                        "request_id": req.request_id, "status": "queued",
                        "result_url": f"/v1/result/{req.request_id}",
                        "progress_url": f"/v1/progress/{req.request_id}",
                    })
                    return
                resp = eng.generate(req)

                if resp_fmt == "png":
                    png_bytes = image_to_png_bytes(resp.image, resp.output_type)
                    self._send_png(HTTPStatus.OK, png_bytes, headers={
                        "X-Request-Id": resp.request_id,
                        "X-Seed": str(resp.seed),
                        "X-Latency-Ms": f"{resp.timing.total_ms:.1f}",
                        "X-Cache-Hit": str(resp.cache_hit).lower(),
                    })
                    return

                self._send_json(HTTPStatus.OK, resp.to_dict(include_images=True))

            def _handle_result(self, eng: VoltaT2IEngine, rid: str) -> None:
                fut = server_ref._get_job(rid)
                if fut is None:
                    self._send_error_json(HTTPStatus.NOT_FOUND, f"未知或已过期的异步任务：{rid}", "not_found")
                    return
                if not fut.done():
                    self._send_json(HTTPStatus.ACCEPTED, {
                        "request_id": rid, "status": "running", "progress": eng.get_progress(rid),
                    })
                    return
                exc = fut.exception()
                if exc is None:
                    self._send_json(HTTPStatus.OK, fut.result().to_dict(include_images=True))
                elif isinstance(exc, RequestValidationError):
                    self._send_error_json(HTTPStatus.BAD_REQUEST, str(exc), "invalid_request_error")
                else:
                    self._send_error_json(HTTPStatus.INTERNAL_SERVER_ERROR,
                                          f"{type(exc).__name__}: {exc}", "internal_error")

            def _handle_openai_images(self, eng: VoltaT2IEngine, body: dict[str, Any]) -> None:
                resp_fmt = str(body.get("response_format", "b64_json")).lower()
                if resp_fmt != "b64_json":
                    raise RequestValidationError(
                        "OpenAI 兼容端点目前仅支持 response_format='b64_json'"
                    )
                req_data = dict(body)
                req_data["output_type"] = "base64"
                req = GenerationRequest.from_dict(req_data)
                resp = eng.generate(req)
                self._send_json(HTTPStatus.OK, {
                    "created": int(time.time()),
                    "model": resp.model,
                    "data": [
                        {"b64_json": encode_image_base64(img, resp.output_type)}
                        for img in resp.images
                    ],
                    "usage": {
                        "total_ms": round(resp.timing.total_ms, 1),
                        "denoise_ms": round(resp.timing.denoise_ms, 1),
                        "vae_ms": round(resp.timing.vae_ms, 1),
                        "queue_wait_ms": round(resp.queue_wait_ms, 1),
                        "cache_hit": resp.cache_hit,
                        "seed": resp.seed,
                    },
                })

            def _handle_switch_model(self, eng: VoltaT2IEngine, body: dict[str, Any]) -> None:
                model = body.get("model")
                if not model or not isinstance(model, str):
                    raise RequestValidationError("switch_model 需要非空字符串字段 `model`")
                eng.switch_model(
                    model,
                    path=body.get("path"),
                    preset=body.get("preset"),
                    with_text_encoder=body.get("with_text_encoder"),
                    offload_text_encoder=body.get("offload_text_encoder"),
                )
                self._send_json(HTTPStatus.OK, {
                    "switched": True,
                    "health": eng.health(),
                    "session": eng.session.to_dict() if eng.session else None,
                })

        httpd = ThreadingHTTPServer((self.host, self.port), Handler)
        httpd.daemon_threads = True
        return httpd

    def start(self) -> "T2IServer":
        """在后台线程启动 HTTP 服务（非阻塞，便于嵌入脚本与测试）。"""
        if self._httpd is not None:
            return self
        self._httpd = self._build_httpd()
        self._thread = threading.Thread(target=self._httpd.serve_forever,
                                        name="volta-t2i-http", daemon=True)
        self._thread.start()
        return self

    def serve_forever(self) -> None:
        """阻塞运行 HTTP 服务直到收到 KeyboardInterrupt 或调用 shutdown()。"""
        if self._httpd is None:
            self._httpd = self._build_httpd()
        try:
            self._httpd.serve_forever()
        finally:
            self.shutdown()

    def shutdown(self) -> None:
        if self._httpd is not None:
            try:
                self._httpd.shutdown()
                self._httpd.server_close()
            finally:
                self._httpd = None
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=5.0)
            self._thread = None

    def __enter__(self) -> "T2IServer":
        return self.start()

    def __exit__(self, *exc: Any) -> None:
        self.shutdown()
