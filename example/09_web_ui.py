"""案例 09：带前端交互的文生图 Web 界面（零外部依赖：标准库 HTTP + 单文件 HTML/JS）。

页面能力：
  - Prompt / Negative Prompt 输入、分辨率预设与自定义、步数 / CFG / 种子 / 张数调节
  - Ctrl+Enter 快捷生成、生成中计时与预估进度、结果大图预览 / 下载 / 参数复用
  - 每次生成的阶段耗时（TE / 去噪 / VAE / 排队）、逐步耗时柱状图、Prompt 缓存命中、峰值显存
  - 侧栏实时展示服务健康状态、硬件探针、已启用 Pass 与引擎指标（定时刷新）
  - 本地会话历史（缩略图墙，点击回看）

运行方式：
  # 1. 零权重演示模式（内置 Demo Pipeline，CPU 即可，打开浏览器体验完整交互流程）
  python example/09_web_ui.py --demo

  # 2. 对接真实推理服务（先在 GPU 机器上启动 serve，再让 UI 反向代理过去）
  volta-t2iopt serve --model z-image-turbo --preset auto --offload-te --port 8080
  python example/09_web_ui.py --backend http://127.0.0.1:8080

  # 随后在浏览器打开 http://127.0.0.1:7860
  #（远程服务器可用 --host 0.0.0.0，或 ssh -L 7860:127.0.0.1:7860 转发）

架构说明：
  浏览器 ──► 本脚本 UI 服务（:7860，静态页面 + /v1/* 反向代理）──► T2IServer（/v1/generate 等）
  反向代理让页面与 API 同源，无需处理 CORS，也便于只对外暴露一个端口。
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import threading
import time
import urllib.error
import urllib.request
import webbrowser
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

STATIC_DIR = Path(__file__).resolve().parent / "web_ui"
_HOP_HEADERS = {"connection", "keep-alive", "transfer-encoding", "content-length",
                "proxy-authenticate", "proxy-authorization", "te", "trailers", "upgrade"}


# ---------------------------------------------------------------------------
# Demo 模式：无需权重 / GPU 的轻量 Pipeline，生成随 prompt 与 seed 变化的抽象图像
# ---------------------------------------------------------------------------
def _build_demo_engine(step_delay_s: float):
    import numpy as np
    import torch
    import torch.nn as nn
    from PIL import Image

    import volta_t2iopt as vt

    class _DemoVAE(nn.Sequential):
        def __init__(self) -> None:
            super().__init__(nn.Conv2d(3, 3, 1))

        def decode(self, x):  # 仅用于让引擎的 VAE 计时钩子产生数据
            time.sleep(step_delay_s * 1.5)
            return x

    class _DemoPipe:
        """encode_prompt 把 prompt 哈希为确定性 embedding；__call__ 依据 embedding + generator 作画。"""

        def __init__(self) -> None:
            self.device = torch.device("cpu")
            self.transformer = nn.Sequential(nn.Linear(16, 16), nn.Linear(16, 16)).to(torch.bfloat16)
            self.vae = _DemoVAE().to(torch.bfloat16)
            self.text_encoder = nn.Linear(8, 8)

        def encode_prompt(self, prompt: str, device: str = "cpu", **_):
            time.sleep(step_delay_s)
            d1 = hashlib.sha256(prompt.encode("utf-8")).digest()
            digest = d1 + hashlib.sha256(d1).digest()  # 64 字节 → 4x16 伪 embedding
            vals = torch.tensor(list(digest), dtype=torch.float32) / 255.0
            return (vals.reshape(1, 4, 16).to(torch.bfloat16),)

        def __call__(self, *, width: int = 512, height: int = 512, num_inference_steps: int = 9,
                     generator=None, prompt_embeds=None, callback_on_step_end=None,
                     num_images_per_prompt: int = 1, guidance_scale: float | None = None,
                     image=None, strength: float | None = None, **_):
            seed = int(generator.initial_seed()) if generator is not None else 0
            emb = (prompt_embeds.float().flatten().cpu().numpy() if prompt_embeds is not None
                   else np.zeros(64, dtype=np.float32))
            n_steps = num_inference_steps
            if image is not None:  # 图生图：与 diffusers 一致，只执行后 strength 比例的步数
                n_steps = num_inference_steps - int(max(num_inference_steps - num_inference_steps * strength, 0))
            for i in range(n_steps):
                time.sleep(step_delay_s)
                if callback_on_step_end is not None:
                    callback_on_step_end(self, i, num_inference_steps - i, {})
            self.vae.decode(None)
            imgs = [_paint(width, height, emb, seed + k, guidance_scale or 0.0)
                    for k in range(num_images_per_prompt)]
            if image is not None:  # Demo 的"图生图"：按 strength 把抽象画叠加到参考图上
                ref = np.asarray(image.convert("RGB").resize((width, height)), dtype=np.float32)
                s = float(strength if strength is not None else 0.6)
                imgs = [Image.fromarray(np.clip(ref * (1 - s) + np.asarray(im, dtype=np.float32) * s,
                                                0, 255).astype(np.uint8)) for im in imgs]
            return (imgs,)

    def _paint(w: int, h: int, emb, seed: int, cfg: float):
        rng = np.random.default_rng(seed)
        ys, xs = np.mgrid[0:h, 0:w].astype(np.float32)
        xs /= max(w, h)
        ys /= max(w, h)
        base_hue = float(emb[0])
        canvas = np.zeros((h, w, 3), dtype=np.float32)
        top = np.array(_hsv(base_hue, 0.55, 0.18))
        bottom = np.array(_hsv(base_hue + 0.15, 0.6, 0.45))
        t = (ys / ys.max() if ys.max() > 0 else ys)[..., None]
        canvas += top * (1 - t) + bottom * t
        n_blobs = 5 + int(emb[1] * 8)
        for b in range(n_blobs):
            cx, cy = rng.random() * w / max(w, h), rng.random() * h / max(w, h)
            r = 0.04 + rng.random() * 0.16
            hue = base_hue + float(emb[2 + b % 60]) * 0.5 + rng.normal(0, 0.05)
            col = np.array(_hsv(hue, 0.7 + 0.3 * rng.random(), 1.0))
            d2 = ((xs - cx) ** 2 + (ys - cy) ** 2) / (r * r)
            canvas += col * (np.exp(-d2) * (0.6 + 0.08 * min(cfg, 5.0)))[..., None]
            canvas += col * (0.25 * np.exp(-d2 * 40))[..., None]  # 高光核
        waves = np.sin((xs * (6 + emb[3] * 10) + ys * (4 + emb[4] * 8)) * np.pi + rng.random() * 6.28)
        canvas *= (0.92 + 0.08 * waves)[..., None]
        canvas += rng.normal(0, 0.012, canvas.shape).astype(np.float32)
        arr = np.clip(np.tanh(canvas * 1.1) * 255, 0, 255).astype(np.uint8)
        return Image.fromarray(arr, "RGB")

    def _hsv(h: float, s: float, v: float):
        import colorsys
        return colorsys.hsv_to_rgb(h % 1.0, min(max(s, 0), 1), min(max(v, 0), 1))

    cap = vt.Capability(device_name="Tesla V100-PCIE-32GB (simulated)", sm=70,
                        memory_gib=32.0, torch_version=torch.__version__, arch_list=("sm_70",))
    return vt.VoltaT2IEngine.from_pipe(_DemoPipe(), preset="auto", capability=cap, device="cpu")


# ---------------------------------------------------------------------------
# UI 服务：静态页面 + /v1/* 反向代理
# ---------------------------------------------------------------------------
def _make_opener(url: str) -> urllib.request.OpenerDirector:
    host = (urlparse(url).hostname or "").lower()
    if host in ("127.0.0.1", "localhost", "::1", "0.0.0.0"):
        return urllib.request.build_opener(urllib.request.ProxyHandler({}))  # 本地直连，绕开系统代理
    return urllib.request.build_opener()


def build_ui_server(host: str, port: int, backend: str, *, mode: str,
                    timeout_s: float = 3600.0, quiet: bool = False) -> ThreadingHTTPServer:
    backend = backend.rstrip("/")
    opener = _make_opener(backend)
    index_path = STATIC_DIR / "index.html"  # 每次请求重新读取，修改页面后刷新浏览器即可生效

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, fmt: str, *args: Any) -> None:
            if not quiet and not self.path.startswith(("/v1/metrics", "/v1/health", "/v1/progress", "/v1/result")):
                super().log_message(fmt, *args)

        def _send(self, status: int, body: bytes, ctype: str, extra: dict[str, str] | None = None):
            self.send_response(status)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            for k, v in (extra or {}).items():
                self.send_header(k, v)
            self.end_headers()
            self.wfile.write(body)

        def _proxy(self, method: str) -> None:
            length = int(self.headers.get("Content-Length") or 0)
            data = self.rfile.read(length) if length > 0 else None
            headers = {"Content-Type": self.headers.get("Content-Type", "application/json")}
            req = urllib.request.Request(backend + self.path, data=data, headers=headers, method=method)
            try:
                with opener.open(req, timeout=timeout_s) as resp:
                    body, status = resp.read(), resp.status
                    resp_headers = resp.headers
            except urllib.error.HTTPError as exc:
                body, status, resp_headers = exc.read(), exc.code, exc.headers
            except (urllib.error.URLError, TimeoutError, ConnectionError) as exc:
                msg = {"error": {"message": f"无法连接推理后端 {backend}：{exc}", "type": "bad_gateway"}}
                self._send(HTTPStatus.BAD_GATEWAY, json.dumps(msg, ensure_ascii=False).encode(),
                           "application/json; charset=utf-8")
                return
            extra = {k: v for k, v in resp_headers.items()
                     if k.lower() not in _HOP_HEADERS and k.lower() != "content-type"}
            self._send(status, body, resp_headers.get("Content-Type", "application/octet-stream"), extra)

        def do_GET(self) -> None:
            route = urlparse(self.path).path
            if route in ("/", "/index.html"):
                self._send(HTTPStatus.OK, index_path.read_bytes(), "text/html; charset=utf-8")
            elif route == "/ui/config":
                cfg = {"mode": mode, "backend": backend}
                self._send(HTTPStatus.OK, json.dumps(cfg).encode(), "application/json")
            elif route.startswith("/v1/"):
                self._proxy("GET")
            elif route == "/favicon.ico":
                self._send(HTTPStatus.NO_CONTENT, b"", "image/x-icon")
            else:
                self._send(HTTPStatus.NOT_FOUND, b"not found", "text/plain")

        def do_POST(self) -> None:
            if urlparse(self.path).path.startswith("/v1/"):
                self._proxy("POST")
            else:
                self._send(HTTPStatus.NOT_FOUND, b"not found", "text/plain")

    httpd = ThreadingHTTPServer((host, port), Handler)
    httpd.daemon_threads = True
    return httpd


def main() -> None:
    ap = argparse.ArgumentParser(description="volta-t2iopt 交互式文生图 Web 界面")
    g = ap.add_mutually_exclusive_group()
    g.add_argument("--demo", action="store_true", help="内置 Demo Pipeline（无需权重/GPU，默认）")
    g.add_argument("--backend", default=None, help="已运行的 volta-t2iopt serve 地址，如 http://127.0.0.1:8080")
    ap.add_argument("--host", default="127.0.0.1", help="UI 监听地址（远程访问用 0.0.0.0）")
    ap.add_argument("--port", type=int, default=7860, help="UI 监听端口")
    ap.add_argument("--demo-step-ms", type=float, default=60.0, help="Demo 模式每步模拟耗时（毫秒）")
    ap.add_argument("--proxy-timeout", type=float, default=3600.0,
                    help="反向代理单次请求超时（秒）；页面默认走异步任务，此值仅影响同步调用")
    ap.add_argument("--open", action="store_true", help="启动后自动打开浏览器")
    ap.add_argument("--quiet", action="store_true", help="不打印访问日志")
    args = ap.parse_args()

    engine = backend_server = None
    if args.backend:
        backend, mode = args.backend, "remote"
    else:
        import volta_t2iopt as vt

        print("[web-ui] 启动 Demo 推理引擎（模拟 V100 / sm_70，CPU 运行）...", flush=True)
        engine = _build_demo_engine(args.demo_step_ms / 1e3)
        backend_server = vt.T2IServer(engine, host="127.0.0.1", port=0, log_requests=False).start()
        backend, mode = backend_server.url, "demo"

    httpd = build_ui_server(args.host, args.port, backend, mode=mode, quiet=args.quiet,
                            timeout_s=args.proxy_timeout)
    shown = "127.0.0.1" if args.host in ("0.0.0.0", "::") else args.host
    url = f"http://{shown}:{httpd.server_address[1]}"
    print(f"[web-ui] 模式={mode}  推理后端={backend}", flush=True)
    print(f"[web-ui] 打开浏览器访问 → {url}   (Ctrl+C 退出)", flush=True)
    if args.open:
        threading.Timer(0.8, lambda: webbrowser.open(url)).start()
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        print("\n[web-ui] Shutting down...", flush=True)
    finally:
        httpd.server_close()
        if backend_server is not None:
            backend_server.shutdown()
        if engine is not None:
            engine.close()


if __name__ == "__main__":
    sys.exit(main())
