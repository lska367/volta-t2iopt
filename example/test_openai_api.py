"""本地测试脚本：调用 volta-t2iopt 的 OpenAI Images API 兼容服务（/v1/images/generations）。

用法示例：
  # 1. 使用默认参数（内置缓存 prompt "portrait"，512x512，9 步）
  python example/test_openai_api.py

  # 2. 自定义任意提示词与分辨率（服务端开启 --offload-te 或 --with-te 时生效）
  python example/test_openai_api.py \
    --prompt "a cinematic photo of a red panda wearing sunglasses in Tokyo at night" \
    --size 1024x1024 --steps 9 --seed 42 --output results/test_api_out.png

  # 3. 如果已安装官方 openai SDK，也可以直接这样调用：
  #   from openai import OpenAI
  #   client = OpenAI(base_url="http://127.0.0.1:8080/v1", api_key="not-needed")
  #   resp = client.images.generate(model="z-image-turbo", prompt="portrait", size="1024x1024", response_format="b64_json")
"""

from __future__ import annotations

import argparse
import base64
import json
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from urllib.parse import urlparse


def _http_json(method: str, url: str, payload: dict | None = None, timeout: float = 300.0) -> dict:
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    headers = {"Content-Type": "application/json"} if data is not None else {}
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    host = (urlparse(url).hostname or "").lower()
    opener = (urllib.request.build_opener(urllib.request.ProxyHandler({}))
              if host in ("127.0.0.1", "localhost", "::1", "0.0.0.0")
              else urllib.request.build_opener())
    try:
        with opener.open(req, timeout=timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8", errors="replace")
        print(f"[ERROR] HTTP {exc.code} {url}\n{body}", file=sys.stderr)
        sys.exit(1)
    except urllib.error.URLError as exc:
        print(f"[ERROR] 无法连接服务 {url}: {exc}", file=sys.stderr)
        sys.exit(1)


def main() -> None:
    ap = argparse.ArgumentParser(description="测试 volta-t2iopt OpenAI 兼容文生图接口")
    ap.add_argument("--url", default="http://127.0.0.1:8080", help="服务地址（默认 http://127.0.0.1:8080）")
    ap.add_argument("--prompt", "-p", default="portrait",
                    help="提示词（支持任意文本，或内置缓存别名 portrait/street/still）")
    ap.add_argument("--size", default="512x512", help="分辨率，如 512x512 / 768x768 / 1024x1024")
    ap.add_argument("--steps", type=int, default=9, help="去噪步数（z-image-turbo 推荐 9）")
    ap.add_argument("--seed", type=int, default=42, help="随机种子")
    ap.add_argument("--n", type=int, default=1, help="生成张数")
    ap.add_argument("--model", default="z-image-turbo", help="模型名")
    ap.add_argument("--output", "-o", default="results/openai_api_test.png", help="输出 PNG 路径")
    args = ap.parse_args()

    base = args.url.rstrip("/")

    # 1. 健康检查
    health = _http_json("GET", f"{base}/v1/health", timeout=10.0)
    print(f"[health] status={health.get('status')} model={health.get('model')} "
          f"preset={health.get('preset')} sm={health.get('sm')}")

    # 2. 调用 OpenAI 兼容端点 POST /v1/images/generations
    payload = {
        "model": args.model,
        "prompt": args.prompt,
        "size": args.size,
        "n": args.n,
        "steps": args.steps,
        "seed": args.seed,
        "response_format": "b64_json",
    }
    print(f"[request] POST {base}/v1/images/generations | size={args.size} steps={args.steps} "
          f"seed={args.seed} prompt={args.prompt!r}")
    t0 = time.perf_counter()
    resp = _http_json("POST", f"{base}/v1/images/generations", payload=payload, timeout=300.0)
    wall_s = time.perf_counter() - t0

    usage = resp.get("usage", {})
    print(f"[response] wall={wall_s:.2f}s | total={usage.get('total_ms')} ms | "
          f"denoise={usage.get('denoise_ms')} ms | vae={usage.get('vae_ms')} ms | "
          f"cache_hit={usage.get('cache_hit')} | seed={usage.get('seed')}")

    # 3. 解码并保存 PNG
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    items = resp.get("data", [])
    for idx, item in enumerate(items):
        raw = base64.b64decode(item["b64_json"])
        target = out_path if len(items) == 1 else out_path.with_stem(f"{out_path.stem}_{idx}")
        target.write_bytes(raw)
        print(f"-> saved {target} ({len(raw) / 1024:.1f} KiB)")

    # 4. 打印服务端当前指标摘要
    metrics = _http_json("GET", f"{base}/v1/metrics", timeout=10.0)
    print(f"[metrics] requests={metrics.get('requests_total')} "
          f"cache_hit_rate={metrics.get('prompt_cache', {}).get('hit_rate')} "
          f"vram_alloc={metrics.get('cuda_memory_gib', {}).get('allocated')} GiB")


if __name__ == "__main__":
    main()
