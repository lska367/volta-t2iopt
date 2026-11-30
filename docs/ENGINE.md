# Volta T2I 推理引擎使用与部署指南

> ← 返回 [README](../README.md) · 相关文档：[架构设计](DESIGN.md) · [基准协议](BENCHMARKING.md) · [实测证据](EVIDENCE.md)

`volta-t2iopt` 在底层精度迁移 Pass（`hybrid_linear` + `attn_fp16` + `decoder_fp16` + `vae_memory`）与点算子融合 Pass（`fused_kernels`）之上，封装了完整的 **Volta 专用文生图（T2I）推理引擎** 与 **零外部依赖 HTTP 服务层**。

---

## 1. 引擎架构

```text
HTTP Client / OpenAI SDK / Python SDK / CLI (infer, serve)
                         │
                         ▼
         ┌───────────────────────────────┐
         │   T2IServer (volta_t2iopt/serving)   │  /v1/generate, /v1/images/generations
         └───────────────┬───────────────┘  /v1/health, /v1/models, /v1/metrics, /v1/hardware
                         │
                         ▼
         ┌───────────────────────────────┐
         │  VoltaT2IEngine (engine/)     │
         │  ├─ InferenceScheduler        │  单卡有界 FIFO 队列（防并发 OOM + 背压 HTTP 429）
         │  ├─ PromptEmbedCache (L1 LRU) │  CPU 内存 LRU + L2 离线磁盘缓存 + L3 CPU-Offload TE
         │  ├─ OptimizationSession       │  自动探测 sm_70/75 → 应用/回滚优化 Pass
         │  └─ ModelAdapter Registry     │  Z-Image-Turbo / FLUX.1 / SD3 / SDXL / Generic
         └───────────────┬───────────────┘
                         │
                         ▼
      Tesla V100 (sm_70) FP16 Tensor Core + CUTLASS FMHA + cuDNN FP16 VAE
```

---

## 2. Python SDK 快速上手

```python
import volta_t2iopt as vt

cfg = vt.EngineConfig(
    model="z-image-turbo",
    preset="auto",                 # V100 自动启用 hybrid_linear + attn_fp16 + decoder_fp16 + fused_kernels
    offload_text_encoder=True,     # 32GB V100 推荐：7.5GB TE 驻留 CPU，缓存未命中时按需换入
    prompt_cache_size=128,         # 内存 LRU 缓存编码结果
    enable_vae_slicing=True,       # 降低高分辨率 / 多图解码峰值显存
    warmup_on_load=True,           # 启动时预热 GPU 时钟与分配器
)

with vt.VoltaT2IEngine(cfg) as engine:
    # 单张生成（支持非正方形 width/height）
    resp = engine.generate(
        "a cinematic portrait in golden hour",
        width=1024,
        height=768,
        steps=9,
        seed=42,
    )
    resp.save("output.png")
    print(resp.timing.summary_line())

    # 批量提交（内部由单卡调度器串行防 OOM）
    batch = engine.generate_batch([
        vt.GenerationRequest(prompt="portrait", width=1024, height=1024, steps=9, seed=1),
        vt.GenerationRequest(prompt="street", width=1024, height=1024, steps=9, seed=2),
    ])

    # 运行时查看指标与健康状态
    print(engine.metrics(include_gpu_telemetry=True))
```

---

## 3. CLI 推理与服务启动

### 3.1 直接命令行推理（`infer`）

```bash
# 使用离线缓存的内置提示词（无需加载 7.5GB Text Encoder）
volta-t2iopt infer -p portrait --size 1024 --steps 9 -o out.png

# 使用任意自定义 Prompt（推荐开启 --offload-te 以在 32GB V100 上留足显存余量）
volta-t2iopt infer -p "a cyberpunk cat in neon rain" --width 1024 --height 768 \
  --steps 9 --offload-te --vae-slicing -o results/cat.png

# 批量生成
volta-t2iopt infer -p portrait -p street -p still --size 512 --steps 9 -o results/batch/
```

### 3.2 启动 HTTP 推理服务（`serve`）

```bash
# 使用推荐配置文件启动
volta-t2iopt serve --config configs/engine_v100.toml --host 0.0.0.0 --port 8000

# 或通过参数覆盖
volta-t2iopt serve --model z-image-turbo --preset auto --offload-te --warmup --port 8000
```

---

## 4. HTTP API 参考

| 方法与路径 | 说明 |
|---|---|
| `GET /v1/health` | 返回引擎就绪状态、当前模型、SM 架构与运行时长（未加载时返回 503） |
| `GET /v1/models` | 返回当前激活模型、全部已注册适配器与可用 Preset |
| `GET /v1/hardware` | 返回 GPU 能力探针与已生效的 Volta 优化 Pass 详情 |
| `GET /v1/metrics` | 返回请求统计、延迟 P50/P95、吞吐、Prompt 缓存命中率与队列深度（`?gpu=1` 附加 NVML 遥测） |
| `POST /v1/generate` | 原生文生图端点，支持 `response_format="b64_json"` 或直接返回二进制 `image/png` |
| `POST /v1/images/generations` | **OpenAI Images API 兼容端点**（`prompt`, `size="1024x1024"`, `n`, `response_format="b64_json"`） |
| `POST /v1/models/switch` | 运行时热切换模型与预设（安全回滚并释放显存后加载新模型） |

### `curl` 调用示例

```bash
# 1. 原生接口直接保存 PNG
curl -X POST http://127.0.0.1:8000/v1/generate \
  -H "Content-Type: application/json" \
  -d '{"prompt": "portrait", "width": 1024, "height": 1024, "steps": 9, "seed": 42, "response_format": "png"}' \
  --output result.png

# 2. OpenAI Images API 兼容接口
curl -X POST http://127.0.0.1:8000/v1/images/generations \
  -H "Content-Type: application/json" \
  -d '{"prompt": "portrait", "size": "1024x1024", "n": 1, "response_format": "b64_json"}'
```

### Python 客户端调用

```python
from volta_t2iopt import T2IClient

client = T2IClient("http://127.0.0.1:8000")
print(client.health())
res = client.generate("portrait", width=1024, height=1024, steps=9, seed=42)
res["pil_images"][0].save("from_server.png")
```

---

## 5. Docker 容器化部署（Tesla V100）

```bash
docker build -t volta-t2iopt:v100 .
docker run --gpus all -p 8000:8000 \
  -v ~/models:/models \
  -v $(pwd)/results:/results \
  volta-t2iopt:v100
```

> [!IMPORTANT]
> 容器镜像显式锁定 `torch==2.8.0+cu128`，避免误装移除 `sm_70` cubin 的 CUDA 13 / PyTorch 2.9+ 构建。

---

## 6. V100 推理延迟与显存规划参考（Z-Image-Turbo `1024×1024`）

为便于配置 HTTP 请求超时、调度队列超时与显存预算，下表列出 V100 (`sm_70`) 在 `v100_sm70`（`preset="auto"`）下从低步数到长步数的实测耗时（`warmup=1, repeats=3` 中位数）：

| 步数 (`steps`) | `noop` 基线 (s) | `v100_sm70` 端到端 (s) | 加速比 | 每 Forward (ms) | 峰值显存 Alloc / Resv (GiB) |
|---:|---:|---:|---:|---:|---:|
| 9 | 229.03 | **36.48** | **6.28×** | 3955 | 14.12 / 17.31 |
| 36 | 902.40 | **168.95** | **5.34×** | 4668 | 14.10 / 17.50 |
| 72 | 1799.43 | **337.29** | **5.33×** | 4672 | 14.10 / 17.50 |
| 144 | 3593.87 | **675.41** | **5.32×** | 4684 | 14.10 / 17.50 |
| 200 | 5008.49 | **944.08** | **5.31×** | 4715 | 14.10 / 17.50 |

> 9 步一行已按 `+fused_kernels`（S5）复测；`36–200` 步为 S5 之前的实测，按每 forward `−640 ms` 校正
> （见 [基准协议](BENCHMARKING.md#多步数长周期基准-9--36--72--144--200-steps)）。

- **显存预算恒定**：步数从 9 增至 200 时，峰值显存保持 `14.10 GiB`（Allocator 保留 `17.50 GiB`），32 GB V100 可稳定配合 `--offload-te` 处理长步数高分辨率请求。
- **超时设置建议**：高步数（如 `72–200` 步）单请求耗时约 `4.9–13.6 min`，客户端与反向代理超时需相应放宽。详情见 [基准协议](BENCHMARKING.md)。
