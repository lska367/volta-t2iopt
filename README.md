# volta-t2iopt

[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue.svg)](https://www.python.org/downloads/)
[![PyTorch 2.0–2.8](https://img.shields.io/badge/PyTorch-2.0--2.8%20(cu128)-ee4c2c.svg)](https://pytorch.org/)
[![Target GPU](https://img.shields.io/badge/GPU-Volta%20%2F%20Turing%20(sm__70%2F75)-76b900.svg)](#环境要求与安装)
[![Tests](https://img.shields.io/badge/tests-151%20passed%20(CPU--only)-brightgreen.svg)](#开发与测试)

> **面向 pre-Ampere GPU（Volta / Turing）优化的文生图（T2I）推理引擎：将 `bf16`-native 扩散模型安全迁移至 `fp16` Tensor Core，并提供完整推理调度、Prompt 缓存与 OpenAI 兼容 HTTP 服务。**

`volta-t2iopt` 专注解决一个明确的硬件—模型失配问题：**现代 `bf16`-native DiT 模型（如 Z-Image-Turbo、Qwen-Image-2.1-Turbo、FLUX.1、SD3/3.5）运行在仅具备 `fp16` Tensor Core 的 Volta 显卡上时，会回退到 `fp32` SIMT 执行，损失近 9× 算力。**

本项目提供从底层优化到上层服务的完整闭环：**硬件能力探针 → 可组合/可回滚优化 Pass → 单卡防 OOM 推理引擎（LRU 缓存 / TE CPU-Offload / 有界调度） → OpenAI 兼容 HTTP 服务 → 端到端基准测试与质量门限**。

```text
Tesla V100-32GB (sm_70) · Z-Image-Turbo 6B DiT · 1024×1024 / 9 steps（warmup 1 + repeats 3，中位数）
bf16 基线 229.17 s  ──►  volta-t2iopt 36.48 s（6.28× 端到端加速，±0.23%，显存保留 27.3 → 17.3 GiB）
每 Forward 24879 ms ──► 3955 ms（6.29×）
图像质量（vs fp32 真值）：SSIM 0.968 ──► 0.982（无 inf/nan）
点算子融合（S5）是**逐位等价**的：开/关它，同种子出图**逐像素相同**

Tesla V100-32GB (sm_70) · Qwen-Image-2.1-Turbo 7B DiT · 1024×1024 / 8 steps
bf16 基线 265.01 s  ──►  volta-t2iopt 38.82 s（6.83× 端到端加速，±0.19%，显存保留 26.8 → 22.0 GiB）
每 Forward 31894 ms ──► 4638 ms（6.88×）· 质量 vs bf16 基线：SSIM 0.991 / PSNR 37.7 dB
GEMM 段已达本卡 cublas 可达上限的 95%（18.5 / 19.4 TFLOPS）· 注意力内核审计见 docs/EVIDENCE.md §9.4
在线服务：4-bit TE（17.5 GB → 5.96 GiB）+ fp16 主干同驻 → 任意 prompt，1024²/8 步 38 s、512²/8 步 9 s
```

---

## 目录

- [背景与核心特性](#背景与核心特性)
- [环境要求与安装](#环境要求与安装)
- [快速开始](#快速开始)
- [配置、预设与环境变量](#配置预设与环境变量)
- [优化原理与架构](#优化原理与架构)
- [实测数据与复现](#实测数据与复现)
- [文档索引](#文档索引)
- [已知边界与路线图](#已知边界与路线图)
- [开发与测试](#开发与测试)

---

## 背景与核心特性

### 为什么需要 `volta-t2iopt`

Volta（`sm_70`）与 Turing（`sm_75`）架构仅支持 `fp16` Tensor Core，`bf16` Tensor Core 自 Ampere（`sm_80`）起才引入。在 V100 上以 DiT 真实形状实测：

| 算子路径 | V100 (`sm_70`) 实测吞吐 | 实际执行路径 |
|---|---|---|
| `fp16` GEMM（`fp32` 累加） | **20–21 TFLOPS** | FP16 Tensor Core |
| `bf16` GEMM | **2.4 TFLOPS** | 回退至 FP32 SIMT |

直接对 `bf16`-native 模型执行 `.half()` 会触发数值溢出（例如注意力输出投影累加幅值超过 `fp16` 上限 `65504` → `inf` → `nan`）。这是动态范围不足导致的硬失败，无法通过微调超参规避。`volta-t2iopt` 通过**逐层、逐次调用的在线自适应 2 的幂预缩放**，在不损失精度的前提下彻底消除溢出风险。

### 核心特性

- **硬件感知自动决策**：`preset="auto"` 通过能力探针自动推导策略——Volta/Turing 上启用优化，Ampere+ 或原生 `fp16` 模型上自动全关，避免负优化。
- **四个独立、幂等、可回滚的 Pass**：覆盖 Linear GEMM（`hybrid_linear`）、Attention（`attn_fp16`）、VAE Decoder（`decoder_fp16`）与点算子融合（`fused_kernels`），支持 `with` 上下文管理器或手动 `apply()` / `revert()`。
- **手写 Triton 点算子**：绕过 PyTorch 在 `sm_70` 上的两条非向量化慢路径（0 维设备张量当标量 `213 GB/s`、跨 dtype copy `178 GB/s`），把预缩放/反缩放与 RMSNorm 各压成一次向量化往返。
- **在线自适应无损预缩放**：全程在 GPU 侧通过一次 `amax` 归约完成，不回传 Host、不引入同步开销，适配不同分辨率、步数与 Prompt 的激活分布变化。
- **严谨的基准与质量门限**：内置预热/多轮中位数统计、SM 时钟/功耗/温度/降频位留痕、独立子进程 A/B 对比，以及基于 `fp32` 真值的 SSIM 验收门限。
- **低侵入模型适配**：新增扩散模型仅需实现 5 个方法的 `ModelAdapter`，无需改动任何 Pass。

---

## 环境要求与安装

- **Python**：`>= 3.11`
- **核心依赖**：`torch>=2.0`、`diffusers>=0.30`、`transformers>=4.44`、`numpy>=1.26`、`pillow>=10.0`

> [!IMPORTANT]
> **Volta（`sm_70`）用户请安装 `torch 2.8.0+cu128`（或更早含 `sm_70` cubin 的构建）**：CUDA 13 / PyTorch 2.9+ 官方 wheel 已移除 Volta 支持，安装后 `sm_70` 仅剩 PTX JIT 回退。

### 安装方式

```bash
# 1. 创建虚拟环境并安装（推荐 uv，也可直接使用 pip）
uv venv --python 3.11 .venv && source .venv/bin/activate
uv pip install -e ".[dev,plot]"

# 或按 uv.lock 精确复现依赖（已锁定 torch 2.8.0 / cu128，含 sm_70）
uv sync --locked --extra dev --extra plot

# 或使用 pip
pip install -e ".[dev,plot]"
```

> [!NOTE]
> `pyproject.toml` 已将 torch 限制为 `<2.9`：torch 2.9+ 的 CUDA 13 wheel（含配套的 `nvidia-*-cu13` 包）不再包含 Volta kernel。若环境曾被升级过，降级 torch 后请同时卸载残留的 `nvidia-*-cu13` / `cuda-*` 包，并重装 `nvidia-cudnn-cu12`，否则卷积会报 `unable to find an engine`；`scripts/webui.sh` 启动前会自动做这项自检。

### 验证安装

```bash
pytest -q   # 运行 118 个 CPU-only 单元测试（无需 GPU 与模型权重）
```

---

## 快速开始

### 命令行（CLI）

```bash
# 1. 探测当前 GPU 张量核能力并输出推荐配置（--measure 附带实测 GEMM/SDPA）
volta-t2iopt probe --measure

# 2. 直接执行文生图推理（单张 / 批量，支持 --offload-te 兼容任意 Prompt）
volta-t2iopt infer -p portrait --size 1024 --steps 9 -o out.png

# 3. 启动 HTTP 推理服务（兼容 OpenAI /v1/images/generations 与原生 /v1/generate）
volta-t2iopt serve --config configs/engine_v100.toml --host 0.0.0.0 --port 8000

# 4. 一次性构建离线缓存（bf16 权重 + 固定 Prompt 文本条件，跳过 7.5 GB Text Encoder 加载）
volta-t2iopt cache all

# 5. 端到端基准测试（默认预热 1 轮 + 测量 3 轮，输出中位数与离散度）
volta-t2iopt bench --preset auto --size 1024 --steps 9

# 6. 多档 / 多分辨率 / 多步数 A/B 对比（每档独立子进程，支持直接输出 Markdown 表）
volta-t2iopt bench --compare noop s2 s3 v100_sm70 --size 1024 --steps 9 --markdown
volta-t2iopt bench --compare noop v100_sm70 --sizes 512 768 1024 --steps 9 --markdown
volta-t2iopt bench --compare noop v100_sm70 --size 1024 --steps-list 9 36 72 144 200 --skip-existing --markdown
./scripts/bench_steps.sh --dry-run    # 预览 9/36/72/144/200 步完整编排脚本

# 7. 质量门限验收（支持 --fp32-ref 真值判定与 --baseline 诊断对比）
volta-t2iopt validate --preset v100_sm70 --size 1024 --steps 9 \
  --baseline results/val_z-image-turbo_noop_1024_9step_base

# 8. 单次 Forward Kernel 归因与逐层激活统计
volta-t2iopt profile --preset v100_sm70 --size 1024

# 9. 汇总已落盘的实验结果
volta-t2iopt report --compare
volta-t2iopt report --by-steps --markdown
```

### Python API

```python
import volta_t2iopt as vt

# 方式一（推荐）：使用完整的 VoltaT2IEngine 推理引擎
cfg = vt.EngineConfig(model="z-image-turbo", preset="auto", enable_vae_slicing=True)
with vt.VoltaT2IEngine(cfg) as engine:
    print(engine.optimization_summary())
    resp = engine.generate("portrait", width=1024, height=1024, steps=9, seed=42)
    resp.save("out.png")
    print(resp.timing.summary_line())

# 方式二：嵌入 HTTP 服务并用客户端调用
# with vt.T2IServer(engine, port=8000) as server: ...

# 方式三：对已有 diffusers pipeline 使用底层上下文管理器
with vt.optimize(pipe, preset="auto") as sess:
    ...
```

> [!TIP]
> 更多可运行的使用案例（含无需模型权重即可体验的硬件探测、在线预缩放防溢出、上下文回滚、自定义预设与自定义 `ModelAdapter` 模板）请查看 [`example/`](example/README.md)。

---

## 配置、预设与环境变量

### 内置预设（`volta_t2iopt/presets/`）

| Preset | 启用 Pass | 用途 |
|---|---|---|
| `auto` | 由 `capability` 探针动态推导 | 默认推荐；按硬件与模型原生精度自动决定 |
| `v100_sm70` | `hybrid_linear` + `attn_fp16` + `decoder_fp16` + `fused_kernels` | V100 (`sm_70`) 实测最优档 |
| `s3` | `hybrid_linear` + `attn_fp16` | 消融档：保留 VAE 为 `bf16` |
| `s2` | `hybrid_linear` | 消融档：仅迁移 GEMM |
| `noop` | 无 | 纯基线，用于 A/B 对照 |

亦支持直接传入自定义 `.toml` 文件路径（如 `--preset ./my_preset.toml`）。

引擎侧另有两份现成配置：`configs/engine_v100.toml`（Z-Image-Turbo）与
`configs/engine_qwen21_v100.toml`（Qwen-Image-2.1-Turbo 在线服务，含 4-bit TE 说明）。

### 环境变量

| 变量名 | 说明 | 默认值 |
|---|---|---|
| `VOLTA_T2IOPT_PRESET` | 默认 preset 名称或 `.toml` 路径 | `auto` |
| `VOLTA_T2IOPT_ENABLE` | 逗号分隔强制开启的 Pass（用于 A/B 调试） | — |
| `VOLTA_T2IOPT_DISABLE` | 逗号分隔强制关闭的 Pass（用于 A/B 调试） | — |
| `VOLTA_T2IOPT_CACHE` | 模型权重与文本条件缓存根目录 | `~/models` |
| `VOLTA_T2IOPT_OUT` | 实验产物输出目录（图 / JSON / Trace） | `./results` |

---

## 优化原理与架构

### 四个优化 Pass

| 顺序 | Pass | 解决的问题 | 实测收益（V100） | 自动跳过条件 |
|---|---|---|---|---|
| 1 | `hybrid_linear` | `bf16` GEMM 无张量核 → 替换为 `fp16` 权重 + **在线自适应 2 的幂预缩放** + `fp32` 累加 | `24.9 s → 7.9 s / fwd` | 卡支持 `bf16` 张量核，或模型原生非 `bf16` |
| 2 | `attn_fp16` | `sm_70` mem-efficient 后端仅有 `f16` 版 CUTLASS FMHA，`bf16` 会回退至 math 后端 | `(1,30,4160,128)`: `137.5 → 30.1 ms` | 同上 |
| 3 | `decoder_fp16` | VAE 解码属带宽密集型，cuDNN 具备原生 `fp16` kernel | `1024²` 解码：`5.26 → 1.02 s`（SSIM `0.99966`） | Decoder 目标精度与模型一致，或无 `fp16` 张量核 |
| 4 | `fused_kernels` | PyTorch 的 0 维设备张量广播与跨 dtype copy 都是非向量化慢路径；diffusers 的 RMSNorm 有 6 趟 `fp32` 上采样 | 单 block `141.6 → 123.6 ms`；端到端 `42.25 → 36.48 s` | 没有 Triton/CUDA，或卡支持 `bf16` 张量核（不会出现这条转换链） |

> `fused_kernels` 的数值口径是**逐位等价，不是"差不多"**：开/关它，同种子出图**逐像素相同**
> （latent `relL2 = 0.000e+00`；真实 pipeline 的 `t_embedder` / refiner / 30 层 / final 逐模块对拍全部相同）。
> 为此 `RMSNorm` 的方差与 `rstd` 刻意留在 torch 里算（`0.69 ms` 无法省），只有 elementwise 进 kernel ——
> 归约顺序换掉的 `1e-7` 会被 `bf16` 舍入放大，足以让对 `fp32` 真值的 SSIM 从 `0.982` 掉到 `0.975`。

**为什么必须在线计算预缩放因子 $k$**：同一层 `noise_refiner.1.feed_forward.w2` 的输入激活幅值在 `1024²` 下为 `5824`，在 `512²` 下飙升至 `25472`，且同一次采样中后续 step 仍会增长，静态查表必然失效。`HybridLinear` 在每次前向中直接在 GPU 上计算：

```math
k = \mathrm{clamp}\!\left(\left\lceil\log_2\!\left(\frac{\|x\|_\infty \cdot \max(\|W\|_\infty,\, 1)}{\text{out\_limit}}\right)\right\rceil,\; 0,\; k_{\max}\right)
```

先在原精度乘 $2^{-k}$ 再转 `fp16` 计算，随后在 `fp32` 累加结果上乘回 $2^k$，同时约束缩放后输入与输出上界，数值等价无损。

### 代码结构

```text
volta_t2iopt/
├── capability.py     # 硬件能力探针（唯一读取硬件属性的层）
├── config.py         # OptimizerConfig、preset 解析、环境变量覆盖与 auto 推导
├── presets/          # v100_sm70 | s3 | s2 | noop (.toml)
├── passes/           # Pass 协议 + hybrid_linear | attn_fp16 | decoder_fp16 | fused_ops | vae_memory
├── models/           # ModelAdapter 协议 + zimage | qwen_image_21 | flux | sd3 | sdxl | generic
├── runtime/          # loader / cache / timing (CUDA event) / env (GPU 状态留痕) / kernels (Triton 点算子) / generate
├── engine/           # VoltaT2IEngine、PromptEmbedCache (LRU)、InferenceScheduler (有界 FIFO)
├── serving/          # 零依赖 HTTP 服务（原生 + OpenAI Images API）与 T2IClient
├── analysis/         # Chrome trace 归因、逐层激活统计、profiler、报表汇总与趋势绘图
├── validate/         # SSIM / PSNR / relL2 指标与 PASS/FAIL 门限
├── benchmarks/       # 分项微基准：gemm / prescale / attention / vae / gemm-error
└── cli/              # infer / serve / probe / bench / validate / profile / matrix / report / cache / microbench

configs/              # V100 推理引擎推荐配置（engine_v100.toml）
scripts/              # 多步数长周期基准编排（bench_steps.sh）+ 单 block 逐算子测量台（deep_block.py）
                      # + Qwen-Image-2.1-Turbo 分阶段归因（phase_qwen21.py）
Dockerfile            # 锁定 PyTorch 2.8.0+cu128 的 V100 容器部署镜像
example/              # 8 个渐进式使用案例（含引擎推理、HTTP 服务与自定义 ModelAdapter）
```

四层单向依赖：`capability → config → passes → runtime`。Pass 之间不互相调用，均由 `OptimizationSession` 统一编排、降级与回滚。

---

## 实测数据与复现

以下所有数据均在 **Tesla V100-PCIE-32GB (`sm_70`)** 上以同一协议（`--warmup 1 --repeats 3`，每档独立子进程、中位数口径、`torch 2.8.0+cu128` / `CUDA 12.8` / `cuDNN 91002`）实测产出，全部图像无 `inf/nan`。

![Tesla V100 Benchmark Summary](docs/assets/bench_v100_summary.png)

### 1. Z-Image-Turbo `1024×1024 / 9 steps` 逐级消融对比（含 Baseline）

| Preset | 启用优化 | 端到端 (s) | 端到端加速 | 每 Forward (ms) | Forward 加速 | 离散度 (RSD) | VAE (s) | 峰值显存 Alloc/Resv (GiB) | SM 时钟 | n |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `noop` (baseline) | 无（原生 bf16） | 229.17 | 1.00× | 24879 | 1.00× | ±0.29% | 5.18 | 17.60 / 27.30 | 1230 MHz (89%) | 3 |
| `s2` | `hybrid_linear` | 78.24 | 2.93× | 8115 | 3.07× | ±0.17% | 5.19 | 17.60 / 28.10 | 1267 MHz (92%) | 3 |
| `s3` | `+ attn_fp16` | 47.25 | 4.85× | 4672 | 5.33× | ±0.11% | 5.19 | 17.60 / 23.10 | 1282 MHz (93%) | 3 |
| `v100_sm70` (S2+S3+S4) | `+ decoder_fp16` | 42.25 | 5.42× | 4595 | 5.41× | ±0.30% | 0.89 | 14.10 / 17.50 | 1290 MHz (93%) | 3 |
| **`v100_sm70`** | **`+ fused_kernels`** | **36.48** | **6.28×** | **3955** | **6.29×** | **±0.23%** | **0.88** | **14.12 / 17.31** | 1260 MHz (91%) | 3 |

> 相比 `noop` 基线，`v100_sm70` 在 `1024²` 下端到端提速 **6.28×**（`229.17 s → 36.48 s`），VAE 解码提速 **5.89×**（`5.18 s → 0.88 s`），同时峰值显存占用降低 **3.48 GiB**（Allocated `17.60 → 14.12 GiB`）、Allocator 保留量降低 **9.99 GiB**（Reserved `27.30 → 17.31 GiB`）。
>
> 第 4 行为**同机同日 A/B**（`VOLTA_T2IOPT_DISABLE=fused_kernels` 关掉最后一档），所以 `42.25 → 36.48 s` 是 `fused_kernels` 的净收益（**1.16×**）。

### 2. Z-Image-Turbo 多分辨率对比（`9 steps`，`noop` vs `v100_sm70`）

| 分辨率 | Preset | 端到端 (s) | 端到端加速 | 每 Forward (ms) | Forward 加速 | 离散度 (RSD) | VAE (s) | 峰值显存 Alloc/Resv (GiB) | SM 时钟 | n |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `512×512` | `noop` (baseline) | 54.92 | 1.00× | 5959 | 1.00× | ±0.10% | 1.29 | 13.20 / 14.50 | 1230 MHz (89%) | 3 |
| `512×512` | **`v100_sm70`** | **8.65** | **6.35×** | **937** | **6.36×** | **±0.04%** | **0.21** | **12.34 / 13.72** | 1260 MHz (91%) | 3 |
| `768×768` | `noop` (baseline) | 120.05 | 1.00× | 13019 | 1.00× | ±0.01% | 2.87 | 15.10 / 18.70 | 1230 MHz (89%) | 3 |
| `768×768` | **`v100_sm70`** | **19.14** | **6.27×** | **2073** | **6.28×** | **±0.13%** | **0.48** | **13.08 / 15.25** | 1260 MHz (91%) | 3 |
| `1024×1024` | `noop` (baseline) | 229.17 | 1.00× | 24879 | 1.00× | ±0.29% | 5.18 | 17.60 / 27.30 | 1230 MHz (89%) | 3 |
| `1024×1024` | **`v100_sm70`** | **36.48** | **6.28×** | **3955** | **6.29×** | **±0.23%** | **0.88** | **14.12 / 17.31** | 1260 MHz (91%) | 3 |

> `v100_sm70` 行均为 `+fused_kernels` 的最新实测；`noop` 基线行不受该 Pass 影响，沿用原记录。
> 加速比随分辨率下降而上升（`6.35× / 6.27× / 6.28×`），与"小分辨率下 GEMM/元素级占比更高"的机制一致。

### 3. Z-Image-Turbo 多步数扩展与长周期稳定性（`1024×1024`，`9–200 steps`，`noop` vs `v100_sm70`）

> **口径说明**：本表为 **`+fused_kernels` 之前**那次长周期实测（2026-11-29）的完整记录，保留原样以便对照。
> `fused_kernels` 的收益是**每 forward 固定量**（同机同日 A/B：`4595 → 3955 ms`，即 −640 ms/forward），
> 与步数无关，因此本表中 `v100_sm70` 列每行都应再减 `640 ms × steps`（例如 200 步约再省 `128 s`，
> 端到端 `944.08 → ~816 s`、加速比 `5.31× → ~6.14×`）。重跑长周期矩阵见 [`scripts/bench_steps.sh`](scripts/bench_steps.sh)。

为验证高精度/高步数长周期推理下的性能线性度、显存稳定性与在线预缩放数值稳定性，在同一 V100 上对 **9 / 36 / 72 / 144 / 200 步**进行了完整实测（`--warmup 1 --repeats 3 --gpu-samples 1`）：

![Tesla V100 Multi-Step Scaling](docs/assets/bench_v100_steps_scaling.png)

| Steps | Preset | 端到端 (s) | 端到端加速 | Denoise (s) | 每 Forward (ms) | Forward 加速 | RSD | VAE (s) | 峰值显存 Alloc/Resv (GiB) | SM 时钟 / 温度 | vs bf16 SSIM / PSNR | n |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---|---:|
| 9 | `noop` (baseline) | 229.03 | 1.00× | 223.46 | 24829 | 1.00× | ±0.32% | 5.18 | 17.60 / 27.30 | 1230 MHz (89%) / 58–62 °C | — | 3 |
| 9 | **`v100_sm70`** | **42.73** | **5.36×** | **41.46** | **4607** | **5.39×** | **±0.20%** | **0.89** | **14.10 / 17.50** | 1305 MHz (95%) / 57–59 °C | 0.9777 / 34.15 dB | 3 |
| 36 | `noop` (baseline) | 902.40 | 1.00× | 897.21 | 24922 | 1.00× | ±0.00% | 5.18 | 17.60 / 27.30 | 1230 MHz (89%) / 63 °C | — | 3 |
| 36 | **`v100_sm70`** | **168.95** | **5.34×** | **168.04** | **4668** | **5.34×** | **±0.11%** | **0.90** | **14.10 / 17.50** | 1372 MHz (99%) / 64–65 °C | 0.9700 / 31.52 dB | 3 |
| 72 | `noop` (baseline) | 1799.43 | 1.00× | 1794.23 | 24920 | 1.00× | ±0.03% | 5.18 | 17.60 / 27.30 | 1297 MHz (94%) / 63 °C | — | 3 |
| 72 | **`v100_sm70`** | **337.29** | **5.33×** | **336.39** | **4672** | **5.33×** | **±0.04%** | **0.89** | **14.10 / 17.50** | 1252 MHz (91%) / 65 °C | 0.9835 / 33.30 dB | 3 |
| 144 | `noop` (baseline) | 3593.87 | 1.00× | 3588.68 | 24921 | 1.00× | ±0.01% | 5.18 | 17.60 / 27.30 | 1357 MHz (98%) / 63–64 °C | — | 3 |
| 144 | **`v100_sm70`** | **675.41** | **5.32×** | **674.50** | **4684** | **5.32×** | **±0.05%** | **0.90** | **14.10 / 17.50** | 1237 MHz (90%) / 66 °C | 0.9941 / 40.77 dB | 3 |
| 200 | `noop` (baseline) | 5008.49 | 1.00× | 5003.29 | 25016 | 1.00× | ±0.09% | 5.21 | 17.60 / 27.30 | 1267 MHz (92%) / 66–68 °C | — | 3 |
| 200 | **`v100_sm70`** | **944.08** | **5.31×** | **942.97** | **4715** | **5.31×** | **±0.02%** | **0.91** | **14.10 / 17.50** | 1290 MHz (94%) / 69–70 °C | 0.9929 / 39.49 dB | 3 |

- **加速比高度恒定**：从 9 步扩展至 200 步（22.2× 步数跨度），端到端加速比稳定维持在 **5.36× → 5.31×**；200 步单张生成由 **83.5 min**（`5008.49 s`）降至 **15.7 min**（`944.08 s`），单张节省 **67.7 分钟**。
- **长程热稳态与低离散度**：200 步连续推理下 GPU 温度最高 `70 °C`（远低于 `85 °C` 温度墙），每 forward 仅微幅变化 `4607 → 4715 ms`（+2.3%），各组 3 轮测量 RSD 仅 **±0.02%–±0.20%**。
- **显存零增长**：无论 9 步还是 200 步，`v100_sm70` 峰值显存恒定为 `14.10 GiB`（保留 `17.50 GiB`），较 `noop` 保留量 `27.30 GiB` 稳定节省 **9.80 GiB**。
- **长周期数值无溢出、收敛更贴近基线**：全部步数零 `inf/nan`；在 144–200 步高步数下，优化路径与 `bf16` 基线出图 SSIM 达到 **0.9929–0.9941**（PSNR **39.49–40.77 dB**），验证在线自适应预缩放在超长采样轨迹下无累积漂移。

### 4. 对照模型：SDXL-Turbo（`fp16`-native，`1024×1024 / 4 steps`）

| 模型 | Preset | 启用 Pass | 端到端 (s) | 条件准备 TE (s) | 每 Forward (ms) | 离散度 (RSD) | VAE (s) | 峰值显存 Alloc/Resv (GiB) | SM 时钟 | n |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `sdxl-turbo` | `auto` | 全部自动关闭 | 6.23 | 1.79 | 553 | ±0.02% | 2.22 | 9.90 / 12.60 | 1297 MHz (94%) | 3 |

> 说明：`sdxl-turbo` 原生精度为 `fp16`，`preset="auto"` 自动关闭全部 4 个 Pass，验证框架不会对已最优模型引入额外开销。原始记录见 `results/compare_z-image-turbo_{512,768,1024}_9step_full.json` 与 `results/bench_sdxl-turbo_auto_1024_4step_full.json`。

### 5. Qwen-Image-2.1-Turbo（7B `bf16`-native，`1024×1024 / 8 steps`）

模型自带 17.5 GB 的 Qwen3-VL 文本编码器与 14.6 GB 的 7B DiT，两者**不能同时驻留 32 GB V100**，
所以接入方式是两条窄路径：`cache embeds` 只加载 TE（`9.0 s / 16.3 GiB`），`bench` 只加载 DiT + VAE（`11.9 s / 13.9 GiB`）。

| Preset | 端到端 (s) | 端到端加速 | 每 Forward (ms) | Forward 加速 | RSD | VAE (s) | 峰值显存 Alloc/Resv (GiB) | n |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `noop` (baseline) | 265.01 | 1.00× | 31894 | 1.00× | ±5.16% | 8.81 | 24.10 / 26.80 | 3 |
| **`v100_sm70`** | **38.82** | **6.83×** | **4638** | **6.88×** | **±0.19%** | **1.71** | **20.20 / 22.00** | 3 |

| 分辨率 | 每 Forward (ms) | 端到端 (s) | VAE (s) | 峰值显存 Alloc/Resv (GiB) |
|---|---:|---:|---:|---:|
| `512²` | 1034 | 8.69 | 0.41 | 15.50 / 16.00 |
| `768²` | 2372 | 19.93 | 0.95 | 17.50 / 18.60 |
| `1024²` | 4638 | 38.82 | 1.71 | 20.20 / 22.00 |

- **归因**：GEMM `24.42 s`（67%）/ cutlass fmha `9.31 s`（26%）/ elementwise ~10%。
  GEMM 实测 **19.1 TFLOPS**，与这块卡 `cublas` 的 fp16 可达上限（`19.1–19.8 TFLOPS`，同机微基准）持平
  —— **GEMM 已到 roofline**，剩下可追的是注意力内核效率（`7.6 / 19.1`）。
  但 sm_70 没有更好的可用内核：`cuDNN` 要求 sm80+、`flash-attn` 不支持 Volta、
  `flex_attention`/自写 Triton 在 sm_70 上只有 `0.1–0.6 TFLOPS`（Triton 不给 `tl.dot` 发 HMMA），已在 EVIDENCE 逐个实测。
- **零成本质量优化**：少步数时必须从蒸馏表 `sample_sigmas` 里**等距抽取**，不能换成线性表。
  同种子对比 8 步参考图：4 步 `SSIM 0.6744 → 0.8941`（`17.18 → 23.68 dB`）、6 步 `0.6826 → 0.9595`（`17.59 → 29.42 dB`），延迟不变。
- **参考图（TI2I）走离线条件**：TE 与 DiT 不能同驻，所以 `cache cond --image` 用 17.5 GB 的
  Qwen3-VL 编一次条件（`62 s`，含参考图 PNG 的 10 MB 文件），之后 `infer/bench --cond` 只加载 DiT：
  `1024²`/8 步 `51.47 s`（`6227 ms/fwd`，前缀 1139 token，比纯文本 +34%）、峰值 `22.3 GiB`。
- **CFG 消融**：`--guidance 4` 每步 2 次 forward（`9079 ms`，1.96×），与 `gs=1` 的图
  `SSIM 0.7002`，只有构图分叉没有质量增益 —— 与「Turbo 是 CFG-free 蒸馏」一致，默认 `1.0`。
- **`torch.compile` 无收益**：`1.00×`，`reduce-overhead`（CUDA graph）capture 直接失败；
  根因是 inductor 不支持 RoPE 的 `view_as_complex`，图被切断。

- **在线服务（任意 prompt）**：Qwen3-VL 压到 4-bit（`--te-quant nf4`，5.96 GiB）后与 13.9 GiB 主干同驻，
  启动 `serve` 即可：

  ```bash
  volta-t2iopt serve --config configs/engine_qwen21_v100.toml --port 8000
  curl -s -X POST localhost:8000/v1/images/generations -H 'Content-Type: application/json' \
       -d '{"prompt":"a red paper lantern","size":"512x512"}'
  ```

  实测：`1024²`/8 步 冷 prompt 46.1 s、热 prompt 38.0 s；`512²`/8 步 **9.0 s**；
  并发两路 512² = 9.0 / 17.9 s（单卡 FIFO）；4-bit TE 与原生 TE 出图 `SSIM 0.9437`。
  社区没有「参数更少」的 Qwen-Image-2.1 蒸馏主干（全是步数 LoRA 与 int8/fp8/Q4 量化），
  调研表见 [`docs/EVIDENCE.md` §9.11.1](docs/EVIDENCE.md#911-在线服务4-bit-te-常驻2026-12-06)。

> 完整归因表、注意力内核审计、VAE 与显存分析、在线服务调研与实测见 [`docs/EVIDENCE.md` §9](docs/EVIDENCE.md#9-qwen-image-21-turbo7b单流-ditbf16-native实测2026-12-05)。

### 关键评估口径

- **质量以 `fp32` 真值为准**：最终优化版对 `fp32` 真值 SSIM 为 **0.982**，高于 `bf16` 基线的 0.968（`fp16` 10 位尾数高于 `bf16` 8 位尾数）。直接对比 `bf16` 基线 9 步图 SSIM 约 0.978，属于两条数值路径的分叉而非画质回归。
- **出图 SSIM 的分辨率只有"量级"**：同一构建重复运行是 `latent relL2 = 0`（完全确定），
  但**只翻转 `fp16` 归约顺序**（与实现改动无关的噪声级扰动），对 `fp32` 真值的 SSIM 就从 `0.9748`
  飘到 `0.9795` —— `min_ssim = 0.98` 这条门限本身就落在判据噪声带里。所以出图 SSIM 用来发现
  量级错误（0.3 那种），**"实现对不对"必须靠算子级逐位对拍**（`python scripts/deep_block.py verify`）。
  `fused_kernels` 正是按这个标准做的：开/关它，出图**逐像素相同**。
- **Latent `relL2` 仅作诊断**：扩散采样会放大每步微小差异（1 forward 约 `2.7e-2`，9 步约 `8e-2`），实现正确性应通过单层 GEMM 误差（`volta-t2iopt microbench gemm-error`，量级 `1e-4`）验证。
- **VAE 与 Profiler 隔离计时**：直接包住 `vae.decode` 统计解码耗时；Profile 时同时记录带 profiler 与干净 forward 耗时，避免将 profiler 伪造的空转误判为真实瓶颈。
- **预热 + 重复 + 硬件留痕**：默认 `--warmup 1 --repeats 3` 报中位数与相对标准差（RSD），同时记录 GPU 时钟/温度/功耗/降频位与软件栈开关，详见 [`docs/BENCHMARKING.md`](docs/BENCHMARKING.md)。

### 复现命令

```bash
# 基线与优化档对拍（分进程运行，避免显存状态互相污染）
volta-t2iopt validate --preset noop      --size 1024 --steps 9 --tag base
volta-t2iopt validate --preset v100_sm70 --size 1024 --steps 9 --tag opt \
  --baseline results/val_z-image-turbo_noop_1024_9step_base

# 生成 fp32 真值参考（512² / 2 步，适配 32 GB 显存）
volta-t2iopt validate --preset noop --path /path/to/z-image-turbo \
  --size 512 --steps 2 --tag f32ref

# 4 档 × 3 分辨率 Profile 矩阵（每格独立子进程）
volta-t2iopt matrix --presets noop s2 s3 v100_sm70 --sizes 512 768 1024 --steps 2

# 9/36/72/144/200 多步数对比基准与趋势图生成（支持断点续跑）
./scripts/bench_steps.sh
python -m volta_t2iopt.analysis.plot --mode steps --dir results \
  --out docs/assets/bench_v100_steps_scaling.png --steps-list 9 36 72 144 200 --tag steps
```

---

## 文档索引

| 文档 | 内容 |
|---|---|
| [`docs/ENGINE.md`](docs/ENGINE.md) | Volta T2I 推理引擎架构、Python SDK、HTTP API 参考与 Docker 部署指南 |
| [`example/README.md`](example/README.md) | 8 个渐进式可运行案例（含零模型权重引擎体验、HTTP 服务与自定义 `ModelAdapter`） |
| [`docs/DESIGN.md`](docs/DESIGN.md) | 分层架构、Pass 契约、计时/验收口径，以及新增模型/Pass 指南 |
| [`docs/BENCHMARKING.md`](docs/BENCHMARKING.md) | 基准测试协议：预热/重复/中位数、GPU 状态留痕与边界说明 |
| [`docs/EVIDENCE.md`](docs/EVIDENCE.md) | V100 实测记录、选型依据与历史踩坑总结 |
| [`docs/OPTIMIZATION_PLAN.md`](docs/OPTIMIZATION_PLAN.md) | 分阶段优化方案与逐项收益/否决账本 |
| [`docs/PROFILE_RESULTS.md`](docs/PROFILE_RESULTS.md) | 4 档 × 3 分辨率 Kernel / 逐层激活 / 微基准完整快照 |
| [`docs/MIGRATION.md`](docs/MIGRATION.md) | 从早期脚本重构至 `volta_t2iopt` 的命令对照与口径修复记录 |

---

## 已知边界与路线图

- **已验证硬件范围**：真机实测目前仅覆盖 Tesla V100（`sm_70`）；Ampere+ 设备的自动跳过策略由单元测试覆盖。
- **适用模型范围**：面向基于 `diffusers` 且主干使用标准 `nn.Linear` 的扩散模型；自定义融合 Linear Kernel 或非 `diffusers` 管线暂不适用。
- **`fused_kernels` 的边界**：依赖 Triton（首张图会有约 `1 s` 的 JIT 编译，之后常驻；`bench` 的 warmup 轮会吸收）；`HybridLinear` 要求输入连续、`RMSNorm` 要求末维 ≤ 4096，不满足时自动退回 PyTorch 路径。RMSNorm 的方差/`rstd` 有意留在 torch（省下它就能拿 11× 而不是 2.2×，但归约顺序一换就不再逐位等价）。
- **已否决方向**：CUDA Graph 已通过无 profiler 实测否决（真实 GPU 空转 ≈ 0%，无收益上限）。
- **后续方向（未实现，且已判定投入产出比不划算）**：GEMM 已到同形状纯 matmul 下限（`18~19.5 TFLOPS`，`cublasLt` 实测无差）、attention 已是 cutlass FMHA（`~17 TFLOPS` 有效值），剩余元素级只有 `rope 1.5 + silu-mul 0.9 ms/block`（合计 < `80 ms/forward`，约 2%）。真正的下一页是算法层（更少步数 / 更低分辨率）或自写融合注意力 kernel。

---

## 开发与测试

```bash
# 运行全量 CPU-only 单元测试（118 个用例）
pytest -v

# 运行单项微基准（需要 CUDA GPU）
volta-t2iopt microbench gemm
volta-t2iopt microbench prescale
volta-t2iopt microbench attention
```

如需接入新扩散模型或新增优化 Pass，请参考 [`docs/DESIGN.md`](docs/DESIGN.md) 中的适配器协议与 Pass 检查清单。
