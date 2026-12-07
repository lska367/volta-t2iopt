# V100 文生图实测记录（Evidence）

> ← 返回 [README](../README.md) · 相关文档：[优化方案](OPTIMIZATION_PLAN.md) · [Profile 快照](PROFILE_RESULTS.md) · [迁移记录](MIGRATION.md)

> [!NOTE]
> **历史实测档案（2026-11-12，脚本时代）**：本文保留原始实测数字与问题排查结论；原 `t2i/*.py` 脚本已重构为 `volta_t2iopt` 库（命令对照见 [迁移记录](MIGRATION.md)），产物路径已统一更新为 `results/`。最新的多轮中位数基准数据请参考 [README](../README.md#实测数据与复现)。

- **测试环境**：Tesla V100-PCIE-32GB（`sm_70`）、CUDA 12.9、PyTorch `2.8.0+cu128`、diffusers `0.42.1`
- **核心结论**：**在 V100 上模型是否可用，不取决于参数量，而取决于模型是否为 `bf16`-native。**

---

## 1. Z-Image-Turbo（6B DiT，Apache-2.0）

### 1.1 直接 `fp16` 崩溃：注意力输出投影溢出

```text
noise_refiner.0.attention.norm_q    max 5.8        ← qk-norm 后正常
noise_refiner.0.attention.to_out.0  max inf        ← 输出投影累加超过 65504
noise_refiner.0.attention_norm2     max nan        ← 残差流已污染，后续全 nan
```

原因链：`t_embedder(t * t_scale)` 中 $t \in [0, 1000] \times 1000 = 10^6$ 超出 `fp16` 上限（此处可通过 `timestep.float()` 修复）；但**注意力输出投影本身**在 `fp16` 下即会溢出（注意力输出量级约 `400`，在 3840 维累加后超过 `65504`）。这是动态范围不足导致的硬失败，无法通过调参规避。

### 1.2 `bf16` 基线（V100 上回退为 `fp32` 模拟）

| 分辨率 | 步数 | 总耗时 | 每 Forward | VAE（直测） | 峰值显存 |
|---|---:|---:|---:|---:|---:|
| `1024²` | 9 | **227.4 s** | 24.68 s | 5.26 s | 17.6 GiB |
| `1024²` | 5 | 126.5 s | 24.24 s | 5.26 s | 17.6 GiB |
| `768²` | 9 | 117.7 s | 12.76 s | 2.87 s | 15.1 GiB |

> [!IMPORTANT]
> 「每 Forward」按 `(总耗时 - VAE) / 步数` 计算。早期记录中的 `vae_s = 30.5 s` 属于错误口径：当时用 `总耗时 - callback 间隔之和` 估算，而 `callback_on_step_end` 仅覆盖 forward 之间（`196.91 s / 24.613 s = 8.0` 个间隔），导致第 9 次 forward 漏入 VAE 桶。详见 [`PROFILE_RESULTS.md`](PROFILE_RESULTS.md#0-读这份数据前必须知道的三条口径)。

- `bf16` 出图正常（`results/zimage_bf16_1024_9.png`，RGB std `0.344`）。
- 尽管裸 `fp16` 输出 NaN，其计时依然揭示了真实算力差距：**3.63 s/forward**（`1024²`），即 `bf16` 使每步慢了 **6.8×**。
- **根因**：`bf16 @ bf16` 在 `sm_70` 上无张量核，回退至 `fp32` SIMT。实测 `4096³` 矩阵乘仅 **2.4 TFLOPS**，而 `fp16` 张量核可达 **21.5 TFLOPS**（差距约 9×）。

---

## 2. 对照模型：SDXL-Turbo（`fp16`-native）

| 分辨率 | 步数 | 总耗时 | UNet (`ms/step`) | VAE + TE | 峰值显存 |
|---|---:|---:|---:|---:|---:|
| `1024²` | 4 | **6.40 s** | 1.63 s (543 ms) | 4.78 s | 9.7 GiB |
| `512²` | 4 | 1.36 s | 0.51 s (169 ms) | 0.86 s | 7.5 GiB |

同一块 V100 上，**227.4 s vs 6.40 s（差 35×）**。其中 SDXL 的 VAE 解码占 3–4 s（`1024²` AutoencoderKL 属显存带宽密集型）。

---

## 3. 对模型选型的影响（优化前视角）

| 模型 | 原始精度可行性 | `1024²` 实测/推算 | 说明 |
|---|---|---|---|
| SDXL / SDXL-Turbo 系 | `fp16` 原生 ✅ | **6.4 s** | 速度可达交互级，但画质属上一代 |
| Z-Image-Turbo (6B) | `fp16` ❌ / `bf16` ✅ | **227 s**（优化后 **42.9 s**） | 画质优秀，原生 `bf16` 需近 4 分钟/张，经 `volta-t2iopt` 优化后可提速至 40 s 级 |
| Qwen-Image-2.1-Turbo (7B) | `bf16` 原生；**T2I 可跑，需分段加载** | **265.0 s**（优化后 **38.8 s**） | 见 [§9](#9-qwen-image-21-turbo7b单流-ditbf16-native实测2026-12-05)：17.5 GB TE 与 14 GB DiT 不能同时驻留，「显存不足」的旧判断只对整条 pipeline 成立 |
| FLUX.2-dev / Krea-2 | 显存不足 | — | 权重/运行需求 108 / 33 GiB（未测） |

---

## 4. 复现命令

```bash
# 主实验：Z-Image-Turbo bf16 基线
volta-t2iopt bench --preset noop --size 1024 --steps 9

# 复现裸 fp16 溢出（需提供 fp16 权重目录）
volta-t2iopt bench --preset noop --path <fp16 权重目录>

# fp16-native 对照实验
volta-t2iopt bench --model sdxl-turbo
```

- 产物目录：`results/{sweep_bf16.json, zimage_bf16_*.png, sdxl_fp16_*.png}`
- 模型缓存根目录：`$VOLTA_T2IOPT_CACHE`（默认 `~/models/{z-image-turbo,sdxl-turbo}`；Z-Image 原始 transformer 为 `fp32` 存储，转为 `fp16` 约占 11.5 GiB 显存）

---

## 5. 适配踩坑记录

- `ZImagePipeline.encode_prompt` 不接受 `num_images_per_prompt`，返回 `(list[Tensor], list[Tensor])`；文本条件是**多层特征列表**而非单个 tensor，transformer 输入为 5 维 `[B, C, F, H, W]`。
- `9 steps` 实际调用次数应通过 `callback_on_step_end` 统计，不要硬编码。
- `bf16` 的 VAE 卷积在 `sm_70` 上无张量核加速（实测 `1024²` 约 `5.26 s`；早期误记为 `30.5 s`，已于 §1.2 修正），迁移至 `fp16` 后可降至 `~0.9–1.0 s` 且 SSIM 达 `0.99966`。

---

## 6. 阶段优化记录汇总（2026-11-12）

完整方案与逐项验证见 [`OPTIMIZATION_PLAN.md`](OPTIMIZATION_PLAN.md)，4 档 × 3 分辨率完整快照见 [`PROFILE_RESULTS.md`](PROFILE_RESULTS.md)。

| 阶段 | `1024²` / 9 步 | 加速比 | 核心改动 |
|---|---:|---:|---|
| 基线 (`noop`) | 228.4 s | 1.00× | `bf16`（V100 回退至 `fp32` 模拟） |
| S2 (`s2`) | 76.7 s | 2.98× | `HybridLinear`：`fp16` 权重 × `fp16` 输入 → `fp32` 累加 + **在线自适应 2 的幂预缩放** |
| S3 (`s3`) | 46.4 s | 4.92× | SDPA 输入转 `fp16` → 命中 `fmha_cutlassF_f16_sm70` |
| S4 (`v100_sm70`) | 42.3 s | 5.40× | VAE 解码转 `fp16`（`5.26 → 1.02 s`，对 `bf16` SSIM `0.99966`） |
| S5 (`+fused_kernels`) | **36.48 s** | **6.28×** | 点算子融合：`HybridLinear` 预缩放/反缩放 + RMSNorm（逐位等价，详见 §8） |

> 质量验证：对 `fp32` 真值 SSIM 达到 **0.982**，高于 `bf16` 基线的 **0.968**（`fp16` 10 位尾数优于 `bf16` 8 位尾数）。

```bash
# 一次性构建离线缓存（bf16 权重 + 固定 prompt 文本条件）
volta-t2iopt cache all

# 基线与优化档对拍及门限判定
volta-t2iopt validate --preset noop      --size 1024 --steps 9 --tag base
volta-t2iopt validate --preset v100_sm70 --size 1024 --steps 9 --tag opt \
  --baseline results/val_z-image-turbo_noop_1024_9step_base

# 一键回退至 bf16 基线（旧 T2I_HYBRID=0 的等价命令）
volta-t2iopt bench --preset noop
```

---

## 7. 长步数稳定性与线性扩展补充实测（2026-11-29，`9–200 steps`）

在完成工程化重构后，使用 [`scripts/bench_steps.sh`](../scripts/bench_steps.sh) 在同一块 Tesla V100-PCIE-32GB 上以统一协议（`1024×1024`、`warmup=1, repeats=3`、`--gpu-samples 1`、`torch 2.8.0+cu128` / `CUDA 12.8` / `cuDNN 91002`）对 `9 / 36 / 72 / 144 / 200` 步进行了完整压测：

| 步数 | `noop` 端到端 (s) | `v100_sm70` 端到端 (s) | 加速比 | `v100_sm70` 每 Forward (ms) | RSD | 显存 Alloc/Resv (GiB) | vs `bf16` SSIM / PSNR |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 9 | 229.03 | **42.73** | **5.36×** | 4607 | ±0.20% | 14.10 / 17.50 | 0.9777 / 34.15 dB |
| 36 | 902.40 | **168.95** | **5.34×** | 4668 | ±0.11% | 14.10 / 17.50 | 0.9700 / 31.52 dB |
| 72 | 1799.43 | **337.29** | **5.33×** | 4672 | ±0.04% | 14.10 / 17.50 | 0.9835 / 33.30 dB |
| 144 | 3593.87 | **675.41** | **5.32×** | 4684 | ±0.05% | 14.10 / 17.50 | 0.9941 / 40.77 dB |
| 200 | 5008.49 | **944.08** | **5.31×** | 4715 | ±0.02% | 14.10 / 17.50 | 0.9929 / 39.49 dB |

> **口径**：本节是 S5（`fused_kernels`）之前的实测。S5 每 forward 固定省 `640 ms`（与步数无关），
> 所以各行按 `−640 ms × steps` 校正；9 步已复测为 `36.48 s / 3955 ms`。见 §8。

- **结论**：多步数下显存零泄漏（恒定 `14.10 / 17.50 GiB` vs 基线 `17.60 / 27.30 GiB`），长周期连续推理无热降频失稳（最高 `70 °C`，SM 时钟 `90%–99%`），200 步单张生成从 `83.5 min` 缩短至 `15.7 min`，且无任何 `inf/nan`。完整趋势图与原始字段说明见 [README](../README.md#3-z-image-turbo-多步数扩展与长周期稳定性102410249200-stepsnoop-vs-v100_sm70) 与 [基准测试协议](BENCHMARKING.md)。

---

## 8. S5 点算子融合实测（2026-11-30，`fused_kernels`）

- **环境**：Tesla V100-PCIE-32GB（`sm_70`）、`torch 2.8.0+cu128`、`triton 3.4.0`、`diffusers 0.43.0`、CUDA 12.8、cuDNN 91002
- **改动**：新增 `volta_t2iopt/runtime/kernels.py`（点算子）与 `passes/fused_ops.py`
  （替换 `HybridLinear` 的预缩放/反缩放 + `diffusers.RMSNorm.forward`）
- **硬契约**：开/关这个 pass，**出图逐像素相同**（不是"SSIM 0.99"，是 `max|Δ| = 0`）

### 8.1 同机同日 A/B（`1024²` / 9 步，`warmup=1 + repeats=3`）

| 构建 | 端到端 (s) | 每 forward (ms) | VAE (s) | 峰值显存 Alloc/Resv (GiB) | RSD | SM 时钟 |
|---|---:|---:|---:|---:|---:|---|
| `v100_sm70` − `fused_kernels` | 42.25 | 4595 | 0.89 | 14.10 / 17.50 | ±0.30% | 1290 MHz (93.5%) |
| **`v100_sm70` + `fused_kernels`** | **36.48** | **3955** | 0.88 | 14.12 / 17.31 | ±0.23% | 1260 MHz (91.3%) |

净收益 **1.16×（−5.77 s / −13.7%）**；对 bf16 基线 **6.28×**（`229.17 → 36.48 s`）。
多分辨率同步复测（`v100_sm70`，9 步）：`512²` `8.65 s / 937 ms`（6.35×）、`768²` `19.14 s / 2073 ms`（6.27×）。

### 8.2 逐算子归因（单 block @4160 token，×32 ≈ 一次 forward）

| 段 | `v100_sm70` | **+S5** |
|---|---:|---:|
| 4 个 GEMM 段（含包装） | 93.06 | **78.86** |
| attention（cutlass fmha） | 33.40 | 33.79 |
| RMSNorm ×6 | 12.76 | **6.99** |
| RoPE ×2 / silu-mul / adaLN / scale | 3.05 | 2.99 |
| **合计** | **141.6** | **123.6** |

× 32 = `3955 ms`，与端到端实测逐位吻合（`141.6 × 32 = 4530` vs 实测 4595，误差 1.4%）。
根因是两条 PyTorch 非向量化慢路径（32 MB 张量实测）：`x * 0维GPU张量` **213 GB/s**
（同数据 `x * 2.0` 是 510 GB/s）、bf16↔fp16 `direct_copy` **178 GB/s**。
融合后 `0.121 ms`（5.4×）/ `0.123 ms`（4.4×）；RMSNorm `1.82 → 0.81 ms`（2.2×）。

### 8.3 质量：逐位等价，且 `--fp32-ref` 现在真的跑 fp32

| 检查 | 结果 |
|---|---|
| 单算子 `HybridLinear` / `RMSNorm` vs 原实现 | **逐位相同**（`torch.equal` 为真） |
| 真实 pipeline 逐模块（`t_embedder` / refiner / 30 层 / final） | **全部逐位相同**，第一个不一致 = `None` |
| 端到端同种子出图（`512²`/2 步 & `1024²`/9 步） | **逐像素相同**，latent `relL2 = 0.000e+00` |
| `validate --fp32-ref`（`512²`/2 步，fp32 真值参考） | `SSIM 0.98219` → **GATE PASS**（与 S5 之前同值） |

> **口径缺口已修**：`validate --model-dtype float32 --path <fp32 目录> --preset noop` 以前**并不会真的跑 fp32**
> —— `load_optimized()` 用适配器原生精度覆盖了 preset，`prepare_conditions()` 又恒按原生精度造条件张量。
> 现在 `--model-dtype` 贯通加载与条件张量（`runtime/cache.py::pipe_model_dtype`），并且条件缓存支持
> 跨精度上转（`float32 ← bfloat16`，两侧一致不影响对拍）。本节的 `0.98219` 就是这么跑出来的。

### 8.4 三个分叉点（"看起来等价、其实不等价"）与一条判据问题

| # | 现象 | 根因 | 修法 |
|---|---|---|---|
| 1 | 单 block 只差 `2.6e-4`，但对 fp32 真值 SSIM 从 `0.9822` 掉到 `0.9748`、**踩破 0.98 门限** | 方差放进 Triton（11×）后 `tl.sum` 归约顺序与 torch 不同，`var` 差 ~1e-7，经 bf16 舍入放大 | 方差与 `rstd` 留在 torch（-4% 速度换逐位等价） |
| 2 | `t_embedder` 起整条轨迹分叉 | `unscale_cast` 的输出 dtype 取自 **bias（恒 bf16）**，慢路径却是 `out.to(x.dtype)`；而 `TimestepEmbedder` 读 `mlp[0].weight.dtype`（=**fp16**）决定输入 cast | 输出 dtype 由调用方显式传入 |
| 3 | `layers.17` 起 `relL2 4.5e-5` 分叉 | 融合 `amax` 返回 **fp32**，`x.abs().amax()` 在 bf16 上返回 **bf16**；`k = ceil(log2(amax·ratio))` 在该 dtype 里算（8 位尾数），2 的幂边界上 k 差一档 → 缩放后落进 fp16 次正规区 | `parts.max().to(x.dtype)` |

**判据问题（重要）**：同一构建重复运行 `latent relL2 = 0`（完全确定），但**只翻转 fp16 归约顺序**
（与 S5 无关的噪声级扰动）后，对 fp32 真值的 SSIM 从 `0.9748` 飘到 `0.9795`。
`min_ssim = 0.98` 因此落在判据噪声带内 —— 出图 SSIM 只能发现量级错误，不能判定 `1e-5` 级实现差异。
**"实现对不对"要靠算子级逐位对拍，这也是本 pass 最终选择"牺牲 4% 速度换逐位等价"的理由。**

### 8.5 试过但没有收益的路线

| 尝试 | 实测 |
|---|---|
| `torch.compile(mode="default" / "max-autotune-no-cudagraphs")` 包整个 block | `142.8 / 141.6 ms` vs eager `141.9 ms`（**1.00×**） |
| `torch.nn.functional.rms_norm`（torch 原生融合） | `1.79 ms` vs diffusers `1.82 ms`（等于没融合） |
| `preferred_blas_library("cublaslt")` | qkv `19.16 → 19.18`、ffn_in `33.51 → 33.87 ms` |
| 反缩放改 bf16 移位 | `0.536` vs `0.543 ms`（平） |

### 8.6 复现

```bash
python scripts/deep_block.py segments     # 逐算子账本
python scripts/deep_block.py verify       # 单 block 开/关对拍（应为 0）
python scripts/deep_block.py compile      # torch.compile 对照

volta-t2iopt bench --preset v100_sm70 --size 1024 --steps 9 --tag s5
VOLTA_T2IOPT_DISABLE=fused_kernels volta-t2iopt bench --preset v100_sm70 --size 1024 --steps 9 --tag s5_off

volta-t2iopt validate --model-dtype float32 --preset noop --path ~/models/z-image-turbo \
  --size 512 --steps 2 --tag fp32ref --warmup 1
volta-t2iopt validate --preset v100_sm70 --size 512 --steps 2 --tag s5 --warmup 1 \
  --fp32-ref results/val_z-image-turbo_noop_512_2step_fp32ref
```

---

## 9. Qwen-Image-2.1-Turbo（7B 单流 DiT，`bf16`-native）实测（2026-12-05）

- **环境**：Tesla V100-PCIE-32GB（`sm_70`）、`torch 2.8.0+cu128`、`CUDA 12.8`、`cuDNN 91002`、
  `diffusers 0.43.0`、`transformers 5.24.1`；模型 `Qwen/Qwen-Image-2.1-Turbo`（ModelScope，bf16；磁盘 14.2 GB 主干 + 644 MB VAE + 17.5 GB TE）
- **协议**：`--warmup 1 --repeats 3`，每档独立子进程，中位数口径；原始数据在 `results/bench_*qwen-image-2.1-turbo*.json`
- **模型事实**（读 `diffusers` 源码确认，都是算账的前提）：
  单流 32 层 DiT、`num_attention_heads=32 × head_dim=128`、`mlp_ratio=3` 的 SwiGLU、
  `patch_size=1` 直接吃 16× VAE 的 64 通道 latent（`1024²` → `64×64=4096` token）；
  引导走 `true_cfg_scale`（默认 `1.0` = 不启用 CFG，即每步 1 次 forward）；
  `causal_condition=True` → 文本/条件图 token 的 KV 可跨步复用（`use_kv_cache=True`，第 1 步 prefill、其余只算目标图 token）；
  8 步蒸馏表 `sample_sigmas` 存在 `model_index.json` 里（不是 `scheduler_config.json`），最后一步从 `0.4146` 直接跳 `0`。

### 9.1 显存：TE 与 DiT 不能同时驻留（分段加载是硬约束，不是调优）

| 组件 | 磁盘 | 加载后驻留 |
|---|---:|---:|
| `text_encoder`（Qwen3-VL 8.7B） | 17.5 GB | 16.3 GiB VRAM（bf16，单独上卡实测） |
| `transformer`（7B DiT） | 14.2 GB | 13.9 GiB VRAM（transformer + VAE 合计） |
| 二者同时 | 32.3 GB | 30.2 GiB 权重 + `1024²` 激活 → **超过 32 GB**，且 CPU 侧仅 30 GB 内存 |

因此接入方式是两条窄路径，`cache embeds` 与 `bench` 各走一条：

- **条件构建**（`ModelAdapter.load_for_encoding`）：只加载 TE + `processor`，**不加载 DiT/VAE**。
  实测加载 `9.0 s`、`16.3 GiB`，编码 5 条固定 prompt `4.9 s` → `1.5 MiB` 条件缓存。
  若沿用默认的「整条 pipeline 加载」，会同时把 14 GB DiT 搬上卡、把 17.5 GB TE 搬进 30 GB 内存（swap），纯浪费。
- **推理**：只加载 transformer + VAE（`13.9 GiB`，`11.9–12.7 s`），条件从缓存读（`prep_ms ≈ 10 ms`）。

### 9.2 `bf16` 基线 vs `fp16` 优化（`1024²` / 8 步）

| Preset | 端到端 (s) | 端到端加速 | 每 Forward (ms) | Forward 加速 | 离散度 (RSD) | VAE (s) | 峰值显存 Alloc/Resv (GiB) | n |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `noop`（原生 bf16） | 265.01 | 1.00× | 31894 | 1.00× | ±5.16% | 8.81 | 24.10 / 26.80 | 3 |
| **`v100_sm70`** | **39.60** | **6.69×** | **4732** | **6.74×** | ±3.26% | **1.74** | **20.20 / 22.00** | 3 |
| 同档静默重测（`_rerun`） | **38.82** | **6.83×** | **4638** | **6.88×** | ±0.19% | 1.71 | 20.20 / 22.00 | 3 |

> 两个 `v100_sm70` 行不是重复劳动：A/B 那次的第 3 轮撞上热漂移（`4728/4732/5065 ms`，RSD ±3.26%），
> `_rerun` 是冷却后单独复测（`4624.8/4638.4/4646.5 ms`，RSD ±0.19%）。对外引用建议用 `6.7–6.9×`。
> `noop` 的 ±5.16% 同源：单次 forward 约 `30 s`，长跑必然被 `hw_slowdown / hw_power_brake` 降频位拖出几个百分点。

- **Pass 全部命中**：`hybrid_linear` 232 个 `nn.Linear`、`attn_fp16` 62 处 `dispatch_attention_fn` 引用、
  `decoder_fp16` 238 个 VAE 子模块（加载时即 fp16，pass 报 no-op）、`fused_kernels` 生效。
- **显存同时下降 3.9 GiB**（24.10 → 20.20 GiB）：`bf16` 下 DiT 走 `fp32` SIMT 会产生 `fp32` 中间量，`fp16` 张量核路径没有。
- **质量**：`validate --baseline <noop>` → **SSIM 0.99075 / PSNR 37.73 dB**（`mean|Δ| = 0.0046`）；
  与 Z-Image 同样的口径问题在此适用：fp16 的 10 位尾数优于 bf16 的 8 位，两条数值路径的分叉不等于画质回归。
  （`fp32` 真值参考跑不了：7B × fp32 = 28 GB，加激活超过 32 GB。）

### 9.3 归因：GEMM 已到这张卡的可达上限

两条独立口径（都落盘，可复跑）：

1. **模块级 CUDA event**（`python scripts/phase_qwen21.py --preset v100_sm70 --size 1024 --steps 8`）——
   绝对值可用，不挂 profiler，`1024² / 8 步` 去噪墙钟 `36.28 s`：

| 段 | 耗时 | 调用 | 占去噪 |
|---|---:|---:|---:|
| `linear(total)`（全部 GEMM） | 24.42 s | 1856 | 67.3% |
| `attn(total)` | 18.59 s | 256 | 51.2% |
| ↳ 其中 `sdpa` | 9.31 s | 288 | 25.7% |
| ↳ 其中 `prepare_qkv`（4 投影 + qk-norm + RoPE） | 7.31 s | 256 | 20.1% |
| `mlp(total)` | 16.67 s | 256 | 46.0% |
| `rmsnorm(q/k)` | 0.58 s | 512 | 1.6% |

2. **`profile` 的 kernel 分类**（`results/profile_v100_sm70_qwen-image-2.1-turbo_1024.json`）——
   占比可用、绝对值被 profiler 抬高（同一次 run：profiler `6064 ms` vs 干净 `4547 ms`）：

| 分类 | 单次 forward (ms) | 占比 |
|---|---:|---:|
| `gemm` | 2942 | 64.0% |
| `attn`（cutlass fmha） | 1128 | 24.5% |
| `elt`（norm/RoPE/转换/残差） | 473 | 10.3% |
| `other` | 55 | 1.2% |

与 FLOPs 对账（`1024²` / 8 步，FLOPs 由 `scripts/phase_qwen21.py` 按模块形状累加，不写死）：

| 项 | 8 步合计 FLOPs | 实测 | 达到 | 本卡可达上限 |
|---|---:|---:|---:|---:|
| GEMM（注意力 4 投影 + SwiGLU 3 矩阵 + `img_in`/`proj_out`，32 层） | 466 TFLOP | 24.42 s | **19.1 TFLOPS** | 19.1–19.8（`cublas`，同机微基准） |
| SDPA（32 头 × 4096 q × 4141 kv × 128d） | 71.1 TFLOP | 9.31 s | 7.6 TFLOPS | 同上（`mem-efficient` 内核上限） |

GEMM 上限的同机微基准（`torch.matmul`，`4096³` / `4096×4096×12288` / `4096×12288×4096`，warmup 25 轮）：
**19.1–19.8 TFLOPS**（`bf16` 2.5、`fp32` 3.1；`cublas` 与 `cublasLt` 同值，`allow_fp16_reduced_precision_reduction`
开/关也同值）。即 **GEMM 段已经等于这张卡 `cublas` 的可达上限**，`hybrid_linear` 的预缩放/反缩放
（每层一次 `amax` 归约 + 两次向量化往返）合计只占 `0.7 s / 24.4 s`——每层多一次归约的代价在这里可以忽略。

结论：**这个模型在 V100 上就是 GEMM-roofline bound**。剩下的天花板只有两块：
注意力内核效率（§9.4，sm_70 没有更好的可用内核；`7.6 / 19.1` 差出的 `≈5.6 s` 就是全部可追空间）
与 ~10% 的 elementwise 尾巴。

### 9.4 注意力内核审计：sm_70 上没有更好的选择（已逐个实测）

形状 `q=(1,4096,32,128)`、`kv=(1,4141,32,128)`、fp16，单层单步（278 GFLOP）：

| 方案 | 耗时 | 吞吐 | 结论 |
|---|---:|---:|---|
| `diffusers` 默认 → `SDPBackend.EFFICIENT_ATTENTION`（`fmha_cutlassF_f16_32x128_rf_sm70`） | **32.7 ms** | **8.4 TFLOPS** | 当前采用 |
| `_native_cudnn` | — | — | `cuDNN MHA only supports sm80–sm121`，直接报 no kernel |
| `_native_math` | 159.6 ms | 1.7 TFLOPS | 4.9× 慢 |
| `flex_attention` + `torch.compile`（Triton） | 1670–3035 ms | 0.1–0.2 TFLOPS | `BLOCK_M=64/128,D=128` 直接 `OutOfMemory: triton_tem_fused`，降块后慢到不可用 |
| 自写 Triton FA2（`BLOCK_M×BLOCK_N = 64×64 / 64×32 / 32×64 / 128×32`） | 474–3793 ms | 0.1–0.6 TFLOPS | 结果正确（`max|Δ| 1e-4`），但 **Triton 在 sm_70 上不给 `tl.dot` 发 HMMA**，退化成 FP32 SIMT |
| `flash-attn` / `xformers` | — | — | 未安装；`flash-attn` 要求 sm80+，`xformers` 的 mem-efficient 与 PyTorch 内置是同一份 cutlass 内核 |

也就是说 `attn_fp16` 已经是 sm_70 上的最优解：**137.5 → 30.1 ms**（Z-Image 形状）与这里
`math → efficient` 的 4.9× 是同一件事。要在 V100 上再快，只能自己写 mma.884 的 CUDA 内核（不在本库范围）。

### 9.5 VAE 解码：`fp16` 是唯一有效开关，cudnn 调优无效

`(1,64,1,64,64)` → `1024²`，单次解码：

| 配置 | 耗时 | 说明 |
|---|---:|---|
| `bf16`（基线） | 8.52 s | 五倍于 fp16 |
| **`fp16`（`decoder_fp16`）** | **1.66 s** | 46 个 conv 占 1.22 s，`copy_` 0.19 s，dtype 转换 0.08 s |
| `fp16` + `torch.backends.cudnn.benchmark=True` | 1.67 s | 无变化（cuDNN 启发式已选到同一批 kernel） |
| `fp16` + `channels_last` | 2.37 s | 更差（cuDNN 内部本就按 NHWC 跑，外部换布局只多两次转置） |
| pipeline 内实测（`1024²`/8 步） | 1.71 s | 占端到端 4.4%；`768²` `0.95 s`、`512²` `0.41 s` |

这个 VAE 是 64 通道、16× 下采样的视频 VAE（`QwenImage21CausalConv3d` 实际按 2D 卷积跑单帧），
比 Z-Image 的 VAE 重一倍（`1.71 s` vs `0.88 s`），与「解码属带宽密集型」的既有结论一致。

### 9.6 少步数：必须从蒸馏表里抽，不能换线性表（step 4/6 实测）

Turbo checkpoint 的 `sample_sigmas` 是蒸馏出来的轨迹，特征是「前段平坦、最后一步 `0.4146 → 0`」。
早先的实现在步数不等于 8 时直接 `np.linspace(1, 1/steps, steps)`，收尾项变成 `0.25`（4 步）——
模型训练里从没走过这段。现在改为**从官方表等距抽取**（首尾必选），同种子对比 8 步参考图：

| 步数 | sigma 来源 | 端到端 (s) | 每 Forward (ms) | vs 8 步 SSIM | vs 8 步 PSNR |
|---:|---|---:|---:|---:|---:|
| 4 | `linspace(1, 1/4)`（旧） | 19.98 | 4574 | 0.6744 | 17.18 dB |
| 4 | **官方表等距抽取（新）** | **19.89** | **4543** | **0.8941** | **23.68 dB** |
| 6 | `linspace(1, 1/6)`（旧） | 29.32 | 4604 | 0.6826 | 17.59 dB |
| 6 | **官方表等距抽取（新）** | **29.22** | **4588** | **0.9595** | **29.42 dB** |

- **零成本质量收益**：延迟不变（每 forward 由 4096 token 的 GEMM 决定，与步数无关），SSIM 提升 **+0.22 / +0.28**。
- 判据口径：这里是「同一模型、更少步数」的自比，不适用 `min_ssim=0.98` 门限（diffusion 少走几步必然分叉），
  但 6 步 `0.9595 / 29.42 dB` 已足以支撑「要快 1/4 就砍到 6 步」的工程决策。
- 步数多于 8 时按官方表线性补点（`np.interp`）。**这不代表质量更好**：蒸馏只有 8 步，多出来的步只是把同一条 β 曲线切细。

### 9.7 分辨率与步数扫描（`v100_sm70`）

| 分辨率 | token 数 | 每 Forward (ms) | s/forward/1k token | 端到端 (s) | VAE (s) | 峰值显存 Alloc/Resv (GiB) | RSD | n |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `512²` | 1024 | 1034 | 1.01 | 8.69 | 0.41 | 15.50 / 16.00 | ±0.17% | 3 |
| `768²` | 2304 | 2372 | 1.03 | 19.93 | 0.95 | 17.50 / 18.60 | ±0.17% | 3 |
| `1024²` | 4096 | 4638 | 1.13 | 38.82 | 1.71 | 20.20 / 22.00 | ±0.19% | 3 |

单 token 成本随分辨率 **超线性**上涨（1.01 → 1.13 ms/token）：GEMM 与 token 数线性，
但 SDPA 是 `O(n²)`（`4096` token 时占一次 8 步生成的 25.7%）。`1024²` 是官方默认档，`768²` 是这块卡上的性价比档（`1024²` 的一半时间、72% 线性尺度）。

### 9.8 复现命令

```bash
# 1) 条件缓存（只加载 17.5 GB 的 Qwen3-VL，不碰 14 GB DiT）
volta-t2iopt cache embeds --model qwen-image-2.1-turbo

# 2) A/B（分进程，避免显存状态互相污染）
volta-t2iopt bench --model qwen-image-2.1-turbo --compare noop v100_sm70 \
  --size 1024 --steps 8 --warmup 1 --repeats 3 --tag ab --markdown

# 3) 质量门限（对 bf16 基线）
volta-t2iopt validate --model qwen-image-2.1-turbo --preset v100_sm70 \
  --size 1024 --steps 8 --warmup 1 --tag q \
  --baseline results/bench_qwen-image-2.1-turbo_noop_1024_8step_ab

# 4) 算子归因 / 分辨率步数扫描
volta-t2iopt profile --model qwen-image-2.1-turbo --preset v100_sm70 --size 1024 --steps 2 --no-layers
volta-t2iopt bench --model qwen-image-2.1-turbo --preset v100_sm70 --sizes 512 768 1024 --steps 8 \
  --warmup 1 --repeats 3 --skip-existing
volta-t2iopt bench --model qwen-image-2.1-turbo --preset v100_sm70 --size 1024 \
  --steps-list 4 6 8 --warmup 1 --repeats 3 --skip-existing

# 5) 分阶段归因（CUDA event，不挂 profiler；§9.3 的绝对值来自这里）
python scripts/phase_qwen21.py --preset v100_sm70 --size 1024 --steps 8

# 6) 参考图条件（TI2I）：TE 只跑一次，之后推理不加载 TE
volta-t2iopt cache cond --model qwen-image-2.1-turbo \
  --image ~/models/qwen-image-2.1-turbo/assets/turbo-boat-input.png \
  --prompt "$(cat edit_prompt.txt)" --size 1024
volta-t2iopt bench --model qwen-image-2.1-turbo --preset v100_sm70 \
  --cond ~/models/qwen-image-2.1-turbo-cache/cond/cond_<sha>.pt \
  --size 1024 --steps 8 --warmup 1 --repeats 3 --tag edit2
volta-t2iopt infer --model qwen-image-2.1-turbo --preset v100_sm70 \
  --cond ~/models/qwen-image-2.1-turbo-cache/cond/cond_<sha>.pt --size 512 --steps 8

# 7) CFG 消融（负向条件来自 cache embeds）
volta-t2iopt bench --model qwen-image-2.1-turbo --preset v100_sm70 \
  --size 1024 --steps 8 --guidance 4 --warmup 1 --repeats 3 --tag cfg4

# 8) torch.compile 是否有收益
python scripts/compile_qwen21.py
```

### 9.9 已知边界

- **TE 不能与 DiT 同驻**：想省掉条件缓存那一次编码（实测 `9.0 s` 加载 + `4.9 s` 编码），
  就得同时把 30.2 GiB 权重放进 32 GB 卡上，不可行。参考图条件同理走离线（§9.10.1）。
- **参考图与 CFG 不能同时用**：缓存的负向条件没有对应参考图的视觉上下文，两路 token 布局
  会错位，代码里显式报错（§9.10.2）。
- **`run_img2img`（strength 型图生图）对 Qwen 不适用**：参考图是条件 token 而非初始 latent，
  引擎侧会报错并指向 `cache cond`，不会静默降级。
- **`torch.compile` 无收益**：`1.00×`，`reduce-overhead` 直接失败（§9.10.3）。
- **`fp32` 真值参考跑不了**：7B × fp32 = 28 GB，加激活超过 32 GB；质量口径只能用
  「vs bf16 基线」（§9.2）并显式说明这不是回归。
- **绝对数字受降频位影响**：全程 `hw_slowdown / hw_power_brake` 置位、满载 `SM 1230–1372 MHz`、
  `功耗 47–83 W`（仅为 250 W 上限的 19–33%）。
  这台机器上 `fp16` GEMM 上限就是 `19–20 TFLOPS`（历史记录同样是 `21.5 TFLOPS`），所以「GEMM 到顶」的结论对本卡成立，
  **不能外推成「V100 只有 20 TFLOPS」**。

### 9.10 参考图条件（TI2I）、CFG 与 `torch.compile` 实测（补齐 §9.9 的未做项）

#### 9.10.1 参考图当条件：离线编条件，推理不加载 TE

Qwen-Image-2.1 的参考图不是 strength 型初始 latent，而是**额外的条件 token**：
文本侧的视觉上下文由 17.5 GB 的 Qwen3-VL 产生，VAE 再把同一张图编成前置 latent。
TE 与 DiT 不能同驻（§9.1），所以接入方式是「离线编条件 + 在线只跑 DiT」：

```bash
volta-t2iopt cache cond --model qwen-image-2.1-turbo --image turbo-boat-input.png \
  --prompt "Create a photorealistic photograph of the motor yacht from the input sketch, ..." \
  --size 1024
# → ~/models/qwen-image-2.1-turbo-cache/cond/cond_b2b5405fcb4e0d61.pt（10.13 MiB，含参考图 PNG）
volta-t2iopt bench --model qwen-image-2.1-turbo --preset v100_sm70 \
  --cond <该文件> --size 1024 --steps 8 --warmup 1 --repeats 3
```

| 指标 | 纯文本（`portrait`，45 token 前缀） | 含参考图（1139 token 前缀） |
|---|---:|---:|
| 每 forward (ms) | 4638 | **6227**（+34%） |
| 端到端 (s) | 38.82 | **51.47** |
| VAE (s) | 1.71 | 1.65 |
| 峰值显存 Alloc/Resv (GiB) | 20.20 / 22.00 | 22.30 / 24.70 |
| 条件构建一次性成本 | 4.9 s / 1.6 MiB（5 条 prompt） | **62 s / 10.1 MiB**（视觉塔 4104 patch） |

- 性能账对得上：前缀 1139 + 目标 4096 = 5235 token（+26%），实测 +34%，多出来的部分是
  SDPA 的 `O(n²)` 与条件 token 的 KV 拼接。
- 效果：官方示例那张游艇草图在 `1024²` 下被重绘成照片（黑船体 / 白色上层建筑 / 黄色烟囱 /
  海面反光），与官方 demo 语义一致。
- `512²` 下跑同一份条件（条件仍按 `output_resolution=1024` 编码）：`19.02 s` / `2328 ms/fwd` / `17.5 GiB`。

**三个只有实测才会知道的坑**（都已在代码里注释）：

1. **必须 `torch.inference_mode()`**：不关 autograd 时，`1024²` 参考图那次视觉塔 forward
   要额外 14 GiB 激活，直接 OOM（关掉后峰值 19.1 GiB）。
2. **先按 `output_resolution²` 面积缩放**：直接把 3200×1120 原图塞进视觉塔 = 1.8 万 patch token，
   一次注意力要 11.7 GiB。
3. **参考图必须是 RGBA**：这个 VAE `in_channels = 4`，而 `VaeImageProcessor` 的
   `do_convert_rgb=False` 原样保留通道数 —— RGB 图变 3 通道后 VAE encode 形状不匹配。
   同时 pipeline 会把 alpha 合成到白底后**只给视觉塔**，VAE 仍读 4 通道。
4. **`output_resolution` 必须跟条件一起存**：`image_pad_mask` 的槽位数由它决定
   （每槽 = 2×2 个 latent token）。按目标分辨率重算会让掩码与 latent 序列错位
   （实测报错 `value tensor of shape [1996, 4096] cannot be broadcast`）。

#### 9.10.2 CFG（`true_cfg_scale > 1`）：双倍时间换构图变化，不是质量增益

负向条件随 `cache embeds` 一起编码（`__negative__`，`" "`，9 token，只多 0.5 s），
`run()` 在 `gs > 1` 时自动取用；`bench/validate --guidance` 可直接复现。

| 配置 | 每 forward (ms) | 端到端 (s) | vs gs=1 SSIM / PSNR | 峰值显存 |
|---|---:|---:|---:|---:|
| `gs = 1.0`（官方，无 CFG） | 4638 | 38.82 | — | 20.20 GiB |
| `gs = 4.0`（负向 `" "`） | 9079（1.96×） | 74.31（1.91×） | 0.7002 / 17.80 dB | 20.20 GiB |

每步 2 次 forward（正向 + 负向），开销就是账面上的 ~2×。图像本身仍然合理，但构图与
`gs=1` 明显分叉（SSIM 0.70），没有可观测的质量提升 —— 这与「Turbo checkpoint 是 CFG-free
蒸馏」一致，默认保持 `1.0`。参考图条件与 CFG **不能同时用**（缓存的负向条件没有对应参考图的
视觉上下文，注入同一个 `image_pad_mask` 会让两路 token 布局错位），代码里显式报错。

#### 9.10.3 `torch.compile`：1.00×，且 `reduce-overhead` 直接失败

`python scripts/compile_qwen21.py`（`512²` / 2 步，V100）：

| 模式 | 每 forward (ms) | 相对 eager |
|---|---:|---:|
| eager（`v100_sm70`） | 1017.6 | 1.00× |
| `mode="default"` | 1019.7 | **1.00×** |
| `mode="max-autotune-no-cudagraphs"` | 1019.6 | **1.00×** |
| `mode="reduce-overhead"`（CUDA graph） | — | **失败**：`operation failed due to a previous error during capture` |

原因不是"编译没生效"：inductor 明确警告 **不支持 complex 算子**，而 RoPE 走
`torch.view_as_complex`，图在这里被切断，前后两端都退回 eager；`reduce-overhead` 在
capture 阶段就报错（`dynamic_func` 反复重编译后 capture 失败）。与 Z-Image 上
`torch.compile` 包 block 的 `1.00×`（§8.5）同一结论：**这个模型不需要 compile**。

### 9.11 在线服务：4-bit TE 常驻（2026-12-06）

§9.1 的硬约束是「TE 17.5 GB + DiT 14.2 GB 不能同驻」，于是前面所有结果都建立在
**离线条件**（固定 prompt）上。在线服务要求任意 prompt，所以必须让两者同时驻留 ——
唯一可行的路是把 TE 压到 4-bit。

#### 9.11.1 先说「有没有更小的蒸馏模型」：没有，能压的只有步数和精度

在 Hugging Face / ModelScope 上把 Qwen-Image-2.1 家族扫了一遍（2026-12-06）：

| 类型 | 代表仓库 | 参数量 | 体积 | 在本机（sm_70）能否在线跑 |
|---|---|---:|---:|---|
| 官方 Turbo | `Qwen/Qwen-Image-2.1-Turbo` | 7B DiT + 8.7B TE | 14.2 + 17.5 GB | 需 TE 量化（本节方案） |
| 官方基座 | `Qwen/Qwen-Image-2.1` | 20B | ~40 GB | ❌ 权重就放不下 |
| 步数蒸馏（LoRA） | `lightx2v/Qwen-Image-2.1-Lightning`(4 步)、`-Lightning-v2-RL`、`linoyts/Qwen-Image-2.1-DMD2-2steps`(2 步)、`Viggle/...-viggle-turbo`(6 步) | **不变（7B/20B）** | LoRA 0.06–0.64 GB | 只减 forward 次数，不减参数量 |
| 精度量化 | `Viggle/...-6step-{int8,fp8}`(6.7 GB)、`-Q4_K_M`(4.0 GB)、`nunchaku-lite-int4`、`unsloth/...-GGUF` | 不变（7B） | 4.0–6.8 GB | int8 需 sm_75+；fp8 无 sm_70 算力；GGUF/int4 需另一套运行时（stable-diffusion.cpp / nunchaku） |
| 「PE」系列 | `Qwen/Qwen-Image-2.1-PE-T2I/-I2I`、`ML-Intern-lab/...-Pocket-2B` | 17.5 GB / 3.5 GB | — | **是 prompt 改写模型，不是图像模型** |

结论：**没有比 7B 更小的 Qwen-Image-2.1 蒸馏主干**（社区做的全是步数蒸馏与量化）。
所以「在线」只能靠两件事：**步数**（8 → 2/4，需要额外 LoRA，质量待验证）与
**TE 精度**（17.5 GB → 5.96 GiB，本节采用）。

#### 9.11.2 实现：4-bit TE 常驻 + 「先打补丁、后挂 TE」的加载顺序

`volta-t2iopt` 新增能力（无新依赖之外的 hack，用 `bitsandbytes` 的 nf4）：

```bash
volta-t2iopt serve --config configs/engine_qwen21_v100.toml --port 8000
# 等价于
volta-t2iopt serve --model qwen-image-2.1-turbo --preset v100_sm70 --te-quant nf4
```

| 项 | 原生 TE | nf4 TE |
|---|---:|---:|
| TE 显存 | 16.3 GiB | **5.96 GiB** |
| TE + DiT + VAE 驻留 | 30.2 GiB（放不下） | **19.9 GiB** |
| 峰值（`1024²`/8 步） | — | 26.2 GiB |
| 首次量化 / 落盘后复用 | — | 15 s / **5 s** |
| 编码一条新 prompt | — | **0.7–3.5 s**（首条含 warmup） |

**踩到的坑（值得写进来）**：一开始把 4-bit TE 和主干一起加载，`hybrid_linear` 在把
bf16 权重换成 fp16 时有约 +50% 的瞬时峰值，被挤到 OOM；而 `OptimizationSession` 的设计是
「单点失败不影响其它 pass」，于是它**降级成跳过**、只打一行警告 —— 结果 DiT 静默退回 bf16，
每 forward `4470 → 7454 ms`（1.67× 退化），排查时只看速度还以为 4-bit TE 有副作用。
现在顺序固定为 **加载主干 → 打补丁 → 挂 TE**（`ModelAdapter.attach_text_encoder`），
并有单测锁死这个顺序（`tests/test_te_quant.py`）。

#### 9.11.3 实测（HTTP 服务，loopback）

| 场景 | 端到端 | 分解 |
|---|---:|---|
| `1024²`/8 步，**冷** prompt（需编码） | **46.1 s** | 编码 3.5 s + 去噪 35.3 s + VAE 6.0 s（首解含 init） |
| `1024²`/8 步，**热** prompt（LRU 命中） | **38.0 s** | 去噪 35.3 s + VAE 1.7 s |
| `512²`/8 步（OpenAI 兼容端点） | **9.0 s** | 编码 0.7 s + 去噪 8.3 s + VAE 0.4 s |
| 并发 2 × `512²` | 9.0 s / 17.9 s | 单卡有界 FIFO，第二个排队 |

- `bench --te-quant nf4`（1024²/8 步，n=3）：**4470 ms/forward**，端到端 38.15 s，
  条件准备 0.74 s，峰值 26.2 GiB —— 与离线条件路径（4638 ms）持平，即 TE 驻留几乎不干扰去噪。
- **质量**：4-bit TE 与原生 TE 在同 prompt/同种子下出图 `SSIM 0.9437 / PSNR 26.36 dB`
  （对比：fp16 vs bf16 主干是 0.9908）。语义一致（余弦相似度 0.94–0.95 的条件张量），
  差异是采样轨迹分叉而非画质塌陷；要「原生 TE 的质量」仍可走离线条件（§9.10.1）。
- 端点已验证：`/health`、`/v1/models`、`/v1/hardware`、`/v1/metrics`、`/v1/generate`
  （`png_bytes` / `b64_json`）、`/v1/images/generations`（OpenAI 兼容，`size="512x512"`）。

#### 9.11.4 复现

```bash
# 1) 启服务（首次会量化 TE 并落盘 ~5.9 GiB）
volta-t2iopt serve --model qwen-image-2.1-turbo --preset v100_sm70 --te-quant nf4 --port 8123 --warmup

# 2) 原生端点（返回 PNG 二进制或 b64）
curl -s -X POST http://127.0.0.1:8123/v1/generate \
  -H 'Content-Type: application/json' \
  -d '{"prompt":"a lighthouse at sunset, oil painting","width":1024,"height":1024,"steps":8,"output_type":"png_bytes"}' \
  -o out.png

# 3) OpenAI 兼容端点（任何 SDK 直接接入）
curl -s -X POST http://127.0.0.1:8123/v1/images/generations \
  -H 'Content-Type: application/json' \
  -d '{"prompt":"a red paper lantern glowing at night","size":"512x512","response_format":"b64_json"}' \
  -o out.json

# 4) 在线路径的基准
volta-t2iopt bench --model qwen-image-2.1-turbo --preset v100_sm70 --size 1024 --steps 8 \
  --te-quant nf4 --prompt "<未缓存的 prompt>" --warmup 1 --repeats 3 --tag online
```

#### 9.11.5 已知边界（在线路径）

- **4-bit TE 是有损的**（SSIM 0.94 vs 原生）：要原生质量就用离线条件（§9.10.1）。
- **启动 ~2.5 min**（冷盘加载 DiT 116 s + TE 复用 5 s）；`--warmup` 再多一次 512² 前向。
- **单卡串行**：并发请求按有界 FIFO 排队，第二个请求的延迟是第一轮的 2 倍。
- **8 步是官方档**；想更快只能用 2/4 步蒸馏 LoRA（社区版多基于 20B 基座，未验证）。
- `bnb` 的 **int8 内核要求 sm_75+**，本卡只有 nf4 可用（`--te-quant int8` 会明确报错）。
