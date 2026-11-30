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
| FLUX.2-klein-4B 等现代 DiT | 大概率同为 `bf16`-native | 未测 | 若裸 `fp16` 溢出，`bf16` 下约需 ~40 s |
| Qwen-Image-2.1 / FLUX.2-dev / Krea-2 | 显存不足 | — | 权重/运行需求 30.7 / 108 / 33 GiB |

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
