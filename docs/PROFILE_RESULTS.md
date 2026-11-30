# Z-Image-Turbo 完整 Profile 快照（V100-PCIE-32GB / `sm_70`）

> ← 返回 [README](../README.md) · 相关文档：[优化方案](OPTIMIZATION_PLAN.md) · [基准协议](BENCHMARKING.md) · [迁移记录](MIGRATION.md)

> [!NOTE]
> **历史 Profile 档案（2026-11-12）**：本文保留 4 档 × 3 分辨率的完整实测快照。原 `t2i/*.py` 脚本已重构为 `volta_t2iopt` 库（命令对照见 [`MIGRATION.md`](MIGRATION.md)），产物路径已统一为 `results/`。各档位名（`bf16`/`s2`/`s3`/`final`）与现行 `presets/` 的对应关系见下表。

采集时间：2026-11-12 | 环境：torch 2.8.0+cu128、diffusers 0.42.1、CUDA 12.9、30 GB 内存
驱动：`volta-t2iopt matrix`（12 次采集，每格一个子进程）+ `volta-t2iopt microbench {gemm,attention,vae}`
原始数据：`results/suite_{variant}_{size}.json`（汇总，492 KB）
+ `results/traces/trace_{variant}_{size}.json.gz`（chrome trace，压缩后共 15 MB）

档位定义（也就是优化的演化线）。重构后对应 `presets/` 里的文件：

| 档位 | preset | fp16 张量核 GEMM | attention 进 fp16 | VAE 精度 |
|---|---|---|---|---|
| `bf16` | `noop` | ✗ | ✗ | bf16 |
| `s2` | `s2` | ✓ | ✗ | bf16 |
| `s3` | `s3` | ✓ | ✓ | bf16 |
| `final` | `v100_sm70` | ✓ | ✓ | fp16 |

---

## 0. 读这份数据前必须知道的三条口径

**① 只算 CUDA kernel，别用 `key_averages()`。**
它会把 `aten::*` 和它们调用的真 kernel 都算进去，重复计数。早期版本因此得出过
"单 forward CUDA 107 s"的假数（真实值 24.8 s）。正确做法是解析 chrome trace 里
`ph=X, cat=kernel` 的事件（`volta_t2iopt/analysis/trace.py`）。

**② profiler 会放大耗时和空转，所以每次都测两遍。**
同一次 run 里第 1 个 forward 挂 profiler、第 2 个不挂：

| 档位 @1024² | 挂 profiler | 干净墙钟 | 放大 |
|---|---|---|---|
| bf16 | 25421 ms | 24866 ms | +2.2% |
| final | 5072 ms | 4570 ms | +11.0% |

所以下面的"空转率"只用来看**有没有 CPU 侧瓶颈**，绝对时间一律以干净墙钟为准。

**③ 阶段拆分的坑（本次修正了一处历史错误）。**
`callback_on_step_end` 的间隔只覆盖 forward *之间*，最后一次 forward 会漏到"VAE"桶里。
旧 `sweep_bf16.json` 的 `denoise_s=196.91 / ms_per_fwd=24.613` 正好是 **8.0** 个间隔，
也就是说那 30.5 s 的 `vae_s` = 第 9 次 forward(24.6 s) + 真实 VAE(5.9 s)。
现在改成直接包住 `pipe.vae.decode` 计时（现统一由 [`volta_t2iopt/runtime/timing.py`](../volta_t2iopt/runtime/timing.py) 的 `timed_decode` 实现）。

> [!IMPORTANT]
> **修正后的基线拆账（`1024²` / 9 步，227.4 s）**：
> `9 × forward` **221.5 s**（97.4%） + VAE **5.26 s**（2.3%） + TE **0.33 s**。
> 早期记录中「VAE 占 13% / 30.5 s」系漏算末次 forward 所致，已作废。这也解释了 S4 实测仅节省 4.1 s（`46.4 → 42.3 s`）。

---

## 1. 单 forward 预算：4 档 × 3 分辨率

`kernel` 列之和 = 该 forward 的 GPU 忙碌时间；`干净墙钟` = 不挂 profiler 的一次 forward。

| 档位 | 分辨率 | token | kernel ms | gemm | attn | elt | 干净墙钟 ms | 发射次数 | 空转%(profiler) |
|---|---|---|---|---|---|---|---|---|---|
| bf16 | 1024 | 4096 | 24789.6 | 22678.1 | 550.8 | 1556.7 | **24866** | 7378 | 1.7 |
| bf16 | 768 | 2304 | 12910.3 | 11987.1 | 213.4 | 705.8 | 13082 | 7378 | 2.4 |
| bf16 | 512 | 1024 | 5923.9 | 5596.3 | 24.7 | 299.2 | 6020 | 7374 | 5.2 |
| s2 | 1024 | 4096 | 7972.3 | 5424.3 | 563.5 | 1982.3 | 7927 | 7247 | 5.1 |
| s2 | 768 | 2304 | 3547.9 | 2336.4 | 230.2 | 979.4 | 3527 | 7247 | 7.1 |
| s2 | 512 | 1024 | 1320.4 | 878.7 | 26.9 | 413.0 | 1322 | 7247 | 17.7 |
| s3 | 1024 | 4096 | 4599.7 | 3365.8† | — | 1231.8 | **4548** | 6907 | 5.4 |
| s3 | 768 | 2304 | 2441.3 | 1707.6† | — | 731.7 | 2430 | 6907 | 9.5 |
| s3 | 512 | 1024 | 1106.0 | 748.0† | — | 356.1 | 1111 | 6907 | 19.0 |
| final | 1024 | 4096 | 4598.5 | 3363.2† | — | 1233.1 | **4570** | 6907 | 5.1 |
| final | 768 | 2304 | 2445.1 | 1710.5† | — | 732.7 | 2434 | 6907 | 9.1 |
| final | 512 | 1024 | 1106.9 | 748.6† | — | 356.5 | 1104 | 6907 | 18.4 |

† s3/final 档的 attention 已进 `fmha_cutlassF_f16` 内核，被归类到 gemm（名字里没有 attention 关键字）。
按 kernel 名单独拆：`fmha` 1016 ms + `cutlass s884gemm` 2342 ms = 3358 ms。

**每档的 forward 加速比（1024²）**：bf16 → s2 **3.14×** → s3 **5.47×** → final **5.44×**（VAE 不影响 forward）。
**分辨率对加速比的影响**：1024² 3.14× / 768² 3.71× / 512² 4.55×（小分辨率下 GEMM 权重高，attention 占比低）。

**VAE 解码（同一 latent）**：bf16 5259 / 2873 / 1289 ms → fp16 1103 / 714 / 472 ms，
即 **4.77× / 4.02× / 2.73×**；峰值显存 17.62 → 14.12 GiB。

---

## 2. 瓶颈迁移：1024² 各档的 top kernel

### bf16（24866 ms forward）
| ms | 次数 | µs/次 | 类别 | kernel |
|---|---|---|---|---|
| 19741.7 | 241 | 81915.9 | gemm | `magma_sgemmEx_kernel<float, bf16, bf16>` ← bf16 无张量核，走 fp32 模拟 |
| 1456.9 | 30 | 48562.4 | gemm | `volta_sgemm_64x64_nn` ← attention 被 math 后端转 fp32 |
| 1299.0 | 30 | 43299.2 | gemm | `volta_sgemm_64x64_tn` ← 同上 |
| 518.1 | 30 | 17271.6 | attn | `cunn_SoftMaxForwardReg<float,float,float>` |
| 366.4 | 34 | 10775.5 | elt | `elementwise_kernel<128,2,gpu_kernel>`（RoPE 的 float 转换） |
| 186.1 | 342 | 544.1 | elt | `vectorized_elementwise_kernel<4, bfloat16_copy>` |

### s2（7927 ms，GEMM 换 fp16 张量核）
| ms | 次数 | µs/次 | 类别 | kernel |
|---|---|---|---|---|
| 1826.4 | 192 | 9512.7 | gemm | `cutlass_70_tensorop_f16_s884gemm` ← **我们的 GEMM** |
| 1452.8 | 30 | 48427.1 | gemm | `volta_sgemm_64x64_nn` ← attention 的 fp32 SIMT，**没动过** |
| 1404.5 | 30 | 46815.9 | gemm | `volta_sgemm_64x64_tn` |
| 545.3 | 32 | 17040.7 | gemm | `cutlass s884gemm`（第二组形状） |
| 530.3 | 30 | 17675.1 | attn | softmax |
| 365.6 | 34 | 10751.9 | elt | RoPE 的 float 转换 |

→ **attention 变成第一大头（2.86 s + 0.53 s = 43%）**，这是 S3 的触发依据。

### s3 / final（4570 ms）
| ms | 次数 | µs/次 | 类别 | kernel |
|---|---|---|---|---|
| 1793.7 | 192 | 9342.3 | gemm | `cutlass_70_tensorop_f16_s884gemm` |
| 1016.5 | 34 | 29898.1 | gemm | `fmha_cutlassF_f16_aligned_32x128_rf_sm70` ← attention，softmax 已融合 |
| 544.4 | 32 | 17014.0 | gemm | `cutlass s884gemm` |
| 324.9 | 481 | 675.5 | elt | `elementwise_kernel<128,4,gpu_kernel>` |
| 208.8 | 608 | 343.5 | elt | `elementwise_kernel<128,4,gpu_kernel>` |
| 207.6 | 549 | 378.2 | elt | `unrolled_elementwise_kernel<direct_copy>` |

发射次数从 7378 → 6907（省掉 softmax 和 q/k/v 的 fp32 转换）。

---

## 3. 逐层激活量级与预缩放需求（bf16 档，276 个 `nn.Linear`）

每个 Linear 都挂了 hook 记录 `|x|max` / `|out|max`。注意 `suite_bf16_*.json` 的
`linear` 数组有 **552 行 = 276 层 × 2 次 forward**（每次 forward 各记一行，两个 step 的量级不同），
下表已按层名去重取最大。

| 分辨率 | 层数 | 需要 k>0 | 输入本身超 fp16 上限(65504) | 最坏 \|out\|max |
|---|---|---|---|---|
| 1024 | 276 | 18 | 2 | 782336 |
| 768 | 276 | 20 | 2 | 753664 |
| 512 | 276 | 20 | 1 | 794624 |

最坏的 5 层（1024²）：

| 层 | M | \|x\|max | \|out\|max | k（静态表用） |
|---|---|---|---|---|
| `layers.0.feed_forward.w2` | 4160 | 208896 | 782336 | 4 |
| `noise_refiner.1.feed_forward.w2` | 4096 | 27008 | 288768 | 3 |
| `layers.14.feed_forward.w2` | 4160 | 65536 | 251904 | 3 |
| `noise_refiner.0.feed_forward.w2` | 4096 | 4256 | 240640 | 3 |
| `context_refiner.0.attention.to_out.0` | 64 | 206 | 94720 | 1 |

三个要点：
1. **溢出主力是 `feed_forward.w2`**（silu-gated 张量量级大），不是原计划假设的 `attention.to_out`。
2. **`|x|max` 自己就能到 208896**，超过 fp16 上限三倍 —— 所以预缩放**必须先乘再转**
   （`(x*s).half()` 对，`x.half()*s` 直接 inf）。
3. 需要缩放的层数在 3 个分辨率下分别为 18/20/20，**集合本身随分辨率变化**，
   这就是"静态 k 表"方案失败的直接证据（详见 `OPTIMIZATION_PLAN.md` §0.4）。
   实际实现用在线自适应，静态表只作为参考。

---

## 4. 微基准（单独跑，不依赖完整模型）

### GEMM：DiT 真实形状（M=4096）
| 精度路线 | qkv 4096×11520×3840 | to_out 4096×3840×3840 | ffn_in 4096×20480×3840 | ffn_out 4096×3840×10240 | 中位 |
|---|---|---|---|---|---|
| fp16 + fp32 累加 | 20.00 | 22.14 | 19.26 | 19.36 | **20.0 TF** |
| fp16 + fp16 累加 | 19.62 | 19.86 | 19.54 | 20.41 | 19.9 TF |
| bf16（原路径） | 2.52 | 2.45 | 2.52 | 2.52 | **2.5 TF** |
| fp32 SGEMM | 3.25 | 3.21 | 3.22 | 3.27 | 3.3 TF |

`nvidia-smi` 显示 `HW Power Brake Slowdown: Active` —— fp32 SIMT 只跑到标称 15.7 TF 的 **21%**，
而 fp16 张量核能到 ~28 TF 的 71%。**这就是"fp32 兜底方案"不可行的硬证据。**

### attention：(1,30,4160,128)
| 输入 | 时间 | kernel |
|---|---|---|
| bf16 + SDPA | 137.5 ms | math 后端 → 3× `direct_copy` + `volta_sgemm` + 独立 softmax |
| **fp16 + SDPA** | **30.1 ms** | `fmha_cutlassF_f16_aligned_32x128_rf_sm70` |
| fp16 手写 math | 42.8 ms | tensor core bmm + 独立 softmax |

sm_70 上 flash / cudnn 都不可用，mem-efficient 的 cutlass 内核**只有 f16 版本** —— 这是 bf16 慢的根因。

### VAE 解码（1024²，同一 latent）
| | bf16 | fp16 |
|---|---|---|
| 时间 | 5093 ms | **874 ms**（4.4~5.8×，视 warmup） |
| 与 bf16 的 SSIM | — | **0.99966**（max\|Δ\|=0.032） |
| inf/nan | 无 | 无 |

---

## 5. 逐 step 稳定性（final 档，1024²/9 步）

```
逐 step ms: [4581.0, 4615.7, 4568.5, 4554.0, 4573.7, 4572.6, 4576.7, 4576.3]
```

平坦 ±1%。虽然第 3 节的激活量级在后续 step 明显上涨（`w2` 输入从 65536 涨到 208896），
但**时间不受影响** —— 自适应预缩放每次现场定 k，不改变 kernel 形状。

端到端：**42.48 s** = 去噪 41.46 s（9 × 4607 ms） + VAE 1.02 s，峰值显存 14.1 GiB。
（加入 S5 点算子融合后为 **36.48 s** = 9 × 3955 ms + VAE 0.88 s，见 [§8.1](#81-端到端验证1024--9-步同机同日-ab)。）

> **长步数扩展验证（2026-11-29）**：使用 `scripts/bench_steps.sh` 在同一 V100 上扩展测算至 `9 / 36 / 72 / 144 / 200` 步（`1024²`，`warmup=1, repeats=3`），`v100_sm70` 的每 forward 耗时稳定在 `4607 → 4715 ms`（RSD `≤ 0.20%`），端到端维持 `5.36× → 5.31×` 加速且峰值显存恒定 `14.10 / 17.50 GiB`、零 `inf/nan`。详见 [README](../README.md#3-z-image-turbo-多步数扩展与长周期稳定性102410249200-stepsnoop-vs-v100_sm70) 与 [基准协议](BENCHMARKING.md)。

---

## 6. 结论：瓶颈迁移与剩余余量

```
bf16   : gemm 22.68 (91%)  ←── bf16 无张量核（其中 attention 的 fp32 GEMM 2.76 混在里面）
s2     : gemm 5.42 (68%)   + attention fp32 2.86  ←── 变成第一大头
s3/final: gemm 3.36 (73%)  + elt 1.23 (27%)     ←── 只剩元素级
```

1024² 最终 forward 4570 ms 的账：

| 项 | ms | 说明 |
|---|---|---|
| cutlass fp16 GEMM | 2338 | 276 个 Linear，~20 TFLOPS（V100 峰值的 71%） |
| cutlass fmha | 1017 | 34 次，4.4 TFLOPS 有效值，softmax 已融合 |
| 元素级 | 1233 | 约 4900 次发射；含我们的预缩放（1 次归约 + mul + unscale） |
| GPU 空转 | ~0 | 干净墙钟 4570 ≈ kernel 4599 |

**唯一还有肉的是元素级**：silu-gate 融合、adaLN 调制、RMSNorm+scale、残差加，
估计能省 0.6~0.8 s（S5）。GEMM 已接近张量核 roofline，attention 要更快得自写融合 kernel。
**CUDA Graph 不做**：真实空转 ≈ 0，profile 里那 5~19% 的空转是 profiler 注入的。

---

## 7. 复现

```bash
# 完整矩阵（4 档 × 3 分辨率，每格一个子进程，约 10 分钟）
volta-t2iopt matrix --presets noop s2 s3 v100_sm70 --sizes 512 768 1024 --steps 2
volta-t2iopt report --what profile

# 档位对照：noop≈bf16 基线 | s2=只换 GEMM | s3=+attention | v100_sm70=+VAE fp16（当年的 final）

# 单个 kernel 明细 / 分项微基准
volta-t2iopt report --what trace --dir results --limit 3
volta-t2iopt microbench gemm
volta-t2iopt microbench vae --latent results/val_hybrid_1024_9stepfinal.latent.pt

# 端到端与质量门限对拍
volta-t2iopt validate --preset noop      --size 1024 --steps 9 --tag base
volta-t2iopt validate --preset v100_sm70 --size 1024 --steps 9 --tag opt \
  --baseline results/val_z-image-turbo_noop_1024_9step_base
```

---

## 8. 算子级预算（S5，2026-11-30，单 block 逐段 CUDA-event 计时）

前面几节都是**按 kernel 名归因**（`gemm/attn/elt` 三个桶），到 S5 需要更细的粒度：到底是哪个算子、
哪一行代码在花钱。方法：`scripts/deep_block.py` —— 装一个真实 `ZImageTransformerBlock`
（`layers.0` 的真实权重、4096 图 token + 64 cap token 的真实形状），把 block forward 逐段插桩计时。

**可外推性已验证**：单 block @4160 token 的耗时 × 32 ≈ 一次 forward
（`123.6 × 32 = 3955 ms`，与端到端实测的 `3955 ms` 完全一致；bf16 侧 `769.5 × 32 = 24625` vs 实测 `24879`，误差 1%）。

### 逐段账本（1024²，ms/block，×32 = ms/forward）

| 段 | bf16 基线 | `s2`（只换 GEMM） | `v100_sm70` | **`v100_sm70` + S5** |
|---|---|---|---|---|
| `ffn_w1w3`（2 GEMM + 包装） | 272.92 | 39.48 | 38.45 | **32.54** |
| `qkv`（3 GEMM + 包装） | 154.50 | 25.31 | 25.45 | **21.26** |
| `ffn_w2` | 138.53 | 21.11 | 20.87 | **18.27** |
| `to_out` | 57.26 | 9.07 | 8.29 | **6.79** |
| `sdpa` | 132.91 | 136.96 | 33.40 | 33.79 |
| RMSNorm ×6（4 block norm + 2 qk-norm） | 7.60 | 8.21 | 12.76 | **6.99** |
| `rope` ×2 | 1.33 | 1.46 | 1.44 | 1.46 |
| `silu_mul` | 0.94 | 1.02 | 0.94 | 0.95 |
| adaLN / `attn_scale` | 0.45 | 0.67 | 0.67 | 0.58 |
| **合计** | **769.5** | **246.6** | **141.6** | **123.6** |

三点必须记住：

1. **`sdpa` 之前的 `bf16` 列里，attention 贵在 math 后端**（132.9 ms），而 `s2` 列反而更高（137.0）
   —— 因为此时 GEMM 已经变快、attention 的占比被"顶"出来了。这是 S3 的触发依据，不是回归。
2. **`v100_sm70` 列的 RMSNorm 比 `s2` 列更贵**（12.8 vs 8.2）：attention 切到 fp16 之后 qk-norm 也跟着
   进了 fp16 路径，norm 从 1 次变成 2 次 `fp32` 上采样。S5 把它压到 7.0。
3. **RoPE 只有 1.5 ms/block（46 ms/forward）**。第 2 节把它记成 366 ms 是错的（按 kernel 名猜语义），
   见 [`OPTIMIZATION_PLAN.md`](OPTIMIZATION_PLAN.md#06-s5-结果把元素级-122-s-按算子拆开发现大头根本不是元素级)。

### 单算子微基准（32 MB 张量，`scripts/deep_block.py micro` + `/tmp` 探针）

| 操作 | PyTorch | 融合 Triton | 说明 |
|---|---|---|---|
| `x * s`（0 维 GPU 张量） | 0.299 ms（213 GB/s） | — | 通用 broadcast，不向量化 |
| `x * 2.0`（Python 标量） | 0.122 ms（510 GB/s） | — | 对照组：同一份数据 |
| `x.to(fp16)`（bf16→fp16） | 0.358 ms（178 GB/s） | — | `unrolled_elementwise_kernel<direct_copy>` |
| `(x*s).to(fp16)` | 0.657 ms | **0.121 ms** | 线性层输入侧（5.4×） |
| `o.to(bf16)*2^k` | 0.536 ms | **0.123 ms** | 线性层输出侧（4.4×） |
| `x.abs().amax()` | 0.241 ms | **0.10 ms** | 2.4×（必须回成输入 dtype，见 §8.4） |
| diffusers `RMSNorm` | 1.82 ms | **0.81 ms** | 只融合 elementwise，方差留给 torch（2.2×） |
| └ 其中方差+rstd（必须留在 torch） | 0.69 ms | — | 归约顺序无法在 Triton 里复刻 |
| `torch.nn.functional.rms_norm`（原生融合，对照） | **1.79 ms** | — | 在 `sm_70` + bf16 上**几乎没有收益** |

GPU 状态留痕：`1260~1290 MHz / 1380（91~93%）`、`mem 877 MHz`、`pow 31~36 W`、`temp 38~47 ℃`；
同卡 `copy_` 实测峰值带宽 **497~551 GB/s**（V100-32GB 标称 900，本机最高拿到 61%），
所以上表的"等效带宽"要跟 500 GB/s 而不是 900 GB/s 比 —— 即便如此，
非向量化路径仍然只有它的 **1/3**。

---

### 8.1 端到端验证（`1024²` / 9 步，同机同日 A/B）

| 构建 | 端到端 (s) | 每 forward (ms) | VAE (s) | 峰值显存 Alloc/Resv (GiB) | RSD | 相对 bf16 基线 |
|---|---:|---:|---:|---:|---:|---:|
| `noop`（bf16 基线，历史记录） | 229.17 | 24879 | 5.18 | 17.60 / 27.30 | ±0.29% | 1.00× |
| `v100_sm70` − `fused_kernels` | 42.25 | 4595 | 0.89 | 14.10 / 17.50 | ±0.30% | 5.42× |
| **`v100_sm70` + `fused_kernels`** | **36.48** | **3955** | 0.88 | 14.12 / 17.31 | ±0.23% | **6.28×** |

`512²` / `768²` 同步复测：`8.65 s`（937 ms/fwd，6.35×）/ `19.14 s`（2073 ms/fwd，6.27×）。
峰值显存不变。首张图会有约 `1 s` 的 Triton JIT（各 kernel 的第一份变体编译），之后常驻；
`bench` 的 warmup 轮会完全吸收它；`VOLTA_T2IOPT_DISABLE=fused_kernels` 可一键回到 PyTorch 路径做 A/B。

### 8.2 质量：**逐位等价**（这条是 S5 的硬契约）

| 检查 | 结果 |
|---|---|
| 单算子：`HybridLinear` 融合 vs 原路径 | **逐位相同**（`max\|Δ\| = 0`） |
| 单算子：融合 `RMSNorm` vs diffusers | **逐位相同**（`torch.equal` 为真，3 种形状） |
| 单 block（开/关 S5） | `rel L2 = 0.000e+00`，`max\|Δ\| = 0` |
| 真实 pipeline 逐模块（`t_embedder` / refiner / layers / final） | **全部逐位相同**，第一个不一致的模块 = `None` |
| 端到端同种子出图（`512²`/2 步，9 步同样成立） | **逐像素相同**，latent `relL2 = 0.000e+00` |
| 对 `fp32` 真值 SSIM（`512²`/2 步，`validate --fp32-ref`） | **0.98219 → GATE PASS**（与 S5 之前完全一致） |

代价是速度：为了让"出图逐像素不变"成立，RMSNorm 的方差必须留在 torch 里算
（`0.69 ms` 无法省），于是 S5 的收益从"不保证等价"版本的 `1.20×` 降到 **`1.16×`**。
**这 4% 的加速换的是"质量结论不需要重新论证"**，见下一节为什么必须这么换。

### 8.3 三个分叉点（都是"看起来等价、其实不等价"）

| # | 现象 | 根因 | 修法 |
|---|---|---|---|
| 1 | 单 block 对拍只差 `2.6e-4`，但**对 fp32 真值 SSIM 从 0.9822 掉到 0.9748**、踩破 0.98 门限 | 把方差也放进 Triton（1.9 → 0.18 ms，11×）后，`tl.sum` 的归约顺序与 torch 不同，`var` 差 ~1e-7 → 经 bf16 舍入放大成"约 0.4% 的元素差 1 ulp" | 方差与 `rstd` 留在 torch；只有 elementwise 进 kernel（2.2×） |
| 2 | `t_embedder` 起整条轨迹分叉 | `unscale_cast` 的输出 dtype 取自 **bias（恒为 bf16）**，而慢路径是 `out.to(x.dtype)`。`TimestepEmbedder` 会读 `mlp[0].weight.dtype`（= `HybridLinear.weight` = **fp16**）来 cast 输入，于是快路径返回 bf16、慢路径返回 fp16 | 输出 dtype 由调用方显式传入（`dtype=x.dtype`） |
| 3 | `layers.17` 起 `relL2 4.5e-5` 分叉 | 融合 `amax` 返回 **fp32**，而 `x.abs().amax()` 在 bf16 张量上返回 **bf16**；`k` 的 `log2(amax·ratio)` 是在该 dtype 里算的（bf16 只有 8 位尾数），在 2 的幂边界上 k 会差一档 → 缩放后的激活落进 fp16 **次正规区**，等比缩放被破坏 | `parts.max().to(x.dtype)` |

外加一条**判据自身的问题**（不是 S5 的 bug，但必须知道）：同一构建重复运行 `latent relL2 = 0`（完全确定），
可是**只翻转 fp16 归约顺序**（与 S5 无关的噪声级扰动）后，对 fp32 真值的 SSIM 就从 `0.9748` 飘到 `0.9795`。
也就是说 **`min_ssim = 0.98` 这条门限本身就落在判据的噪声带里**，所以"对另一档的 SSIM"只能用来发现
量级错误（0.3 那种），不能用来判定 `1e-5` 级别的实现差异。

### 8.4 三条否定结果（别重复踩）

| 尝试 | 实测 | 结论 |
|---|---|---|
| `torch.compile(mode="default"/"max-autotune-no-cudagraphs")` 包整个 block | `142.8 / 141.6 ms` vs eager `141.9 ms` | **1.00×**，Inductor 在这张图上没拿到融合 |
| `torch.nn.functional.rms_norm`（torch 2.4+ 原生融合） | `1.79 ms` vs diffusers `1.82 ms` | 在 `sm_70`+bf16 上等于没融合 |
| `preferred_blas_library("cublaslt")` | qkv `19.16 → 19.18`、ffn_in `33.51 → 33.87 ms` | GEMM 已在下限 |
| 反缩放改 bf16 移位 | `0.536` vs `0.543 ms` | 贵的不是精度路径，是那两次非向量化 copy |

### 8.5 复现

```bash
python scripts/deep_block.py segments     # 逐算子账本（bf16 / hybrid / +attn / +fused 四档）
python scripts/deep_block.py linear       # 单 Linear 包装开销：纯 matmul vs 现状 vs 候选
python scripts/deep_block.py verify       # 单 block 开/关 S5 对拍（应为 rel L2 = 0）
python scripts/deep_block.py compile      # torch.compile 对照（1.00×）

# 端到端 A/B（同机同日）
volta-t2iopt bench --preset v100_sm70 --size 1024 --steps 9 --tag s5
VOLTA_T2IOPT_DISABLE=fused_kernels volta-t2iopt bench --preset v100_sm70 --size 1024 --steps 9 --tag s5_off

# 质量门限：fp32 真值参考 + 候选（--model-dtype float32 现在真的会跑 fp32）
volta-t2iopt validate --model-dtype float32 --preset noop --path ~/models/z-image-turbo \
  --size 512 --steps 2 --tag fp32ref --warmup 1
volta-t2iopt validate --preset v100_sm70 --size 512 --steps 2 --tag s5 \
  --warmup 1 --fp32-ref results/val_z-image-turbo_noop_512_2step_fp32ref
```
