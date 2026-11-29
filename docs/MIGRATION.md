# 从脚本集合到库：迁移记录（2026-11-13）

> ← 返回 [README](../README.md) · 相关文档：[架构设计](DESIGN.md) · [优化方案](OPTIMIZATION_PLAN.md) · [使用案例](../example/README.md)

早期 `t2i/` 目录下包含 17 个独立脚本，存在三类工程债务：

- **策略藏在环境变量中**：`T2I_HYBRID=0` / `T2I_FP16_ATTN=0` 散落在算子 `import` 之后，难以审计；
- **档位定义硬编码在脚本字典里**：例如 `profile_suite.py` 中的 `VARIANTS`；
- **核心逻辑重复拷贝**：`classify()` 与 `kernel_stats()` 在 `analyze_trace.py` 与 `profile_zimage.py` 中各维护一份。

重构后，全部优化逻辑收口至 `volta_t2iopt/` 库，原脚本按职责演进为 CLI 子命令或 `benchmarks/` 分项微基准，`t2i/` 目录已清理（可在 Git 历史中查阅）；面向用户的交互示例统一整理在 [`example/`](../example/README.md)。

---

## 新旧命令对照

| 旧脚本命令 | 现行 CLI 命令 |
|---|---|
| `python t2i/build_cache.py` | `volta-t2iopt cache all` |
| `python t2i/bench_zimage.py --dtype fp16 --size 1024` | `volta-t2iopt bench --preset noop --path <fp16 权重>` |
| `python t2i/sweep_zimage.py --dtype bf16 --sizes 1024 768 --steps 9` | `volta-t2iopt bench --compare noop v100_sm70 --sizes 768 1024 --steps 9` |
| —（新增能力：多步数长周期对比） | `volta-t2iopt bench --compare noop v100_sm70 --size 1024 --steps-list 9 36 72 144 200 --skip-existing --markdown`（或 `./scripts/bench_steps.sh`） |
| `python t2i/sweep_sdxl.py` | `volta-t2iopt bench --model sdxl-turbo` |
| `python t2i/validate.py --mode hybrid --size 1024 --steps 9 --tag opt` | `volta-t2iopt validate --preset v100_sm70 --size 1024 --steps 9 --tag opt` |
| `python t2i/validate.py --compare A B` | `volta-t2iopt validate ... --baseline A`（门限逻辑收口至 `validate/gate.py`） |
| `python t2i/profile_zimage.py --hybrid` | `volta-t2iopt profile --preset v100_sm70 --size 1024` |
| `python t2i/profile_suite.py --variant final --size 1024` | `volta-t2iopt profile --preset v100_sm70 --size 1024` |
| `python t2i/profile_suite.py --report` | `volta-t2iopt report --what profile`（端到端多步数汇总：`volta-t2iopt report --by-steps --markdown`） |
| `python t2i/analyze_trace.py results/trace_1024.json --top 25` | `volta-t2iopt report --what trace --dir results` |
| `python t2i/microbench_gemm.py` | `volta-t2iopt microbench gemm` |
| `python t2i/check_prescale.py` | `volta-t2iopt microbench prescale` |
| `python t2i/check_gemm_error.py` | `volta-t2iopt microbench gemm-error` |
| `python t2i/check_vae.py --latent X` | `volta-t2iopt microbench vae --latent X` |
| `T2I_HYBRID=0 T2I_FP16_ATTN=0 ...` | `--preset noop`，或 `VOLTA_T2IOPT_DISABLE=hybrid_linear,attn_fp16` |

档位定义已由脚本字典改为可读可 diff 的 TOML 文件：`volta_t2iopt/presets/{noop,s2,s3,v100_sm70}.toml`（亦支持传入自定义 `.toml` 路径，示例见 [`example/custom_preset.toml`](../example/custom_preset.toml)）。

---

## 重构期间修复的 3 个历史口径问题

以下问题均属于脚本时代遗留的原有缺陷，在重构与单元测试复核过程中被定位并修复：

### 1. `classify()` 匹配顺序：`fmha` 被误归入 GEMM 桶

`_GEMM` 正则包含 `cutlass` 与 `sm70`，而 `sm_70` 的 attention 内核名为 `fmha_cutlassF_f16_aligned_32x128_rf_sm70`，旧实现**先判 GEMM** 导致 attention 被吞进 GEMM 桶。使用历史 trace（`results/traces/trace_final_1024.json.gz`，总计 `4.60 s`）复核：

| 口径 | GEMM | Attention | Elementwise |
|---|---:|---:|---:|
| 旧（先判 GEMM） | 3.36 s | —（被并入 GEMM） | 1.23 s |
| **新（先判 Attention）** | **2.35 s** | **1.02 s** | **1.23 s** |

修正后分桶与人工核对结果（GEMM `2338 ms` + fmha `1017 ms` + elt `1233 ms`）完全一致。`bf16` 档位不受影响（其 attention 退化为 math 后端的 `volta_sgemm`，归入 GEMM 符合事实）。

### 2. Latent `relL2 < 2e-3` 门限从未在采样尺度成立

早期 [`OPTIMIZATION_PLAN.md`](OPTIMIZATION_PLAN.md) 将 latent `relL2 < 2e-3` 写为验收线，但历史产物实测显示：

| 对比对象 | 1 次 Forward | 9 步采样 |
|---|---:|---:|
| `bf16` vs `fp16-hybrid` latent `relL2` | `2.7e-2` | `8.1e-2` |

扩散采样会逐 step 放大微小数值差异，latent 尺度 `relL2` 仅适合作为诊断指标；`1e-4`~`2e-3` 真正成立的层次是**单层 GEMM**（`volta-t2iopt microbench gemm-error` 实测：`fp16` 路径 `2e-4`，`bf16` 路径 `1.7e-3`）。现 `GateCriteria.max_rel_l2` 默认设为 `None`（仅报告不判定），需卡阈值时显式传入即可。

### 3. 默认保留原始权重导致回滚峰值显存翻倍

初版 `revert()` 通过保留被替换的原始 `nn.Linear` 实现回滚，导致 `11.7 GiB` 的 `bf16` 权重与新权重同时驻留显存。V100 实测 `512² / 2 steps` 峰值显存从 `23.9 GiB` 降至 **12.3 GiB**（改为默认不保留原权重、`revert()` 时由 `fp16` 权重经 `meta` 设备重建 `nn.Linear` 后）。需要逐比特精确回滚时可通过 preset 参数 `keep_originals = true` 开启。

---

## 已清理脚本去向

| 原脚本 | 去向与说明 |
|---|---|
| `bench_hybrid.py` | 已删除：引用已废弃的静态表函数 `hybrid_linear.load_k_map`，早于重构前即失效 |
| `sweep_zimage.py` / `sweep_sdxl.py` | 由 `volta-t2iopt bench` + `--compare` / `--sizes` 覆盖 |
| `bench_zimage.py` | 由 `volta-t2iopt bench` 与 `runtime/timing.py` 覆盖 |
| `profile_zimage.py` / `profile_suite.py` / `analyze_trace.py` | 合并至 `analysis/{profiler,trace}.py` 与 `cli/{profile,matrix,report}.py`，去重 `classify`/`kernel_stats` |
| `build_cache.py` / `loader.py` / `prompts.py` | 迁入 `runtime/{cache,loader}.py` 与 `prompts.py`（兼容旧缓存文件名） |
| `check_*.py` / `microbench_gemm.py` | 迁入 `benchmarks/`，通过 `volta-t2iopt microbench` 调用 |
| `validate.py` | 拆分为 `validate/{metrics,gate}.py` 与 `runtime/generate.py` |

---

## 重构等价性复跑对照

同一台 Tesla V100-PCIE-32GB，Z-Image-Turbo 实测对照：

| 指标 | 脚本时代 | 重构后（`volta_t2iopt`） |
|---|---:|---:|
| `1024²` / 9 步总时间 | 42.3 s | **41.72 s** |
| 每 Forward | 4587 ms | **4537 ms** |
| VAE 解码 | 1.02 s | **0.89 s** |
| 峰值显存 | 14.1 GiB | **14.13 GiB** |
| SSIM（对 `fp32`，`512²` / 2 步） | 0.982 | **0.9822** |
| SSIM（`bf16` 基线对 `fp32`） | 0.968 | **0.9681** |

SSIM 沿用同一套 `11×11` 均值滤波实现，历史数字与现行库结果可直接对比。
