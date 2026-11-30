# 架构设计（Design）

> ← 返回 [README](../README.md) · 相关文档：[基准协议](BENCHMARKING.md) · [优化方案](OPTIMIZATION_PLAN.md) · [迁移记录](MIGRATION.md) · [使用案例](../example/README.md)

## 一句话定位

将「`bf16`-native 扩散模型 + 缺少 `bf16` Tensor Core 的 GPU」这一硬件—模型失配问题，拆解为**可判定、可回滚、可解释**的三段闭环：

**硬件探针（缺什么） → 优化 Pass（怎么补） → 质量门限（补对了吗）**

---

## 分层与单向依赖

```text
capability.py  ──►  config.py  ──►  passes/  ──►  runtime/  ──►  engine/  ──►  serving/
（唯一读硬件）      （策略+preset）   （改模型）     （加载/计时/出图）  （调度/缓存）   （HTTP API）
                                        │              │
                                        ├──► analysis/（trace 归因 / 逐层统计 / 汇总 / 绘图）
                                        ├──► validate/（SSIM / relL2 / gate）
                                        └──► cli/（含 scripts/bench_steps.sh 多步数编排）
```

四条硬约束保证优化行为可复核、可预测：

1. **只有 `capability` 读硬件**：任何 Pass 中直接调用 `torch.cuda.get_device_capability()` 均视为 Bug——那会导致同一 preset 在不同机器上出现不可预测的静默分叉。
2. **Pass 之间不互相调用**：跨 Pass 共享信息一律通过 `Context.state` 传递；执行顺序由 `passes/__init__.py` 的注册顺序统一决定。
3. **`OptimizationSession` 是唯一编排者**：负责按序执行 Pass、单点异常降级（单个 Pass 失败不影响其余 Pass）、汇总自述报告与逆序回滚。
4. **`analysis/` 与 `validate/` 只读不改模型**：可在任意档位上重复执行，不引入副作用。

---

## 能力决策表（`preset="auto"`）

| 模型原生精度 | GPU 张量核能力 | 自动决策 |
|---|---|---|
| `bf16` | `fp16` 有、`bf16` 无（`sm_70` / `sm_75`） | 四个 Pass 全开（本库核心目标场景） |
| `bf16` | 两种均有（`sm_80+`） | 全关：`bf16` 已在张量核上，迁移反增转换开销 |
| `fp16` | `fp16` 有 | 全关：模型已是原生 `fp16`，无需跨精度迁移 |
| 任意 | 无 `fp16` 张量核（`sm_60` / `sm_61`） | 全关，并在 `notes` 中明确说明无收益 |

决策与理由一并写入 `OptimizerConfig.notes`，`sess.summary()` 会原样输出。调用 `probe(measure=True)` 时会额外实测 GEMM / SDPA 微基准，并将实测倍率（如 `bf16/fp16 = 0.12×`）一并记录。详见可运行示例 [`example/01_probe_and_policy.py`](../example/01_probe_and_policy.py)。

---

## Pass 契约（`volta_t2iopt/passes/base.py`）

```python
class Pass(ABC):
    name: ClassVar[str]

    def applicable(self) -> tuple[bool, str]: ...  # (是否适用, 不适用的原因)
    def apply(self) -> PatchResult: ...            # 幂等；异常自行捕获并降级
    def revert(self) -> None: ...                  # 还原模块与全部全局状态
```

每个 Pass 执行后返回 `PatchResult`（含 `applied`、`modules`、`reason`、`details`、`notes`），确保同一条命令在不同硬件上的输出都能直接解释「为什么这台机器提速 5.3×，那台机器保持 1.0×」。

### 执行顺序

| 顺序 | Pass | 排序依据 |
|---:|---|---|
| 1 | `hybrid_linear` | 先替换 GEMM：决定主干权重显存占用（转 `fp16`），后续 Pass 均在此基础上生效 |
| 2 | `attn_fp16` | 全局函数重定向，与模块树结构解耦，放在结构改动之后 |
| 3 | `decoder_fp16` | 仅作用于 VAE，与前两者正交（若加载时已按 `fp16` 加载则自动 no-op） |
| 4 | `fused_kernels` | 作用于 `HybridLinear` 的预缩放/反缩放与 `diffusers.RMSNorm`；与前两者正交（`bf16` 路径上 RMSNorm 融合同样生效） |

### 回滚的显存权衡

> [!NOTE]
> `hybrid_linear` 默认**不保留**原始 `bf16` 权重副本：11.7 GiB 的 `bf16` transformer 与 5.9 GiB 的 `fp16` 权重同时驻留，会使 V100 峰值显存从 `12.3 GiB` 涨至 `23.9 GiB`，导致 32 GB 显卡在 `1024²` 下余量紧张。
> 因此 `revert()` 默认在 `meta` 设备上基于 `fp16` 权重重建 `nn.Linear`（等价至 `bf16` 舍入精度，且不在 CPU 侧分配临时 `fp32` 权重）。若显存充裕且需要逐比特精确回滚，可在 preset 中配置 `keep_originals = true`。

---

## 模型适配器（`volta_t2iopt/models/`）

```python
class ModelAdapter(ABC):
    def load(...) -> pipe: ...          # 精度在加载时即确定，避免先全量读 bf16 再转换
    def denoiser(pipe) -> nn.Module: ...
    def decoder(pipe) -> nn.Module | None: ...
    def encode(pipe, prompt) -> GenerationConditions: ...
    def run(pipe, conditions, *, size, steps, seed, ...) -> list[Image]: ...
```

- 接入新模型只需新增一个约 40–80 行的适配器文件（实现以上 5 个方法），**Pass 层一行代码都不用改**。完整可运行模板见 [`example/06_custom_model_adapter.py`](../example/06_custom_model_adapter.py)。
- [`GenericAdapter`](../volta_t2iopt/models/generic.py) 作为兜底适配器，支持任意包含 `vae` 与 `transformer`/`unet` 属性的 `diffusers` pipeline；它保证“可优化、可运行”，但不承诺与特定官方 pipeline 的所有参数语义完全一致。

---

## 计时、分析与验收口径

### 计时（`volta_t2iopt/runtime/timing.py`）

- 每步在 `callback_on_step_end` 用 CUDA Event 打点，读取耗时与墙钟前先 `torch.cuda.synchronize()`，确保 `output_type="latent"` 与 `"pil"` 口径一致。
- **VAE 单独包裹 `vae.decode` 计时**：`denoise = total - vae`，绝不用「总耗时 − 每步间隔之和」估算（callback 不覆盖末次 forward，该错误曾将 VAE 误记为 `30.5 s`，实际仅 `5.26 s`）。
- 微基准统一复用 `bench_cuda()`；无 CUDA 时 `Mark` 自动回退到 `perf_counter`，保证计时逻辑可在 CPU 单测中完整验证。

### 分析（`volta_t2iopt/analysis/`）

| 模块 | 职责 | 关键口径 |
|---|---|---|
| `trace.py` | Chrome trace → Kernel 分类统计 | 仅统计 `ph=X, cat=kernel`；**先判 attention 再判 GEMM**（避免 `fmha_*_sm70` 因含 `cutlass`/`sm70` 被误归入 GEMM） |
| `layer_stats.py` | 逐层统计 `\|x\|max` / `\|out\|max` / `rowsum` 与所需 $k$ | 仅用于未替换的原始模型（替换后已非 `nn.Linear`）；结束后通过 `remove()` 彻底卸载 hook |
| `profiler.py` | 第 1 次 forward 挂 profiler，第 2 次记干净墙钟 | Profiler 会放大空转率，绝对时间以干净墙钟为准；`try/finally` 确保异常也恢复 forward 与 hook |
| `report.py` | 汇总落盘 JSON → 终端 / Markdown 表格 | 支持 `bench` / `profile` / `trace`、`--compare` A/B 加速表与 `--by-steps` 多步数汇总 |
| `plot.py` | 从对比 JSON 绘制 PNG 图表 | 单一事实源读取 `compare_*.json` / `compare_steps_*.json`，产出消融与多步数趋势图 |

### 质量门限（`volta_t2iopt/validate/`）

`GateCriteria` 的默认阈值完全基于实测数据设定（示例见 [`example/05_quality_gate_and_prescale.py`](../example/05_quality_gate_and_prescale.py)）：

| 检查项 | 默认行为 | 实测依据 |
|---|---|---|
| `ssim >= 0.98` | **参与判定** | 对 `fp32` 真值：`bf16` 基线 `0.968` → 最终优化版 `0.982` |
| 无 `inf` / `nan` | **参与判定** | `fp16` 溢出属于硬失败，而非精度误差 |
| `latent relL2` | **仅报告、不判定** | 单次 forward 即有 `2.7e-2`（扩散过程会放大步间微小差异）；实现正确性应以单层 GEMM 误差（`microbench gemm-error`，约 `1e-4`）核验 |
| `latency_ratio` | 可选判定 | 仅在显式传入 `--max-latency-ratio` / `max_latency_ratio` 时启用 |

---

## 新增 Pass 检查清单

1. 在 `volta_t2iopt/passes/<name>.py` 中实现 `Pass` 子类，使用 `@register` 注册并确保 `name` 唯一。
2. 在 `applicable()` 中返回清晰的一句话不适用原因，便于直接展示在会话报告中。
3. 保证 `apply()` 幂等，记录完整的 undo 状态，并将模块数/显存等可核对数据写入 `PatchResult.details`。
4. 保证 `revert()` 彻底撤销全部副作用，包括全局开关（如 `torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction`）。
5. 在 `volta_t2iopt/presets/*.toml` 中为新 Pass 添加配置项。
6. 补充 CPU-only 单元测试：验证 `apply → 断言生效 → revert → 断言复原`，并覆盖适用/不适用真值表。

---

## 测试策略

| 层级 | 方式 | 当前状态 |
|---|---|---|
| 决策 / 配置 / Pass 契约 / 指标 / 分类 / 计时 / 报表 / 引擎 / 服务 | CPU-only `pytest`（无需 GPU 与模型权重） | **118 个用例** |
| 端到端冒烟 | `volta-t2iopt bench --size 512 --steps 2`（含预热 + 3 轮，约 30 s） | 手工真机验证 |
| 质量回归 | `volta-t2iopt validate --fp32-ref ...` + `GateCriteria` | 手工真机验证（需 `fp32` 权重） |
| 性能回归 | `volta-t2iopt bench --compare noop v100_sm70 --assert-min-speedup 5.0`（支持 `--steps-list`） | 手工真机验证（独立子进程，已覆盖 9–200 步） |

> [!TIP]
> 本仓库不伪造 GPU CI：共享单卡 V100 上的实测结果均按统一协议采集并归档至文档与 `results/`，详见 [基准测试协议](BENCHMARKING.md)。
