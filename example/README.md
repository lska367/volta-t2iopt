# `volta-t2iopt` 使用案例（Examples）

> ← 返回 [README](../README.md) · 相关文档：[架构设计](../docs/DESIGN.md) · [基准协议](../docs/BENCHMARKING.md) · [优化方案](../docs/OPTIMIZATION_PLAN.md)

本目录包含 8 个由浅入深的使用案例、1 个 OpenAI API 测试脚本与 1 份自定义预设模板，覆盖硬件探测、端到端推理、已有 Pipeline 无侵入接入、消融与自定义配置、预缩放原理与质量验收、自定义模型适配，以及完整推理引擎与 HTTP 服务。

## 案例一览

| 文件 | 主题 | 是否需要模型权重 | 推荐运行命令 |
|---|---|:-:|---|
| [`01_probe_and_policy.py`](./01_probe_and_policy.py) | 硬件能力探测与 `auto` 策略推导（Volta vs Ampere 对比） | 否 | `python example/01_probe_and_policy.py` |
| [`02_quickstart_generate.py`](./02_quickstart_generate.py) | 一键加载优化、生成图像、阶段计时与手动回滚 | 是 | `python example/02_quickstart_generate.py --size 1024 --steps 9` |
| [`03_existing_pipeline_context.py`](./03_existing_pipeline_context.py) | 对已有 Diffusers Pipeline 用 `with vt.optimize(...)` 无侵入接入 | 可选（`--demo` 无需） | `python example/03_existing_pipeline_context.py --demo` |
| [`04_custom_preset_and_ablation.py`](./04_custom_preset_and_ablation.py) | 自定义 `.toml` 预设、代码/环境变量覆盖与消融档位对比 | 否 | `python example/04_custom_preset_and_ablation.py` |
| [`05_quality_gate_and_prescale.py`](./05_quality_gate_and_prescale.py) | `HybridLinear` 在线预缩放防溢出实验 + `check_gate` 质量门限判定 | 否 | `python example/05_quality_gate_and_prescale.py` |
| [`06_custom_model_adapter.py`](./06_custom_model_adapter.py) | 实现 5 个方法的自定义 `ModelAdapter` 接入新扩散模型 | 否 | `python example/06_custom_model_adapter.py` |
| [`07_inference_engine.py`](./07_inference_engine.py) | 使用 `VoltaT2IEngine` 执行单张/批量推理、LRU 缓存与指标观测 | 可选（`--mock` 无需） | `python example/07_inference_engine.py --mock` |
| [`08_http_serving.py`](./08_http_serving.py) | 嵌入式启动零依赖 HTTP 服务并通过 `T2IClient` 调用 | 否（内置 Demo Pipe） | `python example/08_http_serving.py` |
| [`test_openai_api.py`](./test_openai_api.py) | 调用 `/v1/images/generations` OpenAI Images API 兼容服务 | 需先启动 `serve` | `python example/test_openai_api.py` |
| [`custom_preset.toml`](./custom_preset.toml) | 自定义 TOML 预设示例（供案例 04 与 CLI `--preset` 使用） | — | `volta-t2iopt bench --preset example/custom_preset.toml` |

## 推荐阅读与体验顺序

1. **零模型权重快速体验（1 分钟跑完）**：依次运行 `01` → `03 --demo` → `04` → `05` → `06` → `07 --mock` → `08`，即可直观看到硬件探针、自动策略、在线预缩放防溢出、上下文回滚、质量门限、新模型接入与引擎/HTTP 服务的完整闭环。
2. **真机端到端推理**：在准备好本地权重后（默认路径 `$VOLTA_T2IOPT_CACHE` 或 `~/models`，可先执行 `volta-t2iopt cache all`），运行 `02_quickstart_generate.py`、去掉 `--demo` 运行 `03_existing_pipeline_context.py`，或去掉 `--mock` 运行 `07_inference_engine.py`。

## 常用 CLI 对照

如果更偏好命令行工具，也可以直接使用安装好的 `volta-t2iopt` CLI：

```bash
# 硬件能力与微基准探测
volta-t2iopt probe --measure

# 使用自定义 preset 跑基准测试
volta-t2iopt bench --preset example/custom_preset.toml --size 1024 --steps 9

# 多档 / 多步数 A/B 对比并输出 Markdown 表格
volta-t2iopt bench --compare noop s2 s3 v100_sm70 --size 1024 --steps 9 --markdown
volta-t2iopt bench --compare noop v100_sm70 --size 1024 --steps-list 9 36 72 144 200 --skip-existing --markdown
volta-t2iopt report --by-steps --markdown
```
