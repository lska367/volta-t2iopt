# 基准测试协议（Benchmarking）

> ← 返回 [README](../README.md) · 相关文档：[架构设计](DESIGN.md) · [Profile 快照](PROFILE_RESULTS.md) · [V100 实测记录](EVIDENCE.md)

`volta-t2iopt bench` 回答的核心问题是：**「这张卡跑这个模型、这一档优化，一次稳定出图需要多久？」**

一个性能数字必须同时满足四个条件才值得写入结论：**经过预热、多次重复、报告离散度、留存 GPU 与软件栈状态**。本文说明这四项的实现口径与已知边界。

---

## 常用命令

```bash
# 1. 单档测试：默认预热 1 轮 + 测量 3 轮，报告中位数与离散度
volta-t2iopt bench --preset v100_sm70 --size 1024 --steps 9

# 2. A/B 对比：每档独立子进程运行（显存与 allocator 互不污染），第一档作为基准
volta-t2iopt bench --compare noop v100_sm70 --size 1024 --steps 9 --markdown

# 3. 多分辨率批量 A/B 对比
volta-t2iopt bench --compare noop v100_sm70 --sizes 512 768 1024 --steps 9 --markdown

# 4. 多步数批量测算（支持断点续跑 --skip-existing 与预览 --dry-run）
volta-t2iopt bench --compare noop v100_sm70 --size 1024 --steps-list 9 36 72 144 200 --skip-existing --markdown
volta-t2iopt bench --preset v100_sm70 --size 1024 --steps-list 9 36 72 144 200 --dry-run
scripts/bench_steps.sh --dry-run     # 预览 9/36/72/144/200 步完整编排脚本

# 5. 性能回归门限（超出阈值即以非 0 状态码退出）
volta-t2iopt bench --preset v100_sm70 --assert-max-ms-per-fwd 4700
volta-t2iopt bench --compare noop v100_sm70 --assert-min-speedup 5.0

# 6. 汇总已落盘结果
volta-t2iopt report                 # 端到端总表
volta-t2iopt report --compare       # 同分辨率、同步数的 A/B 加速表
volta-t2iopt report --by-steps --markdown   # 按分辨率汇总多步数（9/36/72/144/200）对照表
```

---

## 阶段拆分：测什么、不测什么

每次生成拆分为四个独立阶段，报表中分列展示，**不混为一个模糊的「总耗时」**：

| 阶段 | 字段 | 说明 |
|---|---|---|
| 权重加载 | `load_s` | 仅发生一次，不计入 `ms_per_fwd`；加载路径与耗时由 `load_optimized` 决定 |
| 条件准备 | `te_ms` | 文本编码或读取离线条件缓存的实测墙钟耗时 |
| 扩散采样 | `denoise_ms` / `ms_per_fwd` | `steps` 次 forward 的 CUDA Event 跨度，扩散性能的核心指标 |
| VAE 解码 | `vae_ms` | 直接包裹 `vae.decode` 计时（不采用「总耗时 − 步间间隔之和」估算） |

- **端到端公式**：`end_to_end_ms = te_ms + denoise_ms + vae_ms`
- **峰值显存**：同时记录 `allocated`（真实张量占用）与 `reserved`（PyTorch 缓存分配器保留量，决定能否继续提升分辨率）

---

## 预热与重复策略

```text
默认值：--warmup 1 --repeats 3
```

- **预热轮不计入统计**：用于将 SM 时钟从空闲态（V100 为 `135 MHz`）拉升至稳态、填充显存分配器缓存块并完成首次 Kernel JIT。
  - 实测对比（`512² / 2 steps`，`v100_sm70`）：`--warmup 0 --repeats 1` 为 **1237 ms/fwd**（首步 `1370 ms`），`--warmup 1 --repeats 3` 为 **1105 ms/fwd**——冷启动额外付出约 12% 耗时，正好由预热轮吸收。
- **保留全部测量轮明细**：落盘字段包含 `latency.<key>.{n, median, mean, min, max, std, rsd_pct}`、每轮原始值 `latency.per_run_ms_per_fwd`、每步耗时分布 `latency.step_ms` 与首步耗时 `first_step_ms`。
- **统计口径**：结论统一取**中位数**。当 `rsd_pct > 2%` 时自动警告环境波动；`n < 3` 视为冒烟测试，正式结论（含 README 数据）要求 `n >= 3`。
- `--runs N` 保留为 `--repeats N` 的兼容别名。

---

## GPU 与软件栈状态留痕

每次 `bench` 自动采集三处 `nvidia-smi` 快照（`gpu_before` / `gpu_during` / `gpu_after`）：SM 时钟及满频占比、显存时钟、温度、功耗/功耗上限、`clocks_throttle_reasons.active` 降频位掩码。

- `gpu_before` 在模型加载完成后采集；`gpu_during` / `gpu_after` 在测量轮间隙采集，不侵入计时窗口（默认 `--gpu-samples 0` 仅首尾采集，传正整数按间隔采样；自动按 `CUDA_VISIBLE_DEVICES` 映射物理卡 `--id`）。

> [!WARNING]
> **为什么不直接以硬件降频位作为异常判据？**
> 在本机 Tesla V100 + 580 驱动环境下，`hw_slowdown` 与 `hw_power_brake` 两位在空闲 `135 MHz` 时亦常亮（掩码 `0x88` 为常态）。因此报表仅如实记录降频位，真正触发环境警告的判据为以下四条可验证信号：
> 1. 延迟相对标准差 `rsd_pct > 2%`（最直接的环境波动信号）；
> 2. 轮间 SM 时钟跳变超过 5 个百分点 **且** 延迟 `rsd_pct > 1%`；
> 3. SM 时钟低于 60% 满频（未能进入稳态）；
> 4. 功耗逼近上限且时钟 `< 95%`，或 GPU 温度 `>= 85 °C`。

软件栈关键开关同步落盘至 `env` 字段：`torch` / `CUDA` / `cuDNN` 版本、`cudnn.benchmark`、TF32 开关、`float32_matmul_precision`、`PYTORCH_CUDA_ALLOC_CONF`、`CUDA_VISIBLE_DEVICES`，确保跨天对比可追溯。

---

## 输出示例

```text
== bench ==
z-image-turbo | preset v100_sm70 | 1024px / 9 step | warmup 1 + repeats 3
加载    8.3 s | 条件准备  0.00 s
加载后：SM 1372/1380 MHz (99.4%) | mem 877 MHz | temp 39°C | power 37.6/250 W | 降频位：hw_slowdown, hw_power_brake
测量后：SM 1357/1380 MHz (98.3%) | mem 877 MHz | temp 49°C | power 37.8/250 W | 降频位：hw_slowdown, hw_power_brake
端到端  41.98 s（中位，n=3）| 每 forward   4565 ms | VAE  0.89 s | 峰值 14.10 GiB (保留 17.50)
离散度 ±0.24%  (min 4557 / max 4583 ms；各轮 [4556.8, 4564.9, 4583.1])
每步中位 4568 ms | 首步 4559 ms | 墙钟 42.00 s
```

---

## 多步数长周期基准（`9 / 36 / 72 / 144 / 200 steps`）

长周期采样测试用于验证：**跨步数缩放线性度、长程热稳态（是否存在降频）、显存分配器稳定性（是否随步数泄漏）与在线预缩放数值稳健性**。

- **断点续跑（`--skip-existing`）**：开启后跳过已存在且有效的单组 JSON（要求 `kind == "bench"`、`img_nan == False`、`n >= repeats`、`ms_per_fwd > 0` 且所有 `assertions` 通过），未跑完中断后可直接续跑；加 `--dry-run` 可预览全部子进程命令而不加载模型。
- **编排脚本 [`scripts/bench_steps.sh`](../scripts/bench_steps.sh)**：默认每轮采样 GPU 状态（`--gpu-samples 1`），运行结束后自动产出：
  - 单组原始 JSON 与出图：`results/bench_<model>_<preset>_<size>_<steps>step_<tag>.{json,png}`
  - 单步 A/B 对比 JSON：`results/compare_<model>_<size>_<steps>step_<tag>.json`
  - 多步数总汇总 JSON：`results/compare_steps_<model>_<size>_<tag>.json`（单档 sweep 为 `bench_steps_*.json`）
  - 扁平化绘图 CSV 与 Markdown 汇总：`results/bench_steps_data_<model>_<tag>.csv`、`results/bench_steps_report_<model>_<tag>.md`
  - 多步数趋势图与运行日志：`results/bench_steps_<model>_<size>_<tag>.png`、`results/logs/`

### V100 实测结果（`z-image-turbo`，`1024×1024`，`warmup=1, repeats=3`）

> [!IMPORTANT]
> **口径**：下表是 `+fused_kernels`（S5）**之前**那次长周期实测的完整记录。
> S5 的收益是**每 forward 固定量**：同机同日 A/B 实测 `4595 → 3806 ms`（−789 ms/forward），
> 与步数无关（9 步端到端 `42.25 → 35.15 s`，见 [README](../README.md#1-z-image-turbo-10241024--9-steps-逐级消融对比含-baseline)）。
> 因此本表 `v100_sm70` 列每行按 `−789 ms × steps` 校正即可，例如 200 步约再省 `158 s`（`944 → ~786 s`）。
> 重跑：`bash scripts/bench_steps.sh`。

![Multi-Step Scaling](assets/bench_v100_steps_scaling.png)

| Steps | Preset | 端到端 (s) | 端到端加速 | 每 Forward (ms) | RSD | 峰值显存 Alloc/Resv (GiB) | SM 时钟 / 温度 | vs bf16 SSIM |
|---:|---|---:|---:|---:|---:|---|---|---:|
| 9 | `noop` / `v100_sm70` | 229.03 / **42.73** | **5.36×** | 24829 / **4607** | ±0.32% / ±0.20% | 17.60/27.30 → **14.10/17.50** | 89%/58–62°C · **95%/57–59°C** | 0.9777 |
| 36 | `noop` / `v100_sm70` | 902.40 / **168.95** | **5.34×** | 24922 / **4668** | ±0.00% / ±0.11% | 17.60/27.30 → **14.10/17.50** | 89%/63°C · **99%/64–65°C** | 0.9700 |
| 72 | `noop` / `v100_sm70` | 1799.43 / **337.29** | **5.33×** | 24920 / **4672** | ±0.03% / ±0.04% | 17.60/27.30 → **14.10/17.50** | 94%/63°C · **91%/65°C** | 0.9835 |
| 144 | `noop` / `v100_sm70` | 3593.87 / **675.41** | **5.32×** | 24921 / **4684** | ±0.01% / ±0.05% | 17.60/27.30 → **14.10/17.50** | 98%/63–64°C · **90%/66°C** | 0.9941 |
| 200 | `noop` / `v100_sm70` | 5008.49 / **944.08** | **5.31×** | 25016 / **4715** | ±0.09% / ±0.02% | 17.60/27.30 → **14.10/17.50** | 92%/66–68°C · **94%/69–70°C** | 0.9929 |

实测显示：在长达 15.5 小时的连续测算中，全部组别 `rsd_pct <= 0.32%`、GPU 最高温度 `70 °C`（未触及 `85 °C` 温度墙）、SM 时钟保持 `89%–99%`，显存占用不随步数增加。

---

## 已知边界

- **单 Prompt / 单 Seed 测速**：`bench` 专注性能回归，不执行多 Prompt 画质矩阵；画质验收由 `validate --fp32-ref` 负责，固定 5 条标准 Prompt 定义见 [`volta_t2iopt/prompts.py`](../volta_t2iopt/prompts.py)。
- **离散点采样**：时钟/功耗仅在轮间采集，不塞入逐 step 热路径（避免 50–100 ms 的 `nvidia-smi` 调用污染计时）。
- **单卡范围**：当前仅在单卡环境验证，多卡或 MPS 需按 rank 分别落盘汇总。
- **`--compare` 子进程隔离**：每档独立子进程，总耗时为各档之和，不支持嵌套 `--compare`。
- **汇总文件自动隔离**：`compare`、`compare_steps`、`bench_steps` 汇总 JSON 与逐行 `bench` 产物通过 `kind` 字段严格区分，`volta-t2iopt report` 不会重复统计。
- **长步数耗时参考**：V100 `1024²`（`warmup=1 + repeats=3`）跑完 `9/36/72/144/200` 全套时，`v100_sm70` 约 `2.4 h`、`noop` 基线约 `12.8 h`，建议配合 `--skip-existing` 后台运行。
- **历史产物兼容**：落盘 JSON 通过 `kind` 字段区分 `bench` / `validate` / `profile`；早期脚本时代无 `kind` 字段的产物在报表中标注为 `legacy` 并按字段形状兜底解析。
