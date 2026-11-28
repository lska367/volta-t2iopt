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

# 4. 性能回归门限（超出阈值即以非 0 状态码退出）
volta-t2iopt bench --preset v100_sm70 --assert-max-ms-per-fwd 4700
volta-t2iopt bench --compare noop v100_sm70 --assert-min-speedup 5.0

# 5. 汇总已落盘结果
volta-t2iopt report                 # 端到端总表
volta-t2iopt report --compare       # 同分辨率、同步数的 A/B 加速表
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

## 已知边界

- **单 Prompt / 单 Seed 测速**：`bench` 专注性能回归，不执行多 Prompt 画质矩阵；画质验收由 `validate --fp32-ref` 负责，固定 5 条标准 Prompt 定义见 [`volta_t2iopt/prompts.py`](../volta_t2iopt/prompts.py)。
- **离散点采样**：时钟/功耗仅在轮间采集，不塞入逐 step 热路径（避免 50–100 ms 的 `nvidia-smi` 调用污染计时）。
- **单卡范围**：当前仅在单卡环境验证，多卡或 MPS 需按 rank 分别落盘汇总。
- **`--compare` 子进程隔离**：每档独立子进程，总耗时为各档之和，不支持嵌套 `--compare`。
- **历史产物兼容**：落盘 JSON 通过 `kind` 字段区分 `bench` / `validate` / `profile`；早期脚本时代无 `kind` 字段的产物在报表中标注为 `legacy` 并按字段形状兜底解析。
