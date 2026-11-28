# bench 的测量口径

`bench` 要回答的是"**这张卡跑这个模型、这一档优化，一次出图要多久**"。
这个数字只有满足四个条件才值得写进 README：预热过、重复过、知道离散度、知道跑的时候 GPU 在什么状态。
下面就是这四个条件的实现方式和已知边界。

## 命令

```bash
# 单档：预热 1 轮 + 测量 3 轮，报中位数
volta-t2iopt bench --preset v100_sm70 --size 1024 --steps 9

# A/B：每档在独立子进程里跑（显存/allocator 状态不互相污染），第一档为基准
volta-t2iopt bench --compare noop v100_sm70 --size 1024 --steps 9

# 回归门限（CI 用）：超出即非 0 退出
volta-t2iopt bench --preset v100_sm70 --assert-max-ms-per-fwd 4700
volta-t2iopt bench --compare noop v100_sm70 --assert-min-speedup 5.0

# 汇总已落盘结果
volta-t2iopt report                 # 端到端总表
volta-t2iopt report --compare       # 同分辨率同步数的 A/B 加速表
```

## 测什么、不测什么

一次出图拆成四段，报表里分开写，**不合并成一个模糊的"总时间"**：

| 段 | 字段 | 说明 |
|---|---|---|
| 权重加载 | `load_s` | 只出现一次，不进 `ms/fwd`；日志里的加载路径/耗时由 `load_optimized` 决定 |
| 条件准备 | `te_ms` | 文本编码或读缓存；旧版恒为 0（口径漏洞），现在是实测墙钟 |
| 采样 | `denoise_ms` / `ms_per_fwd` | `steps` 次 forward 的 CUDA event 跨度；扩散性能的主指标 |
| 解码 | `vae_ms` | 直接包住 `vae.decode` 计时（不靠"总数减每步间隔"估算） |

端到端：`end_to_end_ms = te_ms + denoise_ms + vae_ms`。
峰值显存同时记 allocated 与 reserved：前者是真实占用，后者决定"还能不能再加一档分辨率"。

## 预热 + 重复

```
--warmup 1 --repeats 3     # 默认值
```

- **预热轮不参与统计**。它存在的意义是把 SM 时钟从空闲（V100 是 135 MHz）推到稳态、
  让 allocator 拿到缓存块、让首次 kernel 完成 JIT —— 这些都会让第一轮明显偏慢。
  实测（512²/2 步，v100_sm70）：`--warmup 0 --repeats 1` 是 **1237 ms/fwd**（首步 1370 ms）；
  `--warmup 1 --repeats 3` 是 **1105 ms/fwd**。冷启动多付约 12%，正好被第一轮吃掉。
- **测量轮全部保留**，落盘字段：`latency.<key>.{n, median, mean, min, max, std, rsd_pct}`，
  以及每轮原始值 `latency.per_run_ms_per_fwd`、每步分布 `latency.step_ms`、首步 `first_step_ms`。
- 结论用**中位数**。`rsd_pct > 2%` 会在输出里直接警告"环境在动，请重跑"；
  `n < 3` 会被标成冒烟测试。README 里的性能数字要求 n ≥ 3。
- `--runs N` 是旧参数的兼容别名（等价 `--repeats N`），保留是为了不破坏已有脚本。

## GPU 状态留痕

每次 bench 落盘三处快照（`gpu_before` / `gpu_during` / `gpu_after`，来自 `nvidia-smi`）：
SM 时钟与满频百分比、显存时钟、温度、功耗/功耗上限、`clocks_throttle_reasons.active` 位掩码。
`gpu_before` 在加载后取，`gpu_during` / `gpu_after` 在测量轮间隙取（不进计时窗口；默认 `--gpu-samples 0` 只在测量轮首尾各采一次，传正整数按间隔采样；查询 `nvidia-smi` 时按 `CUDA_VISIBLE_DEVICES` 映射物理卡 `--id`）。

**为什么不直接拿降频位当判据**：这台 V100 + 580 驱动上，`hw_slowdown` + `hw_power_brake`
两位在**空闲 135 MHz 时也常亮**（掩码 0x88 是常态），所以报表只陈述位，警告交给四条可验证的信号：

1. 延迟离散度 > 2%（最直接的“环境在动”信号）；
2. 轮间 SM 时钟跳变 > 5 个百分点 **且** 延迟 rsd > 1%（两者同时成立才算真漂移）；
3. 时钟 < 60% 满频（根本没进入稳态）；
4. 功耗接近上限且时钟 < 95%，或温度 ≥ 85 °C。

软件栈同样落盘（`env` 字段）：torch / CUDA / cudnn 版本、`cudnn.benchmark`、TF32 开关、
`float32_matmul_precision`、`PYTORCH_CUDA_ALLOC_CONF`、`CUDA_VISIBLE_DEVICES`。
这些开关会改变内核选择，不记录就无法解释两次测量为什么不一样。

## 输出示例

```
== bench ==
z-image-turbo | preset v100_sm70 | 1024px / 9 step | warmup 1 + repeats 3
加载    8.3 s | 条件准备  0.00 s
加载后：SM 1372/1380 MHz (99.4%) | mem 877 MHz | temp 39°C | power 37.6/250 W | 降频位：hw_slowdown, hw_power_brake
测量后：SM 1357/1380 MHz (98.3%) | mem 877 MHz | temp 49°C | power 37.8/250 W | 降频位：hw_slowdown, hw_power_brake
端到端  41.98 s（中位，n=3）| 每 forward   4565 ms | VAE  0.89 s | 峰值 14.10 GiB (保留 17.50)
离散度 ±0.24%  (min 4557 / max 4583 ms；各轮 [4556.8, 4564.9, 4583.1])
每步中位 4568 ms | 首步 4559 ms | 墙钟 42.00 s
```

## 已知边界（诚实清单）

- **时间只测一个 prompt / 一个 seed**。`bench` 是性能工具，不做 5 条 prompt 的质量矩阵；
  质量协议在 `validate` + `fp32-ref` 那边，prompt 表见 `prompts.py`。
- **时钟采样是点采样**，只在每轮之间（`gpu_during` / `gpu_after`）各一次，不做逐 step 的
  功耗/时钟曲线——把 50–100 ms 的 `nvidia-smi` 调用塞进热路径会污染计时。因此“轮间时钟跳变”
  只在延迟也离散时才算信号（见上文第 2 条）。
- **多卡 / MPS 不在覆盖范围**：本库只在单卡上验证过，多卡需要按 rank 分别落盘与汇总。
- `--compare` 每档一个子进程，总耗时是各档之和；别在 `--compare` 里再套 `--compare`。
- 落盘 JSON 的 `kind` 字段区分 `bench` / `validate` / `profile`；
  没有 `kind` 的历史产物（脚本时代）在报表里标 `legacy`，只按字段形状兜底识别。
