# AGENTS.md — 协作约定（volta-t2iopt）

面向在本仓库工作的编码代理 / 协作者。改动代码前请先读一遍本文件。

## 1. 提交纪律（最重要）

**一个特性 = 一个提交。完成即提交，不要攒批。**

本项目的默认习惯曾经是「一次大特性 = 一批未提交改动」，2026-12-05 为此付过代价：
MiniMax-H3-Image 适配（适配器 + 预设 + 示例 + 脚本 + 文档 + `quant_prescale` pass + web UI
负向提示等）从未提交过，整批都在工作区里。当需要撤销这一个特性时，**git 无法表达这个回退**
——`git revert` / `git reset --hard` 只能整批退回上一个提交，没有任何提交边界可以用来切分。
最后只能人工区分哪些 hunk 属于 minimax、哪些属于同时在做 web UI / engine / serving，
再配一份快照兜底，才勉强退回干净状态。

所以：

- 一个 pass / 一个 adapter / 一个 API 端点 / 一次文档同步 = 一次 commit，各自带能复现的测试。
- 大特性拆成可独立回退的提交序列：`feat(adapter): 骨架 + registry` → `feat(adapter): 生成路径`
  → `feat(adapter): 图生图/参考图` → `docs: ...`。
- 提交信息写清「做了什么 + 为什么 + 验证方式」，不要写「update」「fix」。
- 不要让工作区长期停留在 dirty 状态；确实要探索时，先开分支。

## 2. 回退 / 高风险操作前的兜底

动手删除、重置、重构之前，先留一条可恢复路径（顺序按性价比）：

```bash
# a) 最轻量：把整个工作区（含未跟踪文件）快照成一个提交，不动工作区
git add -A && T=$(git write-tree) && \
  git branch -f backup/$(date +%Y%m%d-%H%M) $(git commit-tree "$T" -p HEAD -m "backup: wip") && \
  git reset -q

# b) 常规：带未跟踪文件的 stash
git stash push -u -m "before <操作名>"

# c) 极端：tar 快照（排除 .venv / results / __pycache__）
tar -czf /tmp/$(basename $PWD)_$(date +%Y%m%d-%H%M%S).tar.gz \
  --exclude=.venv --exclude=results --exclude=__pycache__ --exclude=.git .
```

回退执行完，要**向用户报告**：删了什么、保了什么、恢复命令是什么、备份在哪里；
备份分支在用户确认不再需要后再删（`git branch -D backup/...`）。

## 3. 验证门槛

改动后必须跑，全绿才能说「完成」：

```bash
.venv/bin/python -m pytest -q          # 当前基线：162 项通过（纯 CPU，不需要权重）
```

- 涉及 CUDA / Triton / 真机性能的改动，另外说明「未在真机验证」而不是含糊带过。
- 新增 pass / adapter / 端点都要带测试；测试不要依赖下载权重（用替身层 / 假 pipeline）。
- 修改 `config.py`、`presets/*.toml`、`passes/__init__.py` 的默认组合时，
  同步更新 `tests/test_config.py`、`tests/test_capability_policy.py`、`tests/test_presets_shipped.py`。

## 4. 文档口径

- 文档里的每个数字都要有实测来源（`results/` 下的 json/png、`docs/EVIDENCE.md` 记录）。
- 区分「逐位一致」与「质量可用」：S5 点算子融合是逐位等价；精度迁移路径只能报 SSIM/relL2。
- 不写没跑过的东西；做不到的部分放进「已知边界与路线图」，明确标注未验证。

## 5. 当前范围

- 支持的适配器：Z-Image-Turbo / Qwen-Image-2.1-Turbo / FLUX.1 / SD3 / SD3.5 / SDXL / Generic
  （`volta_t2iopt/models/`）。Qwen-Image-2.1-Turbo 的 TE（17.5 GB）与 DiT（14 GB）不能同时驻留 32 GB 卡：
  条件缓存走 `load_for_encoding`（只加载 TE），推理只加载 DiT + VAE；参考图（TI2I）同理走
  `cache cond --image` + `--cond`，运行时不加载 TE。**在线服务（任意 prompt）用 `--te-quant nf4`**：
  TE 压到 5.96 GiB 后才能与 13.9 GiB 主干同驻；加载顺序必须是「主干 → 打补丁 → 挂 TE」
  （`ModelAdapter.attach_text_encoder`），否则 `hybrid_linear` 会 OOM 并被静默降级成跳过。见 §9.11。
- **MiniMax-H3-Image 支持已于 2026-12-05 整体撤销，不要重新引入**（含其配套的 `quant_prescale`
  pass、`example/11_*`、`docs/MINIMAX_H3_IMAGE.md`、`scripts/*_minimax_h3*`）。若要重新支持，
  当作一个新特性从提交边界干净的起点重做，并按第 1、2 节分批提交。
- 实验产物写 `results/`（已在 `.gitignore`），不要提交图片 / json 结果。

## 6. 环境

- Python 3.11，`.venv/` 内 `torch 2.8.0+cu128`（`pyproject.toml` 已 pin `torch<2.9` 以保留 Volta 支持）。
- 目标 GPU：Volta / Turing（sm_70 / sm_75），无 bf16 张量核，只有 fp16 张量核。
