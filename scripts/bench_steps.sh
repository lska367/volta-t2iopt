#!/usr/bin/env bash
set -euo pipefail
export PYTHONUNBUFFERED=1

# 多步数基准测试脚本（默认测算 9 / 36 / 72 / 144 / 200 步）
# 说明：
#   - 每组 (size, steps, preset) 在独立子进程中运行，防止显存/allocator 状态污染。
#   - 默认启用 --skip-existing 断点续跑；传 --force 可强制全量重跑。
#   - 传 --dry-run 可只打印完整子进程命令，不加载模型也不执行推理。

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

if [[ -z "${PYTHON_BIN:-}" ]]; then
  if [[ -x "${REPO_ROOT}/.venv/bin/python" ]]; then
    PYTHON_BIN="${REPO_ROOT}/.venv/bin/python"
  else
    PYTHON_BIN="python3"
  fi
fi

MODEL="${MODEL:-z-image-turbo}"
PRESETS="${PRESETS:-noop v100_sm70}"
BASELINE="${BASELINE:-}"
SIZES="${SIZES:-1024}"
STEPS_LIST="${STEPS_LIST:-9 36 72 144 200}"
WARMUP="${WARMUP:-1}"
REPEATS="${REPEATS:-3}"
SEED="${SEED:-0}"
PROMPT="${PROMPT:-portrait}"
TAG="${TAG:-steps}"
OUT_DIR="${OUT_DIR:-${REPO_ROOT}/results}"
GPU_SAMPLES="${GPU_SAMPLES:-1}"
MODEL_PATH="${MODEL_PATH:-}"

SKIP_EXISTING=1
DRY_RUN=0
NO_PLOT=0
LATENTS=0
MEASURE=0

usage() {
  cat <<'EOF'
用法:
  scripts/bench_steps.sh [选项]

默认测算:
  --steps-list "9 36 72 144 200"
  --presets    "noop v100_sm70"
  --sizes      "1024"
  --warmup 1 --repeats 3 --tag steps --skip-existing

常用选项:
  --model <name>         模型名或路径（默认: z-image-turbo）
  --path <dir>           显式模型权重目录
  --presets "<p1 p2...>" 空格分隔 preset 列表；单个走 --preset，多个走 --compare
  --baseline <preset>    对比基准 preset（默认 presets 第一个）
  --sizes "<s1 s2...>"   空格分隔分辨率列表（默认: "1024"）
  --steps-list "<...>"   空格分隔步数列表（默认: "9 36 72 144 200"）
  --warmup <n>           预热轮数（默认: 1）
  --repeats <n>          测量轮数（默认: 3）
  --seed <n>             随机种子（默认: 0）
  --prompt <text>        Prompt 名或文本（默认: portrait）
  --tag <str>            输出文件标签（默认: steps）
  --out <dir>            结果输出目录（默认: <repo>/results）
  --gpu-samples <n>      每 n 轮采样 GPU 状态（默认: 1，每轮采样；传 0 仅首尾采样）
  --latents              抓最后一步 latent
  --measure              探针附加 GEMM/SDPA 微基准
  --force                关闭断点续跑，强制重跑已存在的结果
  --no-plot              完成后跳过多步数趋势图绘制
  --dry-run              仅打印将执行的命令，不加载模型也不运行
  -h, --help             显示本帮助

Tesla V100-32GB (1024x1024, warmup=1 + repeats=3, 9+36+72+144+200 = 461 steps) 耗时参考:
  - v100_sm70 单档全套 (~4.67 s/step × 4 轮 × 461): 约 2.4 小时
  - noop 基线全套     (~24.88 s/step × 4 轮 × 461): 约 12.8 小时
  建议配合 tmux/nohup 运行，或先用 --dry-run / --presets "v100_sm70" --repeats 1 预演。

示例:
  # 1. 仅预览即将执行的全部子进程命令（不跑模型）
  scripts/bench_steps.sh --dry-run

  # 2. 仅测算优化档 v100_sm70 的 9/36/72/144/200 步
  scripts/bench_steps.sh --presets "v100_sm70"

  # 3. 运行 noop vs v100_sm70 全套 9/36/72/144/200 步对比并后台留日志
  nohup scripts/bench_steps.sh > bench_steps.nohup.log 2>&1 &
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --model) MODEL="$2"; shift 2 ;;
    --path) MODEL_PATH="$2"; shift 2 ;;
    --presets) PRESETS="$2"; shift 2 ;;
    --baseline) BASELINE="$2"; shift 2 ;;
    --sizes) SIZES="$2"; shift 2 ;;
    --steps-list) STEPS_LIST="$2"; shift 2 ;;
    --warmup) WARMUP="$2"; shift 2 ;;
    --repeats) REPEATS="$2"; shift 2 ;;
    --seed) SEED="$2"; shift 2 ;;
    --prompt) PROMPT="$2"; shift 2 ;;
    --tag) TAG="$2"; shift 2 ;;
    --out) OUT_DIR="$2"; shift 2 ;;
    --gpu-samples) GPU_SAMPLES="$2"; shift 2 ;;
    --latents) LATENTS=1; shift ;;
    --measure) MEASURE=1; shift ;;
    --force) SKIP_EXISTING=0; shift ;;
    --no-plot) NO_PLOT=1; shift ;;
    --dry-run) DRY_RUN=1; shift ;;
    -h|--help) usage; exit 0 ;;
    *)
      echo "[error] 未知参数: $1" >&2
      usage >&2
      exit 2
      ;;
  esac
done

read -r -a PRESET_ARR <<< "${PRESETS}"
read -r -a SIZE_ARR <<< "${SIZES}"
read -r -a STEP_ARR <<< "${STEPS_LIST}"

if [[ ${#PRESET_ARR[@]} -eq 0 || ${#SIZE_ARR[@]} -eq 0 || ${#STEP_ARR[@]} -eq 0 ]]; then
  echo "[error] --presets / --sizes / --steps-list 均不能为空" >&2
  exit 2
fi

CMD=(
  "${PYTHON_BIN}" -m volta_t2iopt.cli bench
  --model "${MODEL}"
)

if [[ ${#PRESET_ARR[@]} -eq 1 ]]; then
  CMD+=(--preset "${PRESET_ARR[0]}")
else
  CMD+=(--compare "${PRESET_ARR[@]}")
  if [[ -n "${BASELINE}" ]]; then
    CMD+=(--baseline "${BASELINE}")
  fi
fi

CMD+=(
  --sizes "${SIZE_ARR[@]}"
  --steps-list "${STEP_ARR[@]}"
  --warmup "${WARMUP}"
  --repeats "${REPEATS}"
  --seed "${SEED}"
  --prompt "${PROMPT}"
  --out "${OUT_DIR}"
  --markdown
)

if [[ -n "${TAG}" ]]; then
  CMD+=(--tag "${TAG}")
fi
if [[ -n "${MODEL_PATH}" ]]; then
  CMD+=(--path "${MODEL_PATH}")
fi
if [[ "${GPU_SAMPLES}" -gt 0 ]]; then
  CMD+=(--gpu-samples "${GPU_SAMPLES}")
fi
if [[ "${LATENTS}" -eq 1 ]]; then
  CMD+=(--latents)
fi
if [[ "${MEASURE}" -eq 1 ]]; then
  CMD+=(--measure)
fi
if [[ "${SKIP_EXISTING}" -eq 1 ]]; then
  CMD+=(--skip-existing)
fi
if [[ "${DRY_RUN}" -eq 1 ]]; then
  CMD+=(--dry-run)
fi

echo "============================================================"
echo "volta-t2iopt Multi-Step Benchmark"
echo "  repo        : ${REPO_ROOT}"
echo "  python      : ${PYTHON_BIN}"
echo "  model       : ${MODEL}"
echo "  presets     : ${PRESET_ARR[*]}"
echo "  sizes       : ${SIZE_ARR[*]}"
echo "  steps_list  : ${STEP_ARR[*]}"
echo "  warmup/reps : ${WARMUP} / ${REPEATS}"
echo "  out_dir     : ${OUT_DIR}"
echo "  tag         : ${TAG:-<none>}"
echo "  skip_exist  : ${SKIP_EXISTING}"
echo "  dry_run     : ${DRY_RUN}"
echo "============================================================"

cd "${REPO_ROOT}"

if [[ "${DRY_RUN}" -eq 1 ]]; then
  "${CMD[@]}"
  exit 0
fi

mkdir -p "${OUT_DIR}/logs"
LOG_FILE="${OUT_DIR}/logs/bench_steps_${TAG:-run}_$(date +%Y%m%d_%H%M%S).log"

echo "[info] 日志文件: ${LOG_FILE}"
BENCH_RC=0
"${CMD[@]}" 2>&1 | tee "${LOG_FILE}" || BENCH_RC=$?

REPORT_MD="${OUT_DIR}/bench_steps_report_${MODEL}_${TAG:-run}.md"
REPORT_CMD=(
  "${PYTHON_BIN}" -m volta_t2iopt.cli report
  --dir "${OUT_DIR}" --what bench --by-steps --markdown
)
if [[ -n "${BASELINE}" ]]; then
  REPORT_CMD+=(--baseline-preset "${BASELINE}")
elif [[ ${#PRESET_ARR[@]} -gt 1 ]]; then
  REPORT_CMD+=(--baseline-preset "${PRESET_ARR[0]}")
fi

if "${REPORT_CMD[@]}" > "${REPORT_MD}"; then
  echo "[info] Markdown 汇总报告已保存: ${REPORT_MD}"
else
  echo "[warn] 生成 Markdown 汇总报告失败（不影响已落盘 JSON）" >&2
fi

CSV_OUT="${OUT_DIR}/bench_steps_data_${MODEL}_${TAG:-run}.csv"
if "${PYTHON_BIN}" - "${OUT_DIR}" "${MODEL}" "${TAG}" "${CSV_OUT}" <<'PY'
import csv
import json
import sys
from pathlib import Path

from volta_t2iopt.analysis.report import latency_value, measurement_count

out_dir = Path(sys.argv[1])
model = sys.argv[2]
tag = sys.argv[3]
csv_out = Path(sys.argv[4])

pattern = f"bench_{model}_*_{tag}.json" if tag else f"bench_{model}_*.json"
rows = []
for jf in sorted(out_dir.glob(pattern)):
    try:
        blob = json.loads(jf.read_text())
    except (OSError, json.JSONDecodeError, UnicodeDecodeError):
        continue
    if not isinstance(blob, dict) or blob.get("kind") != "bench":
        continue
    lat = blob.get("latency") or {}
    fwd = lat.get("ms_per_fwd") or {}
    first_step = lat.get("first_step_ms") or {}
    gpu = blob.get("gpu_during") or blob.get("gpu_after") or blob.get("gpu_before") or {}
    rows.append({
        "model": blob.get("model", ""),
        "preset": blob.get("preset", ""),
        "size": blob.get("size", ""),
        "steps": blob.get("steps", ""),
        "forwards": blob.get("forwards", ""),
        "warmup": blob.get("warmup", ""),
        "repeats": blob.get("repeats", ""),
        "n": measurement_count(blob),
        "load_s": blob.get("load_s", ""),
        "te_ms": latency_value(blob, "te_ms") if latency_value(blob, "te_ms") is not None else blob.get("te_ms", ""),
        "denoise_ms": latency_value(blob, "denoise_ms") or "",
        "vae_ms": latency_value(blob, "vae_ms") or "",
        "end_to_end_ms": latency_value(blob, "end_to_end_ms") or latency_value(blob, "total_ms") or "",
        "wall_ms": latency_value(blob, "wall_ms") or "",
        "ms_per_fwd": latency_value(blob, "ms_per_fwd") or "",
        "ms_per_fwd_min": fwd.get("min", ""),
        "ms_per_fwd_max": fwd.get("max", ""),
        "ms_per_fwd_rsd_pct": fwd.get("rsd_pct", ""),
        "first_step_ms": first_step.get("median", ""),
        "peak_gib": latency_value(blob, "peak_gib", "max") or latency_value(blob, "peak_gib") or "",
        "peak_reserved_gib": latency_value(blob, "peak_reserved_gib", "max") or latency_value(blob, "peak_reserved_gib") or "",
        "sm_clock_mhz": gpu.get("sm_clock_mhz", ""),
        "clock_pct": gpu.get("clock_pct", ""),
        "temp_c": gpu.get("temp_c", ""),
        "power_w": gpu.get("power_w", ""),
        "img_nan": blob.get("img_nan", ""),
        "json_file": jf.name,
    })

rows.sort(key=lambda r: (int(r["size"] or 0), int(r["steps"] or 0), str(r["preset"])))
fields = [
    "model", "preset", "size", "steps", "forwards", "warmup", "repeats", "n",
    "load_s", "te_ms", "denoise_ms", "vae_ms", "end_to_end_ms", "wall_ms",
    "ms_per_fwd", "ms_per_fwd_min", "ms_per_fwd_max", "ms_per_fwd_rsd_pct",
    "first_step_ms", "peak_gib", "peak_reserved_gib",
    "sm_clock_mhz", "clock_pct", "temp_c", "power_w", "img_nan", "json_file",
]
with csv_out.open("w", newline="", encoding="utf-8") as fh:
    writer = csv.DictWriter(fh, fieldnames=fields)
    writer.writeheader()
    writer.writerows(rows)
print(f"[info] 扁平化绘图数据 CSV 已保存: {csv_out} ({len(rows)} 行)")
PY
then
  :
else
  echo "[warn] 导出 CSV 失败（不影响已落盘 JSON）" >&2
fi

if [[ "${NO_PLOT}" -eq 0 ]]; then
  for sz in "${SIZE_ARR[@]}"; do
    PLOT_PNG="${OUT_DIR}/bench_steps_${MODEL}_${sz}_${TAG:-run}.png"
    PLOT_CMD=(
      "${PYTHON_BIN}" -m volta_t2iopt.analysis.plot
      --mode steps
      --dir "${OUT_DIR}"
      --out "${PLOT_PNG}"
      --model "${MODEL}"
      --size "${sz}"
      --steps-list "${STEP_ARR[@]}"
      --presets "${PRESET_ARR[@]}"
      --tag "${TAG}"
    )
    if "${PLOT_CMD[@]}"; then
      echo "[info] 多步数趋势图已保存: ${PLOT_PNG}"
    else
      echo "[warn] 绘制 ${sz}px 多步数趋势图失败（可能缺少 matplotlib 或部分数据未齐全），已跳过" >&2
    fi
  done
fi

exit "${BENCH_RC}"
