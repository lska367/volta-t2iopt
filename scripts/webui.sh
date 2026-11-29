#!/usr/bin/env bash
# 一键启动 / 停止 volta-t2iopt 推理后端（serve）+ 交互式 Web 界面（example/09_web_ui.py）。
#
# 用法：
#   scripts/webui.sh                 # 前台启动：先起后端并等待就绪，再起 Web；Ctrl+C 同时停止两者
#   scripts/webui.sh start -d        # 后台启动（nohup），日志与 PID 写入 results/webui/
#   scripts/webui.sh stop            # 停止后台启动的两个服务
#   scripts/webui.sh restart [-d]    # 停止后重新启动
#   scripts/webui.sh status          # 查看进程 / 端口 / 健康状态 / 正在执行的任务
#   scripts/webui.sh logs [backend|web]   # 跟随查看日志（默认 backend）
#   scripts/webui.sh --demo          # 零权重 Demo 模式（不加载模型，只起 Web）
#
# 可用环境变量（括号内为默认值）：
#   MODEL (z-image-turbo)      PRESET (auto)          TE_MODE (offload：offload|with|none)
#   BACKEND_HOST (127.0.0.1)   BACKEND_PORT (8080)    WEB_HOST (127.0.0.1)   WEB_PORT (7860)
#   HEALTH_TIMEOUT (600 秒)    SKIP_CHECK (0：设为 1 跳过 torch/cuDNN 环境自检)
#   EXTRA_SERVE_ARGS ("")      额外传给 `volta-t2iopt serve` 的参数，如 "--warmup --vae-tiling"
#   PYTHON_BIN                 默认优先使用仓库内 .venv/bin/python
#
# 远程访问：WEB_HOST=0.0.0.0 scripts/webui.sh -d，或在本地 ssh -L 7860:127.0.0.1:7860 <server>
set -euo pipefail
export PYTHONUNBUFFERED=1

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${REPO_ROOT}"

if [[ -z "${PYTHON_BIN:-}" ]]; then
  if [[ -x "${REPO_ROOT}/.venv/bin/python" ]]; then PYTHON_BIN="${REPO_ROOT}/.venv/bin/python"; else PYTHON_BIN="python3"; fi
fi
MODEL="${MODEL:-z-image-turbo}"
PRESET="${PRESET:-auto}"
TE_MODE="${TE_MODE:-offload}"
BACKEND_HOST="${BACKEND_HOST:-127.0.0.1}"
BACKEND_PORT="${BACKEND_PORT:-8080}"
WEB_HOST="${WEB_HOST:-127.0.0.1}"
WEB_PORT="${WEB_PORT:-7860}"
HEALTH_TIMEOUT="${HEALTH_TIMEOUT:-600}"
SKIP_CHECK="${SKIP_CHECK:-0}"
EXTRA_SERVE_ARGS="${EXTRA_SERVE_ARGS:-}"

RUN_DIR="${REPO_ROOT}/results/webui"
BACKEND_PID="${RUN_DIR}/backend.pid"
WEB_PID="${RUN_DIR}/web.pid"
BACKEND_LOG="${RUN_DIR}/backend.log"
WEB_LOG="${RUN_DIR}/web.log"
BACKEND_URL="http://127.0.0.1:${BACKEND_PORT}"

c_info()  { printf '\033[1;32m[webui]\033[0m %s\n' "$*"; }
c_warn()  { printf '\033[1;33m[webui]\033[0m %s\n' "$*" >&2; }
c_err()   { printf '\033[1;31m[webui]\033[0m %s\n' "$*" >&2; }
die()     { c_err "$*"; exit 1; }

http_get() { curl -s --noproxy '*' -m "${2:-3}" "$1"; }
port_busy() { ss -ltn "( sport = :$1 )" 2>/dev/null | grep -q LISTEN; }
pid_alive() { [[ -f "$1" ]] && kill -0 "$(cat "$1")" 2>/dev/null; }

usage() { sed -n '2,22p' "$0" | sed 's/^# \{0,1\}//'; }

# ---------------------------------------------------------------------------
# 环境自检：拦截之前踩过的坑（CUDA 13 版 torch / cuDNN 无 sm_70 kernel）
# ---------------------------------------------------------------------------
env_check() {
  [[ "${SKIP_CHECK}" == "1" ]] && return 0
  [[ -x "${PYTHON_BIN}" ]] || command -v "${PYTHON_BIN}" >/dev/null || die "找不到 Python：${PYTHON_BIN}"
  c_info "环境自检（SKIP_CHECK=1 可跳过）..."
  if ! "${PYTHON_BIN}" - <<'PY'
import sys
try:
    import torch
except Exception as e:  # noqa: BLE001
    sys.exit(f"torch 导入失败：{e}")
print(f"  torch {torch.__version__} | CUDA {torch.version.cuda} | cuDNN {torch.backends.cudnn.version()}")
if not torch.cuda.is_available():
    sys.exit("CUDA 不可用（驱动 / torch 构建不匹配？）")
major, minor = torch.cuda.get_device_capability(0)
sm = f"sm_{major}{minor}"
print(f"  GPU  {torch.cuda.get_device_name(0)} ({sm})")
if sm not in torch.cuda.get_arch_list() and f"compute_{major}{minor}" not in torch.cuda.get_arch_list():
    sys.exit(f"当前 torch 未编译 {sm} kernel（Volta 请安装 torch==2.8.0 cu128，见 requirements.txt）")
try:  # 卷积走 cuDNN：残留的 CUDA 13 版 cuDNN 会在这里报 "unable to find an engine"
    x = torch.randn(1, 4, 32, 32, device="cuda", dtype=torch.float16)
    torch.nn.Conv2d(4, 4, 3).cuda().half()(x)
    torch.cuda.synchronize()
except Exception as e:  # noqa: BLE001
    sys.exit(f"cuDNN 卷积自检失败：{e}\n  可能残留了 nvidia-cudnn-cu13，参考：uv pip install --reinstall nvidia-cudnn-cu12==<torch 要求的版本>")
PY
  then
    die "环境自检未通过（上面是原因）"
  fi
}

serve_args() {
  local args=(serve --model "${MODEL}" --preset "${PRESET}" --host "${BACKEND_HOST}" --port "${BACKEND_PORT}" --quiet)
  case "${TE_MODE}" in
    offload) args+=(--offload-te) ;;
    with)    args+=(--with-te) ;;
    none)    ;;
    *) die "TE_MODE 只能是 offload / with / none，收到：${TE_MODE}" ;;
  esac
  # shellcheck disable=SC2206
  [[ -n "${EXTRA_SERVE_ARGS}" ]] && args+=(${EXTRA_SERVE_ARGS})
  printf '%s\n' "${args[@]}"
}

wait_backend_ready() {
  local pid="$1" waited=0
  c_info "等待后端加载模型并就绪（最长 ${HEALTH_TIMEOUT}s，日志：${BACKEND_LOG}）..."
  while (( waited < HEALTH_TIMEOUT )); do
    if ! kill -0 "${pid}" 2>/dev/null; then
      c_err "后端进程已退出，最后 30 行日志："
      tail -n 30 "${BACKEND_LOG}" >&2 || true
      return 1
    fi
    if http_get "${BACKEND_URL}/v1/health" 2 | grep -q '"loaded": true'; then
      c_info "后端就绪（${waited}s）：${BACKEND_URL}"
      return 0
    fi
    sleep 2; waited=$((waited + 2))
    (( waited % 20 == 0 )) && c_info "  ...已等待 ${waited}s"
  done
  c_err "等待超时（${HEALTH_TIMEOUT}s），可调大 HEALTH_TIMEOUT"
  return 1
}

wait_web_ready() {
  local pid="$1" waited=0
  while (( waited < 120 )); do
    kill -0 "${pid}" 2>/dev/null || { c_err "Web 进程已退出："; tail -n 20 "${WEB_LOG}" >&2 || true; return 1; }
    http_get "http://127.0.0.1:${WEB_PORT}/ui/config" 2 | grep -q '"mode"' && return 0
    sleep 1; waited=$((waited + 1))
  done
  c_err "Web 等待超时"; return 1
}

check_ports() {
  local demo="$1"
  if [[ "${demo}" != "1" ]] && port_busy "${BACKEND_PORT}"; then
    die "后端端口 ${BACKEND_PORT} 已被占用（已在运行？试试 scripts/webui.sh status / stop，或设置 BACKEND_PORT）"
  fi
  port_busy "${WEB_PORT}" && die "Web 端口 ${WEB_PORT} 已被占用（试试 scripts/webui.sh stop，或设置 WEB_PORT）"
  return 0
}

web_args() {
  local demo="$1"
  if [[ "${demo}" == "1" ]]; then
    printf '%s\n' example/09_web_ui.py --demo --host "${WEB_HOST}" --port "${WEB_PORT}" --quiet
  else
    printf '%s\n' example/09_web_ui.py --backend "${BACKEND_URL}" --host "${WEB_HOST}" --port "${WEB_PORT}" --quiet
  fi
}

print_ready() {
  local shown="${WEB_HOST}"; [[ "${shown}" == "0.0.0.0" ]] && shown="127.0.0.1"
  c_info "Web 界面 → http://${shown}:${WEB_PORT}"
}

# ---------------------------------------------------------------------------
# 前台模式：Ctrl+C 一起退出
# ---------------------------------------------------------------------------
start_foreground() {
  local demo="$1" bpid="" wpid=""
  check_ports "${demo}"
  mkdir -p "${RUN_DIR}"
  cleanup() {
    trap - INT TERM EXIT
    STOPPING=1
    echo
    c_info "正在停止..."
    [[ -n "${wpid}" ]] && kill "${wpid}" 2>/dev/null || true
    [[ -n "${bpid}" ]] && kill "${bpid}" 2>/dev/null || true
    wait 2>/dev/null || true
    c_info "已停止"
  }
  trap cleanup INT TERM EXIT

  if [[ "${demo}" != "1" ]]; then
    env_check
    mapfile -t sargs < <(serve_args)
    c_info "启动后端：volta-t2iopt ${sargs[*]}"
    "${PYTHON_BIN}" -m volta_t2iopt "${sargs[@]}" > >(tee "${BACKEND_LOG}") 2>&1 &
    bpid=$!
    wait_backend_ready "${bpid}" || exit 1
  fi
  mapfile -t wargs < <(web_args "${demo}")
  "${PYTHON_BIN}" "${wargs[@]}" > >(tee "${WEB_LOG}") 2>&1 &
  wpid=$!
  wait_web_ready "${wpid}" || exit 1
  print_ready
  c_info "按 Ctrl+C 停止全部服务"
  # 任一进程退出即整体退出
  wait -n ${bpid:+"${bpid}"} "${wpid}" || true
  [[ -z "${STOPPING:-}" ]] && c_warn "有服务进程意外退出，正在清理另一个（日志：${RUN_DIR}）" || true
}

# ---------------------------------------------------------------------------
# 后台模式：nohup + PID 文件
# ---------------------------------------------------------------------------
start_daemon() {
  local demo="$1"
  pid_alive "${BACKEND_PID}" && die "后端已在后台运行（PID $(cat "${BACKEND_PID}")），先执行 stop"
  pid_alive "${WEB_PID}" && die "Web 已在后台运行（PID $(cat "${WEB_PID}")），先执行 stop"
  check_ports "${demo}"
  mkdir -p "${RUN_DIR}"

  if [[ "${demo}" != "1" ]]; then
    env_check
    mapfile -t sargs < <(serve_args)
    c_info "后台启动后端：volta-t2iopt ${sargs[*]}"
    nohup setsid "${PYTHON_BIN}" -m volta_t2iopt "${sargs[@]}" > "${BACKEND_LOG}" 2>&1 < /dev/null &
    echo $! > "${BACKEND_PID}"
    if ! wait_backend_ready "$(cat "${BACKEND_PID}")"; then
      stop_all; exit 1
    fi
  fi
  mapfile -t wargs < <(web_args "${demo}")
  nohup setsid "${PYTHON_BIN}" "${wargs[@]}" > "${WEB_LOG}" 2>&1 < /dev/null &
  echo $! > "${WEB_PID}"
  wait_web_ready "$(cat "${WEB_PID}")" || { stop_all; exit 1; }
  print_ready
  c_info "日志：${RUN_DIR}/{backend,web}.log    停止：scripts/webui.sh stop"
}

stop_one() {
  local name="$1" pidfile="$2"
  if pid_alive "${pidfile}"; then
    local pid; pid="$(cat "${pidfile}")"
    kill -- "-${pid}" 2>/dev/null || kill "${pid}" 2>/dev/null || true   # setsid 后 PID 即进程组号
    for _ in $(seq 1 20); do kill -0 "${pid}" 2>/dev/null || break; sleep 0.5; done
    if kill -0 "${pid}" 2>/dev/null; then
      c_warn "${name} 未在 10s 内退出，强制结束"
      kill -9 -- "-${pid}" 2>/dev/null || kill -9 "${pid}" 2>/dev/null || true
    fi
    c_info "${name} 已停止（PID ${pid}）"
  else
    c_info "${name} 未在后台运行"
  fi
  rm -f "${pidfile}"
}

stop_all() {
  stop_one "Web" "${WEB_PID}"
  stop_one "后端" "${BACKEND_PID}"
}

status() {
  local s
  for pair in "后端:${BACKEND_PID}:${BACKEND_PORT}" "Web:${WEB_PID}:${WEB_PORT}"; do
    IFS=: read -r name pidfile port <<< "${pair}"
    if pid_alive "${pidfile}"; then s="运行中（PID $(cat "${pidfile}")）"; else s="未由本脚本后台运行"; fi
    port_busy "${port}" && s+="，端口 ${port} 监听中" || s+="，端口 ${port} 空闲"
    c_info "${name}：${s}"
  done
  local h; h="$(http_get "${BACKEND_URL}/v1/health" 2 || true)"
  if [[ -n "${h}" ]]; then
    c_info "健康检查：${h}"
    local p; p="$(http_get "${BACKEND_URL}/v1/progress" 2 || true)"
    [[ -n "${p}" ]] && c_info "进行中的任务：${p}" || true
  fi
}

# ---------------------------------------------------------------------------
cmd="start"; daemon=0; demo=0; target="backend"
while (( $# )); do
  case "$1" in
    start|stop|restart|status|logs) cmd="$1" ;;
    backend|web) target="$1" ;;
    -d|--daemon) daemon=1 ;;
    --demo) demo=1 ;;
    -h|--help) usage; exit 0 ;;
    *) usage; die "未知参数：$1" ;;
  esac
  shift
done

case "${cmd}" in
  start)
    if (( daemon )); then start_daemon "${demo}"; else start_foreground "${demo}"; fi ;;
  stop)    stop_all ;;
  restart)
    stop_all
    if (( daemon )); then start_daemon "${demo}"; else start_foreground "${demo}"; fi ;;
  status)  status ;;
  logs)
    f="${BACKEND_LOG}"; [[ "${target}" == "web" ]] && f="${WEB_LOG}"
    [[ -f "${f}" ]] || die "日志不存在：${f}"
    tail -n 50 -f "${f}" ;;
esac
