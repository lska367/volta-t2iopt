"""运行环境与 GPU 状态留痕：**没有时钟和降频记录的延迟数字不可复现**。

为什么单独一层：

- V100 空闲时 SM 时钟 135 MHz，满载 1380 MHz。同一份代码在"刚醒"和"已降频"两种状态下
  能差出 2 位数百分比 —— 不记录时钟，41.7 s 这个数字就只是"某一次"。
- 功耗墙 / 温度墙（`clocks_throttle_reasons`）是另一条隐蔽变量。被节流的一次测量
  会被误读成"这一档更慢"，方向和优化结论相反。
- 本库的结论都是 A/B 对比出来的，所以至少要能自证"A 和 B 是在同样的硬件状态下跑的"。

这一层只做观测：不设置任何时钟/功耗策略，也不改 torch 后端开关。
"""

from __future__ import annotations

import os
import shutil
import subprocess
from typing import Any

# `clocks_throttle_reasons.active` 的位定义（NVIDIA NVML）。
THROTTLE_BITS: dict[int, str] = {
    0: "gpu_idle",
    1: "app_clocks",
    2: "sw_power_cap",
    3: "hw_slowdown",
    4: "sync_boost",
    5: "sw_thermal",
    6: "hw_thermal",
    7: "hw_power_brake",
    8: "display_clock",
}
# 空闲不是"被降频"，判 throttle 时要排除。
_IDLE_BITS = {0}


def decode_throttle(mask: int) -> list[str]:
    """把 `clocks_throttle_reasons.active` 的位掩码解成原因名列表。"""
    if not mask:
        return []
    return [name for bit, name in THROTTLE_BITS.items() if mask & (1 << bit)]


def _num(text: str) -> float | None:
    """`"1380 MHz"` / `"82.5"` / `"[N/A]"` → float 或 None。"""
    tok = text.strip().split()[0] if text.strip() else ""
    try:
        return float(tok)
    except ValueError:
        return None


def _smi(args: list[str], timeout: float = 5.0) -> str | None:
    exe = shutil.which("nvidia-smi")
    if not exe:
        return None
    try:
        out = subprocess.run([exe, *args], capture_output=True, text=True,
                             timeout=timeout, check=False)
    except (OSError, subprocess.SubprocessError):
        return None
    return out.stdout.strip() if out.returncode == 0 else None


_QUERY = ("name,driver_version,clocks.current.sm,clocks.current.memory,clocks.max.sm,"
          "temperature.gpu,power.draw,power.limit,utilization.gpu,memory.used,"
          "clocks_throttle_reasons.active")


def _physical_gpu_id(device: int | str | None = None) -> str | None:
    """将逻辑设备号映射到 nvidia-smi 的 `--id`（尊重 CUDA_VISIBLE_DEVICES）。"""
    idx = 0
    if isinstance(device, int):
        idx = device
    elif isinstance(device, str) and ":" in device:
        try:
            idx = int(device.split(":", 1)[1])
        except ValueError:
            idx = 0
    vis = os.environ.get("CUDA_VISIBLE_DEVICES", "").strip()
    if vis:
        ids = [s.strip() for s in vis.split(",") if s.strip()]
        if 0 <= idx < len(ids):
            return ids[idx]
    return str(idx) if device is not None else None


def gpu_snapshot(device: int | str | None = None) -> dict:
    """当前 GPU 状态（时钟 / 温度 / 功耗 / 降频原因）。没有 nvidia-smi 时返回 `available=False`。

    产生一次子进程调用（约 50–100 ms），**不要放进计时循环**。
    """
    args = [f"--query-gpu={_QUERY}", "--format=csv,noheader,nounits"]
    phys = _physical_gpu_id(device)
    if phys is not None:
        args.insert(0, f"--id={phys}")
    line = _smi(args)
    if not line:
        return {"available": False}
    cols = [c.strip() for c in line.splitlines()[0].split(",")]
    if len(cols) < 11:
        return {"available": False}
    bits_raw = cols[10]
    try:
        bits = int(bits_raw, 0)
    except ValueError:
        bits = 0
    reasons = decode_throttle(bits)
    sm_clock, sm_max = _num(cols[2]), _num(cols[4])
    return {
        "available": True,
        "name": cols[0],
        "driver": cols[1],
        "sm_clock_mhz": sm_clock,
        "mem_clock_mhz": _num(cols[3]),
        "sm_clock_max_mhz": sm_max,
        "temp_c": _num(cols[5]),
        "power_w": _num(cols[6]),
        "power_limit_w": _num(cols[7]),
        "util_pct": _num(cols[8]),
        "mem_used_mib": _num(cols[9]),
        "clock_pct": (round(100.0 * sm_clock / sm_max, 1)
                      if sm_clock is not None and sm_max else None),
        "throttle_bits": bits,
        "throttle": reasons,
        # 空闲位不算节流（V100 空载本来就在 135 MHz）
        "throttled": [name for bit, name in THROTTLE_BITS.items()
                      if bits & (1 << bit) and bit not in _IDLE_BITS],
    }


def env_snapshot(device: int | str = 0) -> dict:
    """软件栈 + 会影响数值/性能的全局开关（有则记，没有则略）。"""
    out: dict[str, Any] = {
        "pid": os.getpid(),
        "cwd": os.getcwd(),
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES", ""),
        "alloc_conf": os.environ.get("PYTORCH_CUDA_ALLOC_CONF", ""),
        "omp_threads": os.environ.get("OMP_NUM_THREADS", ""),
        "git": _git_state(),
    }
    try:
        import torch
        out["torch"] = torch.__version__
        out["cuda"] = torch.version.cuda or ""
        try:
            out["cudnn"] = str(torch.backends.cudnn.version() or "")
        except Exception:  # pragma: no cover - 极端构建
            out["cudnn"] = ""
        out["cuda_available"] = bool(torch.cuda.is_available())
        flags = {
            "cudnn_benchmark": torch.backends.cudnn.benchmark,
            "cudnn_deterministic": torch.backends.cudnn.deterministic,
            "matmul_tf32": getattr(torch.backends.cuda.matmul, "allow_tf32", None),
            "cudnn_tf32": getattr(torch.backends.cudnn, "allow_tf32", None),
            "fp32_precision": getattr(torch.backends.cuda.matmul, "fp32_precision", None),
            "matmul_precision": torch.get_float32_matmul_precision(),
        }
        out["torch_flags"] = {k: str(v) for k, v in flags.items() if v is not None}
        if out["cuda_available"]:
            idx = device if isinstance(device, int) else (torch.device(device).index or 0)
            props = torch.cuda.get_device_properties(idx)
            out["device"] = props.name
            out["sm"] = props.major * 10 + props.minor
            out["memory_gib"] = round(props.total_memory / 2**30, 1)
            try:
                out["arch_list"] = list(torch.cuda.get_arch_list())
            except Exception:  # pragma: no cover
                out["arch_list"] = []
    except Exception as exc:  # pragma: no cover - torch 缺失/损坏
        out["torch_error"] = f"{type(exc).__name__}: {exc}"
    return out


def _git_state() -> str:
    """`<short sha>` 或 `<short sha>-dirty`；不是 git 仓库时返回 ""。"""
    exe = shutil.which("git")
    if not exe:
        return ""
    try:
        sha = subprocess.run([exe, "rev-parse", "--short", "HEAD"], capture_output=True,
                             text=True, timeout=5, check=False)
        if sha.returncode != 0:
            return ""
        status = subprocess.run([exe, "status", "--porcelain"], capture_output=True,
                                text=True, timeout=5, check=False)
        dirty = bool(status.stdout.strip()) if status.returncode == 0 else False
        return sha.stdout.strip() + ("-dirty" if dirty else "")
    except (OSError, subprocess.SubprocessError):
        return ""


def clock_line(snap: dict, label: str = "GPU 状态") -> str:
    """一行人类可读的 GPU 状态（事实陈述，不做判断）。"""
    snap = snap or {}
    if not snap.get("available"):
        return f"{label}：未采集（无 nvidia-smi 或非 NVIDIA 设备）"

    def _fmt(v, unit=""):
        return "?" if v is None else f"{v:g}{unit}"

    parts = [f"SM {_fmt(snap.get('sm_clock_mhz'))}/{_fmt(snap.get('sm_clock_max_mhz'))} MHz"
             f" ({_fmt(snap.get('clock_pct'), '%')})",
             f"mem {_fmt(snap.get('mem_clock_mhz'))} MHz",
             f"temp {_fmt(snap.get('temp_c'), '°C')}",
             f"power {_fmt(snap.get('power_w'))}/{_fmt(snap.get('power_limit_w'), ' W')}"]
    thr = snap.get("throttled") or []
    parts.append("降频位：" + (", ".join(thr) if thr else "无"))
    return f"{label}：" + " | ".join(parts)


def clock_warnings(samples: list[dict], rsd_pct: float | None = None) -> list[str]:
    """从采样里找“这个数字能不能当结论”的硬信号。

    只看降频位是不够的：V100 这部驱动/固件上 `hw_slowdown` + `hw_power_brake` 两位常亮
    （空闲 135 MHz 时也亮），单凭位会误报。所以判据改成“实际时钟 / 功耗 / 温度 / 稳定性”。

    时钟漂移只在**延迟也跟着乘散**（rsd > 1%）时才算真信号：轮间采样会让 GPU 短暂回落到
    低频，单凭几个采样点的高低差会把“两次采样落点不同”误报成“测量不稳定”。
    """
    snaps = [s for s in samples if isinstance(s, dict) and s.get("available")]
    if not snaps:
        return []
    out: list[str] = []
    pcts = [s["clock_pct"] for s in snaps if s.get("clock_pct") is not None]
    if pcts and max(pcts) - min(pcts) > 5.0 and (rsd_pct or 0.0) > 1.0:
        out.append(f"SM 时钟在测量期间漂移 {max(pcts) - min(pcts):.1f} 个百分点"
                   f"（{min(pcts):.0f}–{max(pcts):.0f}%），结论请重跑")
    last = snaps[-1]
    pct = last.get("clock_pct")
    if pct is not None and pct < 60:
        out.append(f"测量时 SM 时钟只有 {pct:.0f}% 满频，GPU 未进入稳态")
    power, limit = last.get("power_w"), last.get("power_limit_w")
    if power and limit and power >= 0.95 * limit and (pct or 100) < 95:
        out.append(f"已接近功耗墙（{power:.0f}/{limit:.0f} W），时钟被压低")
    temp = last.get("temp_c")
    if temp is not None and temp >= 85:
        out.append(f"GPU 温度 {temp:.0f}°C，接近温度墙")
    return out


__all__ = ["THROTTLE_BITS", "decode_throttle", "gpu_snapshot", "env_snapshot",
           "clock_line", "clock_warnings"]
