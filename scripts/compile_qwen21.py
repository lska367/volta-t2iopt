"""torch.compile 在 Qwen-Image-2.1-Turbo（sm_70）上到底有没有收益：`512²` / 2 步 A/B。

用法：`python scripts/compile_qwen21.py`（约 10 分钟，含 3 次编译尝试）。

实测结论（2026-12-05，V100-PCIE-32GB）：**1.00×，且 `reduce-overhead` 直接失败**。
原因不是"编译没生效"：inductor 明确警告 **不支持 complex 算子**（RoPE 用 `view_as_complex`），
图在 RoPE 处被切断，前后两端都退回 eager；`mode="reduce-overhead"`（CUDA graph）
在 capture 阶段就报 `operation failed due to a previous error during capture`。
与 Z-Image 上 `torch.compile` 包 block 的 1.00× 结论一致。
"""
import sys, time, torch

sys.path.insert(0, "/home/lskam/work/t2i_deploy_opt")
from volta_t2iopt.runtime.loader import load_optimized
from volta_t2iopt.runtime.cache import prepare_conditions

pipe, sess = load_optimized("qwen-image-2.1-turbo", preset="v100_sm70", verbose=False)
adapter = sess.adapter
cond = prepare_conditions(pipe, adapter, "portrait")


def bench(steps=2, size=512, reps=3):
    adapter.run(pipe, cond, size=size, steps=steps, seed=0, output_type="latent")  # warmup
    torch.cuda.synchronize()
    e0, e1 = torch.cuda.Event(True), torch.cuda.Event(True)
    e0.record()
    for _ in range(reps):
        adapter.run(pipe, cond, size=size, steps=steps, seed=0, output_type="latent")
    e1.record()
    torch.cuda.synchronize()
    return e0.elapsed_time(e1) / reps / steps


base = bench()
print(f"eager                 {base:8.1f} ms/fwd", flush=True)

for mode in ("default", "reduce-overhead", "max-autotune-no-cudagraphs"):
    t0 = time.time()
    try:
        compiled = torch.compile(pipe.transformer, mode=mode, dynamic=False)
        t_compile = time.time() - t0
        pipe.transformer = compiled
        ms = bench()
        print(f"{mode:22s} {ms:8.1f} ms/fwd  (×{base / ms:4.2f})  编译 {t_compile:.0f} s", flush=True)
    except Exception as exc:
        print(f"{mode:22s} 失败：{type(exc).__name__}: {str(exc)[:180]}", flush=True)
    finally:
        pipe.transformer = pipe.transformer._orig_mod if hasattr(pipe.transformer, "_orig_mod") else pipe.transformer
