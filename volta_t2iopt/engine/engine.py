"""Volta T2I 推理引擎主类：统一编排硬件探测、精度优化、显存管理、条件缓存与推理调度。

典型用法：

    from volta_t2iopt import VoltaT2IEngine, EngineConfig, GenerationRequest

    with VoltaT2IEngine(EngineConfig(model="z-image-turbo", preset="auto")) as engine:
        resp = engine.generate("a cinematic portrait of a woman in golden hour",
                               width=1024, height=1024, steps=9, seed=42)
        resp.save("out.png")
        print(resp.timing.summary_line())
"""

from __future__ import annotations

import gc
import random
import threading
import time
from concurrent.futures import Future
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch

from ..capability import Capability, probe
from ..config import OptimizerConfig, PassConfig, dtype_name
from ..models import ModelAdapter, detect_adapter, get_adapter
from ..models.base import GenerationConditions
from ..prompts import resolve as resolve_prompt
from ..runtime.cache import load_conditions
from ..runtime.env import gpu_snapshot
from ..runtime.timing import StageTiming, StepRecorder, spans_ms, timed_decode
from ..session import OptimizationSession, optimize
from .cache import PromptEmbedCache
from .progress import ProgressTracker, progress_callback, track_decode
from .scheduler import InferenceScheduler
from .types import (
    EngineConfig,
    EngineNotLoadedError,
    GenerationRequest,
    GenerationResponse,
    RequestValidationError,
    effective_img2img_steps,
    encode_image_base64,
    fit_reference,
    image_to_png_bytes,
)


def _text_encoder_attrs(pipe: Any) -> list[str]:
    """发现 diffusers pipeline 中的文本编码器属性（支持单 TE 与多 TE 如 SDXL/FLUX/SD3）。"""
    return [attr for attr in ("text_encoder", "text_encoder_2", "text_encoder_3")
            if getattr(pipe, attr, None) is not None]


class VoltaT2IEngine:
    """面向 Volta / Turing 等 pre-Ampere GPU 优化的文生图推理引擎。"""

    def __init__(self, config: EngineConfig | None = None, **kwargs: Any) -> None:
        if config is not None and kwargs:
            raise ValueError("不能同时传 config 和关键字参数")
        self.config: EngineConfig = config if config is not None else EngineConfig(**kwargs)
        self.pipe: Any = None
        self.adapter: ModelAdapter | None = None
        self.session: OptimizationSession | None = None
        self.capability: Capability | None = None
        self._loaded: bool = False
        self._load_time_s: float = 0.0
        self._started_at: float = time.time()
        self._state_lock = threading.RLock()
        self._metrics_lock = threading.Lock()
        self._latencies_ms: list[float] = []
        self._images_generated: int = 0
        self._requests_total: int = 0
        self._requests_failed: int = 0
        self._prompt_cache = PromptEmbedCache(max_size=self.config.prompt_cache_size)
        self._scheduler = InferenceScheduler(max_queue_size=self.config.max_queue_size)
        self.progress = ProgressTracker()

    # --- 构造与生命周期 ---
    @classmethod
    def from_pipe(cls, pipe: Any, *, preset: str = "auto",
                  adapter: ModelAdapter | None = None,
                  capability: Capability | None = None,
                  model_dtype: torch.dtype | None = None,
                  device: str | None = None,
                  config: EngineConfig | None = None) -> "VoltaT2IEngine":
        """用已加载的 diffusers pipeline 直接构造引擎（适合集成现有项目或 CPU 单测）。"""
        adapter = adapter or detect_adapter(pipe)
        dev = device or str(adapter.pipe_device(pipe))
        cfg = config or EngineConfig(model=adapter.name, preset=preset, device=dev)
        engine = cls(cfg)
        cap = capability or probe(device=dev, measure=cfg.measure_capability)
        mdt = model_dtype or _infer_model_dtype(pipe, adapter)
        opt_cfg = _build_optimizer_config(cfg, capability=cap, model_dtype=mdt, device=dev)
        sess = optimize(pipe, config=opt_cfg, adapter=adapter, capability=cap,
                        model_dtype=mdt, device=dev)
        engine.pipe = pipe
        engine.adapter = adapter
        engine.capability = cap
        engine.session = sess
        engine._loaded = True
        if cfg.offload_text_encoder:
            engine._move_text_encoders("cpu")
        engine._scheduler.start()
        return engine

    @property
    def is_loaded(self) -> bool:
        return self._loaded and self.pipe is not None

    def load(self) -> "VoltaT2IEngine":
        """加载模型、探测硬件并应用 Volta 优化 Pass；幂等。"""
        with self._state_lock:
            if self._loaded:
                return self
            t0 = time.perf_counter()
            adapter = get_adapter(self.config.model)
            cap = probe(device=self.config.device, measure=self.config.measure_capability)
            mdt = self.config.model_dtype or getattr(adapter, "native_dtype", torch.bfloat16)
            opt_cfg = _build_optimizer_config(self.config, capability=cap, model_dtype=mdt,
                                              device=self.config.device)

            quant = self.config.text_encoder_quant
            need_te = bool(self.config.with_text_encoder or self.config.offload_text_encoder or quant)
            if quant and self.config.offload_text_encoder:
                # 量化 TE 的全部意义就是「常驻 GPU 才能和主干同驻」，卸载到 CPU 反而失去意义
                self.config.offload_text_encoder = False
                if self.config.verbose:
                    print(f"[engine] text_encoder_quant={quant} → 忽略 offload_text_encoder"
                          f"（TE 在 GPU 上按量化精度常驻）", flush=True)
            pipe = adapter.load(
                path=self.config.path,
                model_dtype=opt_cfg.model_dtype,
                decoder_dtype=opt_cfg.effective_decoder_dtype(),
                device=self.config.device,
                with_text_encoder=need_te and not quant,
                verbose=self.config.verbose,
            )
            sess = optimize(pipe, config=opt_cfg, adapter=adapter, capability=cap,
                            model_dtype=opt_cfg.model_dtype, device=self.config.device)
            if quant:
                # 优化打完补丁后再挂 TE（原因见 runtime/loader.py 的同名注释）
                adapter.attach_text_encoder(pipe, quant=quant, model_dtype=opt_cfg.model_dtype,
                                            device=self.config.device,
                                            verbose=self.config.verbose)
            self.pipe = pipe
            self.adapter = adapter
            self.capability = cap
            self.session = sess
            self._loaded = True
            self._load_time_s = time.perf_counter() - t0

            if self.config.offload_text_encoder:
                self._move_text_encoders("cpu")
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            elif self.config.with_text_encoder and not quant:
                self._move_text_encoders(self.config.device)

            self._scheduler.start()
            if self.config.verbose:
                print(sess.summary(), flush=True)

            if self.config.warmup_on_load:
                self.warmup(size=self.config.warmup_size, steps=self.config.warmup_steps)
            return self

    def warmup(self, *, size: int | None = None, steps: int | None = None,
               prompt: str = "portrait") -> float:
        """执行一次预热前向，把 GPU SM 时钟 / cuDNN / Allocator 推入稳态（不计入指标）。"""
        self._require_loaded()
        sz = int(size or self.config.warmup_size)
        st = int(steps or self.config.warmup_steps)
        t0 = time.perf_counter()
        req = GenerationRequest(prompt=prompt, width=sz, height=sz, steps=st, seed=0,
                                output_type="latent")
        fut = self._scheduler.submit(lambda wait_ms: self._execute(req, wait_ms, record_metrics=False))
        fut.result()
        return (time.perf_counter() - t0) * 1e3

    def switch_model(self, model: str, *, path: str | Path | None = None,
                     preset: str | None = None,
                     with_text_encoder: bool | None = None,
                     offload_text_encoder: bool | None = None) -> "VoltaT2IEngine":
        """热切换模型：先安全回滚并释放当前显存，再加载并优化新模型。"""
        with self._state_lock:
            self.unload()
            self.config.model = model
            self.config.path = path
            if preset is not None:
                self.config.preset = preset
            if with_text_encoder is not None:
                self.config.with_text_encoder = with_text_encoder
            if offload_text_encoder is not None:
                self.config.offload_text_encoder = offload_text_encoder
            self._prompt_cache.clear()
            return self.load()

    def unload(self) -> None:
        """卸载当前模型、回滚 Pass 并释放 GPU 显存。"""
        with self._state_lock:
            self._scheduler.shutdown(wait=True)
            if self.session is not None and self.session.applied:
                try:
                    self.session.revert()
                except Exception:
                    pass
            self.session = None
            self.pipe = None
            self.adapter = None
            self._loaded = False
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    def close(self) -> None:
        self.unload()

    def __enter__(self) -> "VoltaT2IEngine":
        return self.load()

    def __exit__(self, *exc: Any) -> None:
        self.close()

    # --- 推理接口 ---
    def submit(self, request: GenerationRequest | str, **kwargs: Any) -> Future[GenerationResponse]:
        """异步提交推理请求，返回 `Future[GenerationResponse]`。"""
        self._require_loaded()
        req = _normalize_request(request, kwargs)
        assert self.adapter is not None
        w, h, steps = req.validate(default_size=self.adapter.default_size,
                                   default_steps=self.adapter.default_steps)
        if req.has_reference:
            self._check_reference_request(w, h)
            steps = effective_img2img_steps(steps, req.effective_strength())
        self.progress.register(req.request_id, steps)
        try:
            return self._scheduler.submit(lambda wait_ms: self._execute(req, wait_ms, record_metrics=True))
        except Exception as exc:
            self.progress.set_stage(req.request_id, "error", f"{type(exc).__name__}: {exc}")
            raise

    def _check_reference_request(self, width: int, height: int) -> None:
        assert self.adapter is not None
        if not self.adapter.supports_reference_image:
            raise RequestValidationError(f"当前模型 {self.adapter.name} 不支持参考图（图生图）")
        m = self.adapter.size_multiple
        if width % m or height % m:
            raise RequestValidationError(f"参考图模式下 width/height 必须为 {m} 的倍数：{width}x{height}")

    def get_progress(self, request_id: str) -> dict[str, Any] | None:
        """查询请求的实时进度（排队/编码/去噪第 i 步/解码/完成），未知 ID 返回 None。"""
        return self.progress.get(request_id)

    def generate(self, request: GenerationRequest | str, *, timeout: float | None = None,
                 **kwargs: Any) -> GenerationResponse:
        """同步执行单次文生图推理。"""
        fut = self.submit(request, **kwargs)
        eff_timeout = timeout if timeout is not None else self.config.default_timeout_s
        return fut.result(timeout=eff_timeout)

    def generate_batch(self, requests: Sequence[GenerationRequest | str], *,
                       timeout: float | None = None) -> list[GenerationResponse]:
        """批量提交推理请求并按原顺序返回全部响应。"""
        self._require_loaded()
        futures = [self.submit(r) for r in requests]
        eff_timeout = timeout if timeout is not None else self.config.default_timeout_s
        return [f.result(timeout=eff_timeout) for f in futures]

    # --- 内部执行 ---
    def _require_loaded(self) -> None:
        if not self.is_loaded:
            raise EngineNotLoadedError("引擎尚未加载模型，请先调用 engine.load() 或使用 with 上下文")

    def _move_text_encoders(self, target: str | torch.device) -> None:
        if self.pipe is None:
            return
        for attr in _text_encoder_attrs(self.pipe):
            te = getattr(self.pipe, attr, None)
            if te is not None and hasattr(te, "to"):
                te.to(target)

    def _encode_conditions(self, prompt: str, negative_prompt: str | None = None
                           ) -> tuple[GenerationConditions, bool, float]:
        """三级条件解析：L1 内存 LRU → L2 离线磁盘缓存 → L3 实时 Text Encoder（支持 CPU 卸载）。"""
        assert self.adapter is not None and self.session is not None
        resolved = resolve_prompt(prompt)
        mdt = self.session.model_dtype
        dt_str = dtype_name(mdt)
        dev = str(self.adapter.pipe_device(self.pipe))

        t0 = time.perf_counter()
        cached = self._prompt_cache.get(self.adapter.name, dt_str, resolved, negative_prompt)
        if cached is not None:
            return cached.to(dev), True, (time.perf_counter() - t0) * 1e3

        # L2: 磁盘预计算条件（仅适用于无 negative_prompt 的标准正向提示词）
        if self.config.use_disk_embed_cache and not negative_prompt:
            for key in (prompt, resolved):
                try:
                    cond = load_conditions(self.adapter, key, dtype=mdt, device=dev)
                    self._prompt_cache.put(self.adapter.name, dt_str, resolved, cond, negative_prompt)
                    return cond, True, (time.perf_counter() - t0) * 1e3
                except (FileNotFoundError, KeyError):
                    continue

        # L3: 实时 Text Encoder
        te_attrs = _text_encoder_attrs(self.pipe)
        if not te_attrs:
            raise RuntimeError(
                f"Prompt {prompt!r} 未命中条件缓存，且当前未加载 Text Encoder。"
                f"请在 EngineConfig 中开启 with_text_encoder=True / offload_text_encoder=True，"
                f"或先执行 `volta-t2iopt cache embeds --model {self.adapter.name}`。"
            )
        if self.config.offload_text_encoder:
            self._move_text_encoders(dev)
        try:
            cond = self.adapter.encode(self.pipe, resolved, device=dev).to(dev)
        finally:
            if self.config.offload_text_encoder:
                self._move_text_encoders("cpu")
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

        self._prompt_cache.put(self.adapter.name, dt_str, resolved, cond, negative_prompt)
        return cond, False, (time.perf_counter() - t0) * 1e3

    def _execute(self, req: GenerationRequest, queue_wait_ms: float, *,
                 record_metrics: bool = True) -> GenerationResponse:
        assert self.adapter is not None and self.pipe is not None
        width, height, steps = req.validate(default_size=self.adapter.default_size,
                                            default_steps=self.adapter.default_steps)
        seed = req.seed if req.seed is not None else random.randint(0, 2**31 - 1)
        pipe_output_type = "latent" if req.output_type == "latent" else "pil"

        rid = req.request_id
        try:
            self.progress.set_stage(rid, "encoding")
            if req.conditions is not None:
                # 外部条件（离线 `cache cond`）：跳过编码，TE 不必加载
                conditions = req.conditions.to(str(self.adapter.pipe_device(self.pipe)))
                cache_hit, te_ms = True, 0.0
            else:
                conditions, cache_hit, te_ms = self._encode_conditions(req.prompt, req.negative_prompt)
            self.progress.set_stage(rid, "denoising")

            if torch.cuda.is_available():
                torch.cuda.reset_peak_memory_stats()
            recorder = StepRecorder()
            with torch.inference_mode(), timed_decode(self.pipe) as decode_spans, \
                    track_decode(self.pipe, self.progress, rid):
                recorder.start()
                t_start = time.perf_counter()
                step_cb = progress_callback(recorder, self.progress, rid)
                if req.has_reference:
                    self._check_reference_request(width, height)
                    try:
                        raw_images = self.adapter.run_img2img(
                            self.pipe,
                            conditions,
                            image=fit_reference(req.reference_pil(), width, height),
                            strength=req.effective_strength(),
                            steps=steps,
                            width=width,
                            height=height,
                            seed=seed,
                            guidance_scale=req.guidance_scale,
                            num_images=req.num_images,
                            output_type=pipe_output_type,
                            callback=step_cb,
                        )
                    except NotImplementedError as exc:
                        raise RequestValidationError(str(exc)) from exc
                else:
                    raw_images = self.adapter.run(
                        self.pipe,
                        conditions,
                        size=max(width, height),
                        width=width,
                        height=height,
                        steps=steps,
                        seed=seed,
                        guidance_scale=req.guidance_scale,
                        num_images=req.num_images,
                        output_type=pipe_output_type,
                        callback=step_cb,
                    )
                if torch.cuda.is_available():
                    torch.cuda.synchronize()
                wall_ms = (time.perf_counter() - t_start) * 1e3
            vae_ms = spans_ms(decode_spans)

            try:
                total_ms = recorder.marks[-1].since(recorder.marks[0]) + vae_ms
            except Exception:
                total_ms = wall_ms

            timing = StageTiming(
                total_ms=total_ms,
                denoise_ms=max(total_ms - vae_ms, 0.0),
                vae_ms=vae_ms,
                te_ms=te_ms,
                wall_ms=wall_ms,
                per_step_ms=recorder.intervals(),
                forwards=recorder.calls,
                peak_gib=(torch.cuda.max_memory_allocated() / 2**30
                          if torch.cuda.is_available() else 0.0),
                peak_reserved_gib=(torch.cuda.max_memory_reserved() / 2**30
                                   if torch.cuda.is_available() else 0.0),
            )

            outputs = _convert_outputs(raw_images, req.output_type)
            if self.config.auto_empty_cache and torch.cuda.is_available():
                torch.cuda.empty_cache()

            resp = GenerationResponse(
                request_id=req.request_id,
                model=self.adapter.name,
                prompt=conditions.prompt or req.prompt,
                seed=seed,
                width=width,
                height=height,
                steps=steps,
                output_type=req.output_type,
                images=outputs,
                timing=timing,
                queue_wait_ms=queue_wait_ms,
                cache_hit=cache_hit,
                meta=dict(
                    preset=self.session.config.preset if self.session else self.config.preset,
                    passes_applied=[r.pass_name for r in (self.session.reports if self.session else [])
                                    if r.applied],
                    mode="img2img" if req.has_reference else "txt2img",
                    **(dict(strength=req.effective_strength(),
                            effective_steps=effective_img2img_steps(steps, req.effective_strength()))
                       if req.has_reference else {}),
                ),
            )
            if record_metrics:
                with self._metrics_lock:
                    self._requests_total += 1
                    self._images_generated += len(outputs)
                    self._latencies_ms.append(timing.total_ms)
                    if len(self._latencies_ms) > 1000:
                        self._latencies_ms = self._latencies_ms[-1000:]
            self.progress.set_stage(rid, "done")
            return resp
        except Exception as exc:
            self.progress.set_stage(rid, "error", f"{type(exc).__name__}: {exc}")
            if record_metrics:
                with self._metrics_lock:
                    self._requests_total += 1
                    self._requests_failed += 1
            raise

    # --- 可观测性 ---
    def optimization_summary(self) -> str:
        if self.session is None:
            return "Engine not loaded."
        return self.session.summary()

    def health(self) -> dict[str, Any]:
        return dict(
            status="ready" if self.is_loaded else "unloaded",
            loaded=self.is_loaded,
            model=self.adapter.name if self.adapter else self.config.model,
            preset=self.session.config.preset if self.session else self.config.preset,
            device=self.config.device,
            sm=self.capability.sm if self.capability else None,
            uptime_s=round(time.time() - self._started_at, 1),
        )

    def metrics(self, *, include_gpu_telemetry: bool = False) -> dict[str, Any]:
        with self._metrics_lock:
            lats = list(self._latencies_ms)
            total = self._requests_total
            failed = self._requests_failed
            imgs = self._images_generated

        lat_stats: dict[str, Any] = {}
        if lats:
            arr = np.asarray(lats, dtype=np.float64)
            lat_stats = dict(
                last_ms=round(float(arr[-1]), 1),
                mean_ms=round(float(arr.mean()), 1),
                p50_ms=round(float(np.percentile(arr, 50)), 1),
                p95_ms=round(float(np.percentile(arr, 95)), 1),
                min_ms=round(float(arr.min()), 1),
                max_ms=round(float(arr.max()), 1),
                throughput_img_per_s=round(imgs / (arr.sum() / 1e3), 4) if arr.sum() > 0 else 0.0,
            )

        out: dict[str, Any] = dict(
            requests_total=total,
            requests_succeeded=total - failed,
            requests_failed=failed,
            images_generated=imgs,
            load_time_s=round(self._load_time_s, 2),
            latency=lat_stats,
            prompt_cache=self._prompt_cache.stats(),
            scheduler=self._scheduler.stats(),
        )
        if torch.cuda.is_available():
            out["cuda_memory_gib"] = dict(
                allocated=round(torch.cuda.memory_allocated() / 2**30, 2),
                reserved=round(torch.cuda.memory_reserved() / 2**30, 2),
            )
        if include_gpu_telemetry:
            out["gpu"] = gpu_snapshot(self.config.device)
        return out

    def status(self, *, include_gpu_telemetry: bool = False) -> dict[str, Any]:
        return dict(
            health=self.health(),
            config=self.config.to_dict(),
            session=self.session.to_dict() if self.session else None,
            metrics=self.metrics(include_gpu_telemetry=include_gpu_telemetry),
        )


def _normalize_request(request: GenerationRequest | str, kwargs: dict[str, Any]) -> GenerationRequest:
    if isinstance(request, GenerationRequest):
        if kwargs:
            raise ValueError("传入 GenerationRequest 时不要再传额外关键字参数")
        return request
    if isinstance(request, str):
        data = dict(kwargs)
        data["prompt"] = request
        return GenerationRequest.from_dict(data)
    raise TypeError(f"期望 GenerationRequest 或 str，收到 {type(request)}")


def _infer_model_dtype(pipe: Any, adapter: ModelAdapter) -> torch.dtype:
    try:
        return next(adapter.denoiser(pipe).parameters()).dtype
    except Exception:
        return getattr(adapter, "native_dtype", torch.bfloat16)


def _build_optimizer_config(cfg: EngineConfig, *, capability: Capability,
                            model_dtype: torch.dtype | str, device: str) -> OptimizerConfig:
    opt = OptimizerConfig.from_preset(cfg.preset, capability=capability,
                                      model_dtype=model_dtype, device=device)
    if cfg.enable_vae_slicing or cfg.enable_vae_tiling:
        opt.passes["vae_memory"] = PassConfig(
            enabled=True,
            params=dict(slicing=cfg.enable_vae_slicing, tiling=cfg.enable_vae_tiling),
        )
    return opt


def _convert_outputs(images: list[Any], output_type: str) -> list[Any]:
    if output_type in ("pil", "latent"):
        return images
    if output_type == "png_bytes":
        return [image_to_png_bytes(img, "pil") for img in images]
    if output_type == "base64":
        return [encode_image_base64(img, "pil") for img in images]
    return images


InferenceEngine = VoltaT2IEngine
