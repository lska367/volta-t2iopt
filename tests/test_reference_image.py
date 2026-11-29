"""参考图（图生图）请求解析、校验与引擎路由的 CPU 单测。"""

from __future__ import annotations

import base64
import io

import pytest
import torch
import torch.nn as nn
from PIL import Image

import volta_t2iopt as vt
from volta_t2iopt.engine.types import (
    RequestValidationError,
    decode_reference_image,
    effective_img2img_steps,
    fit_reference,
)


def _b64(img: Image.Image, fmt: str = "PNG", data_url: bool = False) -> str:
    buf = io.BytesIO()
    img.save(buf, format=fmt)
    raw = base64.b64encode(buf.getvalue()).decode()
    return f"data:image/{fmt.lower()};base64,{raw}" if data_url else raw


def test_effective_steps_matches_diffusers():
    # t_start = int(steps - steps*strength)，实际步数 = steps - t_start（strength>0 时至少 1 步）
    assert effective_img2img_steps(9, 0.6) == 6
    assert effective_img2img_steps(10, 0.5) == 5
    assert effective_img2img_steps(10, 1.0) == 10
    assert effective_img2img_steps(9, 0.05) == 1


def test_decode_and_fit_reference():
    src = Image.new("RGBA", (300, 100), (255, 0, 0, 128))
    img = decode_reference_image(_b64(src, data_url=True))
    assert img.mode == "RGB" and img.size == (300, 100)
    out = fit_reference(img, 64, 64)
    assert out.size == (64, 64)
    with pytest.raises(RequestValidationError):
        decode_reference_image(base64.b64encode(b"not an image").decode())


def test_request_validation():
    ref = _b64(Image.new("RGB", (32, 32)))
    req = vt.GenerationRequest.from_dict(dict(prompt="x", image=ref, strength=0.5, steps=4))
    assert req.has_reference and req.validate()[2] == 4
    with pytest.raises(RequestValidationError):
        vt.GenerationRequest(prompt="x", image=ref, strength=1.5).validate()
    with pytest.raises(RequestValidationError):
        vt.GenerationRequest(prompt="x", image=ref, strength=0.0).validate()
    with pytest.raises(RequestValidationError):
        vt.GenerationRequest(prompt="x", strength=0.5).validate()


class _I2IPipe:
    def __init__(self) -> None:
        self.device = torch.device("cpu")
        self.transformer = nn.Sequential(nn.Linear(16, 16)).to(torch.bfloat16)
        self.vae = nn.Sequential(nn.Conv2d(3, 3, 1)).to(torch.bfloat16)
        self.text_encoder = nn.Linear(8, 8)
        self.last: dict = {}

    def encode_prompt(self, prompt: str, device: str = "cpu", **_):
        return (torch.randn(1, 4, 16, dtype=torch.bfloat16),)

    def __call__(self, *, width=64, height=64, num_inference_steps=3, callback_on_step_end=None,
                 image=None, strength=None, **_):
        self.last = dict(image=image, strength=strength)
        n = num_inference_steps if image is None else effective_img2img_steps(num_inference_steps, strength)
        for i in range(n):
            if callback_on_step_end is not None:
                callback_on_step_end(self, i, 0, {})
        return ([image if image is not None else Image.new("RGB", (width, height))],)


def _engine(pipe):
    cap = vt.Capability(device_name="sim", sm=70, memory_gib=32.0,
                        torch_version=torch.__version__, arch_list=("sm_70",))
    return vt.VoltaT2IEngine.from_pipe(pipe, preset="auto", capability=cap, device="cpu")


def test_engine_routes_img2img_and_tracks_effective_steps():
    pipe = _I2IPipe()
    engine = _engine(pipe)
    try:
        ref = _b64(Image.new("RGB", (200, 100), (0, 255, 0)))
        resp = engine.generate(vt.GenerationRequest(prompt="x", width=64, height=64, steps=10, seed=1,
                                                    image=ref, strength=0.5, request_id="i2i-1"))
        assert pipe.last["strength"] == 0.5 and pipe.last["image"].size == (64, 64)
        assert resp.meta["mode"] == "img2img" and resp.meta["effective_steps"] == 5
        st = engine.get_progress("i2i-1")
        assert st["stage"] == "done" and st["total_steps"] == 5 and st["step"] == 5
        resp2 = engine.generate(vt.GenerationRequest(prompt="x", width=64, height=64, steps=3, seed=1))
        assert resp2.meta["mode"] == "txt2img" and pipe.last["image"] is None
    finally:
        engine.close()
