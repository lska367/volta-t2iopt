"""ProgressTracker 与引擎进度集成的 CPU 单测。"""

from __future__ import annotations

import torch
import torch.nn as nn
from PIL import Image

import volta_t2iopt as vt
from volta_t2iopt.engine.progress import ProgressTracker


def test_tracker_lifecycle_and_queue_position():
    tr = ProgressTracker()
    tr.register("a", 4)
    tr.register("b", 4)
    assert tr.get("b")["queue_position"] == 1
    tr.set_stage("a", "encoding")
    assert tr.get("b")["queue_position"] == 1
    tr.set_stage("a", "denoising")
    for i in range(4):
        tr.step("a", i)
    st = tr.get("a")
    assert st["step"] == 4 and st["total_steps"] == 4 and 0.9 < st["fraction"] < 1.0
    tr.set_stage("a", "done")
    assert tr.get("a")["fraction"] == 1.0
    tr.set_stage("a", "error")  # 终态不可被覆盖
    assert tr.get("a")["stage"] == "done"
    assert tr.get("missing") is None
    assert [s["request_id"] for s in tr.active()] == ["b"]


class _Pipe:
    def __init__(self) -> None:
        self.device = torch.device("cpu")
        self.transformer = nn.Sequential(nn.Linear(16, 16)).to(torch.bfloat16)
        self.vae = nn.Sequential(nn.Conv2d(3, 3, 1)).to(torch.bfloat16)
        self.text_encoder = nn.Linear(8, 8)

    def encode_prompt(self, prompt: str, device: str = "cpu", **_):
        return (torch.randn(1, 4, 16, dtype=torch.bfloat16),)

    def __call__(self, *, width=64, height=64, num_inference_steps=3, callback_on_step_end=None, **_):
        for i in range(num_inference_steps):
            if callback_on_step_end is not None:
                callback_on_step_end(self, i, 0, {})
        return ([Image.new("RGB", (width, height))],)


def test_engine_reports_real_steps():
    cap = vt.Capability(device_name="sim", sm=70, memory_gib=32.0,
                        torch_version=torch.__version__, arch_list=("sm_70",))
    engine = vt.VoltaT2IEngine.from_pipe(_Pipe(), preset="auto", capability=cap, device="cpu")
    try:
        resp = engine.generate(vt.GenerationRequest(prompt="x", width=64, height=64, steps=5,
                                                    seed=1, request_id="rid-1"))
        st = engine.get_progress("rid-1")
        assert resp.request_id == "rid-1"
        assert st["stage"] == "done" and st["step"] == 5 and st["total_steps"] == 5
    finally:
        engine.close()


def test_server_async_job_roundtrip():
    import json
    import time
    import urllib.error
    import urllib.request

    cap = vt.Capability(device_name="sim", sm=70, memory_gib=32.0,
                        torch_version=torch.__version__, arch_list=("sm_70",))
    engine = vt.VoltaT2IEngine.from_pipe(_Pipe(), preset="auto", capability=cap, device="cpu")
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))

    def call(method, url, payload=None):
        data = json.dumps(payload).encode() if payload is not None else None
        req = urllib.request.Request(url, data=data, method=method,
                                     headers={"Content-Type": "application/json"})
        try:
            with opener.open(req, timeout=10) as r:
                return r.status, json.loads(r.read())
        except urllib.error.HTTPError as e:
            return e.code, json.loads(e.read())

    try:
        with vt.T2IServer(engine, host="127.0.0.1", port=0, log_requests=False) as srv:
            body = dict(prompt="x", width=64, height=64, steps=3, seed=1, request_id="job-1", **{"async": True})
            code, resp = call("POST", f"{srv.url}/v1/generate", body)
            assert code == 202 and resp["request_id"] == "job-1"
            code, _ = call("POST", f"{srv.url}/v1/generate", body)
            assert code == 400  # 重复 request_id
            for _ in range(100):
                code, res = call("GET", f"{srv.url}/v1/result/job-1")
                if code != 202:
                    break
                time.sleep(0.05)
            assert code == 200 and res["request_id"] == "job-1" and len(res["images"]) == 1
            assert call("GET", f"{srv.url}/v1/result/nope")[0] == 404
    finally:
        engine.close()
