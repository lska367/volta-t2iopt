"""案例 06：扩展新模型 —— 编写自定义 `ModelAdapter` 接入 `volta-t2iopt`。

演示内容：
`volta-t2iopt` 的 Pass 层只依赖 `ModelAdapter` 协议，不耦合具体模型代码。
接入一个全新的文生图扩散模型只需实现 5 个方法：
    1. `load()`     : 加载 pipeline（可按 model_dtype / decoder_dtype 分别加载主干与 VAE）
    2. `denoiser()` : 返回主干网络（DiT transformer 或 UNet）
    3. `decoder()`  : 返回 VAE / decoder（如无则返回 None）
    4. `encode()`   : 将文本 prompt 编码为 `GenerationConditions`
    5. `run()`      : 执行采样与解码，返回 PIL Image 列表（支持 callback 记录步级耗时）

本文件构造了一个极简可运行的 `ToyDiTPipeline` 与 `ToyDiTAdapter`，
无需下载任何权重即可完整跑通 `load_optimized()` → `generate()` → `revert()`。

运行方式：
    python example/06_custom_model_adapter.py
"""

from __future__ import annotations

from typing import Any

import numpy as np
import torch
import torch.nn as nn
from PIL import Image

import volta_t2iopt as vt
from volta_t2iopt.models.base import GenerationConditions, ModelAdapter


class ToyDiTBlock(nn.Module):
    """极简 DiT Block：包含标准 nn.Linear（会被 hybrid_linear Pass 替换）。"""

    def __init__(self, dim: int) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.proj_in = nn.Linear(dim, dim * 2)
        self.act = nn.SiLU()
        self.proj_out = nn.Linear(dim * 2, dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.proj_out(self.act(self.proj_in(self.norm(x))))


class ToyVAE(nn.Module):
    """极简 VAE Decoder：把 latent 映射到 3 通道图像（会被 decoder_fp16 Pass 转为 fp16）。"""

    def __init__(self) -> None:
        super().__init__()
        self.decoder = nn.Sequential(
            nn.Conv2d(4, 3, kernel_size=3, padding=1),
            nn.Sigmoid(),
        )

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        return self.decoder(z)


class ToyDiTPipeline:
    """模拟一个自定义文生图 Pipeline。"""

    def __init__(self, device: str, model_dtype: torch.dtype, decoder_dtype: torch.dtype) -> None:
        self.device = torch.device(device)
        self.text_encoder = nn.Identity()  # 告知 runtime 本 pipeline 具备文本编码能力
        self.transformer = nn.Sequential(ToyDiTBlock(16), ToyDiTBlock(16)).to(device=self.device, dtype=model_dtype)
        self.vae = ToyVAE().to(device=self.device, dtype=decoder_dtype)


class ToyDiTAdapter(ModelAdapter):
    """自定义模型适配器示例（仅实现 5 个核心方法）。"""

    name = "toy-dit"
    native_dtype = torch.bfloat16
    default_size = 64
    default_steps = 4

    def load(
        self,
        *,
        path: Any = None,
        model_dtype: torch.dtype = torch.bfloat16,
        decoder_dtype: torch.dtype | None = None,
        device: str = "cuda",
        with_text_encoder: bool = False,
        verbose: bool = True,
    ) -> ToyDiTPipeline:
        ddt = decoder_dtype or model_dtype
        if verbose:
            print(f"[ToyDiTAdapter] load on {device} (denoiser={model_dtype}, decoder={ddt})")
        return ToyDiTPipeline(device=device, model_dtype=model_dtype, decoder_dtype=ddt)

    def denoiser(self, pipe: ToyDiTPipeline) -> nn.Module:
        return pipe.transformer

    def decoder(self, pipe: ToyDiTPipeline) -> nn.Module | None:
        return pipe.vae

    def encode(self, pipe: ToyDiTPipeline, prompt: str, device: str = "cuda") -> GenerationConditions:
        # 用确定性伪向量模拟文本条件编码
        seed = abs(hash(prompt)) % (2**31)
        gen = torch.Generator().manual_seed(seed)
        cond = torch.randn(1, 16, generator=gen, dtype=self.native_dtype).to(device)
        return GenerationConditions(prompt=prompt, tensors=[cond])

    def run(
        self,
        pipe: ToyDiTPipeline,
        conditions: GenerationConditions,
        *,
        size: int,
        steps: int,
        seed: int = 0,
        output_type: str = "pil",
        callback=None,
    ) -> list[Image.Image]:
        dev = self.pipe_device(pipe)
        # HybridLinear 以 buffer 存储 fp16 权重，残差流保持模型原生精度（bf16）
        denoiser_dtype = self.native_dtype
        vae_param = next(pipe.vae.parameters(), None)
        vae_dtype = vae_param.dtype if vae_param is not None else self.native_dtype

        gen = torch.Generator(device=dev).manual_seed(seed)
        latent = torch.randn(1, 4, size, size, generator=gen, device=dev, dtype=denoiser_dtype)
        cond = conditions.tensors[0].to(device=dev, dtype=denoiser_dtype)

        with torch.no_grad():
            for step in range(steps):
                # 模拟每步 denoiser forward
                flat = latent.mean(dim=(-1, -2))  # (1, 4) -> 仅演示计算流
                token = cond + flat.repeat(1, 4)
                delta = pipe.transformer(token)[:, :4].view(1, 4, 1, 1)
                latent = latent - 0.1 * delta
                if callback is not None:
                    callback(pipe, step, steps - step, {"latents": latent})

            # 模拟 VAE decode（会被 runtime.timing.timed_decode 自动拦截计时）
            img_t = pipe.vae.decode(latent.to(dtype=vae_dtype))

        arr = (img_t[0].float().clamp(0, 1).permute(1, 2, 0).cpu().numpy() * 255).astype(np.uint8)
        return [Image.fromarray(arr)]


def main() -> None:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    adapter = ToyDiTAdapter()

    # 模拟 Volta V100 能力对象，保证任何环境下都能演示完整优化流
    sim_v100 = vt.Capability(
        device_name="Tesla V100-PCIE-32GB (simulated)",
        sm=70,
        memory_gib=32.0,
        torch_version=torch.__version__,
        arch_list=("sm_70",),
    )

    pipe = adapter.load(device=device, model_dtype=torch.bfloat16)
    with vt.optimize(pipe, preset="auto", adapter=adapter, capability=sim_v100, device=device) as sess:
        print("\n=== 自定义模型优化会话摘要 ===")
        print(sess.summary())

        res = vt.generate(
            pipe,
            adapter,
            prompt="a watercolor painting of mountains at sunrise",
            size=64,
            steps=4,
            seed=7,
            use_cache=False,
            save=False,
        )
        print("\n=== 自定义模型生成结果 ===")
        print("耗时统计 :", res.timing.summary_line())
        print("图像尺寸 :", res.image.size if res.image is not None else None)

    print("\n退出上下文后，自定义模型已自动回滚至原始状态。")


if __name__ == "__main__":
    main()
