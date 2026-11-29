# Volta (sm_70) 专用文生图推理引擎镜像
# 关键约束：必须使用 PyTorch 2.8.0+cu128（或更早含 sm_70 cubin 的版本），CUDA 13 / PyTorch 2.9+ 已移除 Volta 支持。
FROM nvidia/cuda:12.8.0-runtime-ubuntu22.04

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    VOLTA_T2IOPT_CACHE=/models \
    VOLTA_T2IOPT_OUT=/results

RUN apt-get update && apt-get install -y --no-install-recommends \
    python3.11 python3.11-venv python3-pip git && \
    rm -rf /var/lib/apt/lists/*

RUN ln -sf /usr/bin/python3.11 /usr/bin/python3 && \
    ln -sf /usr/bin/python3.11 /usr/bin/python

WORKDIR /app
COPY pyproject.toml README.md ./
COPY volta_t2iopt ./volta_t2iopt
COPY configs ./configs

RUN pip install --upgrade pip && \
    pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cu128 && \
    pip install --no-build-isolation -e .

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=60s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/v1/health')" || exit 1

ENTRYPOINT ["volta-t2iopt"]
CMD ["serve", "--config", "configs/engine_v100.toml", "--host", "0.0.0.0", "--port", "8000"]
