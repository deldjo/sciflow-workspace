# sciflow/base —— 最小科学计算环境
# 目标 < 1.5 GB。结构预测模型不进镜像，走外部 HTTP 服务。
FROM python:3.11-slim

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    SCIFLOW_WORKDIR=/workspace

RUN apt-get update && apt-get install -y --no-install-recommends \
        ca-certificates curl wget git \
    && rm -rf /var/lib/apt/lists/*

RUN pip install --no-cache-dir \
        numpy==2.1.* scipy==1.14.* pandas==2.2.* \
        pyyaml==6.0.* biopython==1.84.* gemmi==0.6.*

WORKDIR /workspace
CMD ["bash"]
