# sciflow/struct —— 结构分析环境
# 在 base 之上加结构处理与比对工具。目标 < 3 GB。
FROM sciflow/base:0.1.0

RUN pip install --no-cache-dir \
        prody==2.4.* MDAnalysis==2.8.*

# US-align / TM-align 由 setup 阶段从源码编译（体积小，避免镜像膨胀）
RUN apt-get update && apt-get install -y --no-install-recommends \
        build-essential \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /workspace
CMD ["bash"]
