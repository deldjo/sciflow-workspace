#!/usr/bin/env bash
# 幂等初始化：只创建输出目录，不产生任何带时间戳的内容。
set -euo pipefail
cd "${SCIFLOW_WORKDIR:-.}"
mkdir -p output
