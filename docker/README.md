# 镜像分层

| 镜像 | 内容 | 大小目标 | 状态 |
|---|---|---|---|
| `sciflow/base` | Python 3.11 + numpy/scipy/pandas/pyyaml/biopython/gemmi | < 1.5 GB | 🚧 待构建 |
| `sciflow/struct` | + prody/MDAnalysis + US-align | < 3 GB | 🚧 待构建 |
| `sciflow/predict` | 只装客户端，预测走外部 HTTP 服务 | < 1 GB | 未开始 |
| `sciflow/chem` | + OpenBabel / AutoDock Vina（副场景） | < 2 GB | 未开始 |

结构预测模型（Protenix / Boltz-2）体积过大，不放进镜像，改为外部服务调用。
服务版本会进状态指纹的 `service_deps`，保证可复现。

构建：
```bash
docker build -t sciflow/base:0.1.0 docker/base
docker build -t sciflow/struct:0.1.0 docker/struct
```
