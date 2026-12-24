# SciFlow-Workspace

把真实科研工作空间转成**可重置、可验证、可训练**的 Agent 任务。

- **Workspace2Dataset** — 工作空间 → 可重置任务 → Agent 执行 → 验证 → 训练数据（SFT / RL）
- **Workspace2Bench** — 固定版本的任务 / 环境 / 评分规则 → 可复现的评测基准

参赛项目：魔搭 AI 公开赛 2027 · 课题 8.1 · 出题方 北京大学 DCAI 课题组

---

## 为什么做这个

现有 Agent 基准集中在软件工程（SWE-bench）、网页（WebArena）、操作系统（OSWorld）。
**科学计算是空白** —— 而它恰好是长程推理最好的训练场：

| 特征 | 科学计算工作流 |
|---|---|
| 流程长度 | 20–60 步（检索 → 下载 → 校验 → 提链 → 预测 → 评估 → 判定 → 重试） |
| 工具多样性 | bash + Python + 外部 API + 专用命令行工具 |
| 判据客观性 | TM-score > 0.5、RMSD < 3Å —— 数值判据，不需要人打分 |
| 失败模式 | 格式非法、缺原子、链 ID 冲突、预测不收敛、依赖缺失、内存溢出 |

## 核心设计

### 1. 可重置：状态指纹

同一个任务 reset 十次，初始状态指纹必须完全一致。这是 RL 训练的硬前提。

```python
env = LocalEnv("tasks/L1_pdb_download_001")
fps = [env.reset().fingerprint for _ in range(10)]
assert len(set(fps)) == 1
```

指纹 = `sha256(文件树 hash + 环境变量 hash + 包版本 hash)`

### 2. 验证：三层 × 三档

| 层 | 检查什么 |
|---|---|
| 终态 | 产物是否达标 |
| 过程 | 是否走必要步骤、有无幻觉（靠 `state_hash_after` 链式验证） |
| 反作弊 | 参数随机化、ground truth 不在容器内、输出异常检测 |

| 档位 | 判据 |
|---|---|
| 完成 | 核心项全过 + 加权分 ≥ 0.85 |
| **部分完成** | 核心项过、次要项不过，0.4 ≤ 分 < 0.85 |
| 失败 | 核心项不过，分 < 0.4 |

**三档判定是本项目的核心。** 科研任务的正确性不只有"对/错"两种状态——结构生成了但界面不对、尺寸改对了但装配失效，这类"做了一半"必须能被识别。

### 3. 多解支持

验证器只查**产物与数值**，不查工具链。下载用 `wget` 还是 `curl` 还是 `Biopython`，预测用 Protenix 还是 Boltz-2，只要产物达标就算通过。

## Quickstart

```bash
pip install -e .
make test
```

`make test` 会验证 reset 的确定性：同一任务 reset 十次，指纹完全一致。

## 目录结构

```
sciflow-workspace/
├── sciflow/
│   ├── env.py         # TaskEnv：reset + 状态指纹（LocalEnv / DockerEnv）
│   ├── verify.py      # 三层验证器 × 三档判定
│   ├── export.py      # 导出：SFT（ms-swift）/ RL（verl）/ Benchmark
│   └── calibrate.py   # rubric 质量门禁：用三档样本反向验证评分规则
├── tasks/
│   └── L1_pdb_download_001/
│       ├── task.yaml          # 五元组：材料 / 环境 / 交付物 / 评分 / 边界
│       ├── rubric.yaml        # 分项权重与容差
│       ├── materials/         # 起始材料
│       ├── samples/           # 校准样本：correct / partial / wrong
│       └── setup.sh           # 幂等初始化
├── docker/                    # 镜像分层
├── tests/
└── Makefile
```

## 任务定义（五元组）

每个任务用 `task.yaml` 显式定义边界，不依赖人的理解：

```yaml
materials:      # 起始材料，精确到 sha256
environment:    # 镜像 + setup + 外部服务版本
deliverables:   # 预期交付物
scoring:        # rubric + 容差 + 是否允许替代解法
boundary:       # in_scope / out_of_scope / 调用预算
```

## 当前进度

| 项 | 状态 |
|---|---|
| 环境重置 + 状态指纹 | ✅ 可运行（LocalEnv） |
| 三层验证器骨架 | ✅ |
| 三档判定 + 校准 | ✅ |
| 三种导出格式 | ✅ |
| 样例任务 | 1 个（目标 56 个） |
| Docker 后端 | 🚧 建设中 |

任务包建设路线见 [ROADMAP.md](ROADMAP.md)。

## 与 DataFlow 的关系

本项目不另起炉灶：按 DataFlow 的算子规范新增科学计算算子集（结构校验、指标计算、结果判定），每个任务是一条 DataFlow pipeline。目标是把成果作为 **DataFlow 的科学与工程工具算子**接入生态。

## 许可证

代码 Apache-2.0。任务数据按来源授权，每个任务在 `task.yaml` 中标注材料来源与授权范围。
