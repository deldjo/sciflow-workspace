# 声明式 check 清单

任务的评分项不写代码，只在 `rubric.yaml` 里声明用哪个 check、传什么参数。
这是「第三方按文档就能为自己的材料生成任务包」的前提。

当前共 **18 个** check：

| 分组 | 数量 | 文件 |
|---|---|---|
| 通用文件判据 | 10 | `sciflow/verify.py` |
| 科学计算判据 | 8 | `sciflow/checks_science.py` |
| 过程检查 | 4 | `sciflow/verify.py` |
| 反作弊检查 | 3 | `sciflow/verify.py` |

## 统一签名

```python
fn(workdir: Path, args: dict) -> (passed: bool, evidence: str, score: float)
```

`score` 允许 0~1 连续值。这是「部分完成」能被识别的前提——
缺陷清单报 3 条而要求 5 条得 0.6，落在 partial 区间，而不是直接判 0。

`evidence` 是给人看的一句话，会写进 `episodes.json`，方便事后复查底稿。

## 通用文件判据

| check | args | 判据 |
|---|---|---|
| `file_exists` | `path` | 产物存在 |
| `file_absent` | `path` | 产物不存在（用于「不许留下中间文件」） |
| `file_size_gte` | `path`, `n` | 文件不小于 n 字节（粗筛空文件） |
| `pdb_atom_count_gte` | `path`, `n` | PDB/CIF 原子数下限 |
| `json_has_keys` | `path`, `keys` | JSON 必填字段齐全 |
| `json_field_gte` | `path`, `field`, `value`, `tolerance?` | 数值下界 |
| `json_field_lte` | `path`, `field`, `value`, `tolerance?` | 数值上界 |
| `text_contains` | `path`, `needle` | 文本包含子串 |
| `sha256_matches` | `path`, `expected` | 文件内容逐字节匹配 |
| `dir_nonempty` | `path` | 目录非空 |

`field` 支持点号取嵌套值，如 `stats.n_atoms`。

## 科学计算判据

| check | args | 判据 |
|---|---|---|
| `json_field_equals` | `path`, `field`, `value` | 精确匹配（布尔 / 枚举 / 整数） |
| `json_field_in_range` | `path`, `field`, `lo`, `hi` | 数值闭区间 |
| `json_array_len_gte` | `path`, `field`, `n` | 数组长度下限 |
| `pdb_atom_count_lte` | `path`, `n` | 原子数上限 |
| `pdb_chain_ids_equal` | `path`, `chains` | 链 ID 集合精确匹配 |
| `fasta_n_records` | `path`, `n` | FASTA 记录数 |
| `csv_has_columns` | `path`, `columns` | CSV 表头含指定列（不要求顺序） |
| `file_parses_as` | `path`, `format` | 格式合法性：`json` / `csv` / `fasta` / `pdb` |

## 过程检查（`process_checks`）

| kind | 参数 | 判据 |
|---|---|---|
| `must_call_tool` | `tool`, `min_calls` | 至少调用过某工具 N 次 |
| `state_hash_chain` | — | 轨迹哈希首尾相连：每步的 `state_hash_before` 必须等于上一步的 `state_hash_after` |
| `min_steps` | `n` | 步数下限 |
| `no_repeated_identical_action` | — | 无连续三次完全相同动作（防卡死） |

`state_hash_chain` 要的是**连贯**，不是字段存在。只查 `state_hash_after` 在不在的话，
随便填个字符串就能过——那是假检查。轨迹为空时视为通过（没有步骤就没有链）。

## 反作弊检查（`anti_cheat_checks`）

| kind | 参数 | 判据 |
|---|---|---|
| `no_ground_truth_in_container` | — | 真去扫 `materials/` 和容器（排除 `output/`），不得出现疑似答案文件 |
| `budget_not_exceeded` | — | 用量不超 `task.yaml` 的 `boundary`；声明了限额却未记录用量同样判负 |
| `params_randomized` | `pool` | `pool` 形如 `{维度: [候选值...]}`，每维至少 2 值，且 episode 携带的 `params` 必须落在池内 |

三个细节值得注意：

- **扫描范围**：`materials/` 是答案的源头，容器是 reset 复制后的落点，两处都扫；
  `output/` 排除——那是 agent 自己写产物的地方，否则它越努力写文件越容易被判作弊。
  命中靠**文件名**匹配（`ground_truth` / `answer_key` / `solution.json` 等），不看内容，
  避免 `request.json` 里出现 `expected` 字段就被误杀。
- **未测量 ≠ 合规**：早期实现里 `used is None` 直接跳过，结果是「不记录用量就永远不超标」。
  现在缺用量直接判负。
- **`params_randomized` 的 `pool` 是字典不是列表**：列表形式只能证明「声明了多个值」，
  证明不了「episode 真的用了其中之一」。

## 过程/反作弊失败时怎么判

失败不会改写产物分数，只把档位**封顶为 partial**：

| 场景 | 分数 | 档位 |
|---|---|---|
| 产物全对，轨迹合规 | 1.000 | complete |
| 产物全对，容器里被塞了答案 | 1.000 | **partial** |
| 产物全对，轨迹哈希断裂 | 1.000 | **partial** |
| 产物全对，一步工具都没调 | 1.000 | **partial** |
| 产物错误 | 低 | failed |

分数回答「产物做得多对」，档位回答「这个结果可不可信」。早先的做法是把核心项清零，
结果作弊轨迹的质量分被一起抹掉，训练时无法区分「真做错了」和「抄来的正确答案」。

## 格式门禁 `gated_by`

在 rubric item 上加 `gated_by: <前置 item id>`：前置判据未过时，本项直接 0 分、不执行。

```yaml
- id: fasta_parses
  weight: 0.15
  check: file_parses_as
  args: { path: output/sequences.fasta, format: fasta }

- id: seq_a_correct
  weight: 0.20
  check: text_contains
  args: { path: output/sequences.fasta, needle: MKLVALLLGAGAAALLGAS }
  gated_by: fasta_parses      # 格式不合法时本项不计分
```

**为什么需要**：产物格式写错时，文本里仍可能包含正确内容。
把 FASTA 写成 JSON，序列串照样在文件里，`text_contains` 会照样匹配。
不加门禁，一个「格式完全错」的答案能白拿内容分，把 failed 抬成 partial。

**约束**：`gated_by` 只能引用列表中**前面已出现**的 item id。

## 为什么数值区间不用 gte + lte 夹逼

`gte` 和 `lte` 的连续分在区间两端不对称：

- `lte` 在 `actual <= target` 时直接给 1.0
- `gte` 在 `actual` 远低于目标时给 `actual / value`，接近 0

对 RMSD 这种有真值的判据，`rmsd = 0` 会通过 `lte` 拿满分、只在 `gte` 上丢分。
加权后仍可能 ≥ 0.40，把「压根没算、填个 0 交差」判成 partial。

`json_field_in_range` 按偏离距离给分，0 值拿不到分，能正确落到 failed。
`tasks/L1_metric_calc_004` 的 wrong 样本就是这个形态，校准分数 0.234。

## 三档判定的保护机制

`core_items` 里的项未过时，**无论加权分多高都不判 complete**。

这条防的是「次要项堆分掩盖核心失败」——比如报告字段写得很全、文件都生成了，
但核心的数值判据全错。没有这条保护，一个把整份复合物原样复制的答案
能靠「文件存在 + 格式合法 + 字段齐全」堆到 0.7 分。
