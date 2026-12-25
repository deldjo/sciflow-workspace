# 独立复现手册

这份文档的目标只有一个：**换一个人、换一台机器，只按本文操作，能得到完全相同的结论。**

框架冻结标准第 5 条就是「至少一个任务完成一次独立复现」。复现不是「能跑起来」，
而是「跑出来的数字和记录的一致」。所以每一步都给了预期输出，对不上就是有问题。

---

## 0. 环境要求

| 项 | 要求 | 说明 |
|---|---|---|
| Python | ≥ 3.10 | CI 覆盖 3.10 / 3.11 / 3.12 |
| git | 任意版本 | 只用于 clone |
| 网络 | 仅首次安装需要 | 材料全部由程序生成，运行时不联网 |
| 磁盘 | < 50 MB | 材料是合成结构，不含真实 PDB |

不需要 GPU，不需要 Docker，不需要 conda。第三方依赖只有 `pyyaml`。

**Windows 用户注意**：本文所有 `python` 命令都指真实解释器路径。若 `python` 不可用，
换成完整路径，例如：

```bat
"C:\Users\<用户名>\AppData\Local\Programs\Python\Python311\python.exe" -m pytest tests/ -v
```

`py`、`make` 在部分 Windows 环境不可用，本文不依赖它们。

所有任务都使用 `prepare.py` 而非 `setup.sh` 做初始化，因此 Windows 与 Linux 的 reset 行为完全一致，不应出现任何平台相关的告警。

---

## 1. 取代码

```bash
git clone https://github.com/deldjo/sciflow-workspace.git
cd sciflow-workspace
```

记录一下当前提交，填到第 6 节的记录表里：

```bash
git rev-parse --short HEAD
```

## 2. 安装

```bash
pip install -e ".[dev]"
```

预期：最后一行形如 `Successfully installed sciflow-workspace-0.1.0 pytest-...`

这一步只装两个东西：本项目（可编辑模式）+ pytest。

## 3. 全量测试

```bash
pytest tests/ -v
```

**预期：`215 passed`**，无 failed、无 error、无 skipped。

失败时的排查顺序见第 5 节。特别注意：`pytest` 若报 `ModuleNotFoundError: sciflow`，
说明第 2 步没生效，重跑 `pip install -e ".[dev]"`。

## 4. 三道验证

### 4.1 三档校准

```bash
python -m sciflow.calibrate --tasks tasks/ -v
```

**预期结尾：`15/15 任务校准通过`**

这一步是拿每个任务自带的 correct / partial / wrong 三档样本反向验证 rubric：
正确的必须判 complete，半对的必须判 partial，错的必须判 failed。
任何一个判错，说明评分规则有漏洞，不能往下走。

完整预期输出（顺序可能不同）：

```
ok  L1_chain_extract_003/correct  -> complete (1.000)
ok  L1_chain_extract_003/partial  -> partial  (0.750)
ok  L1_chain_extract_003/wrong    -> failed   (0.348)
PASS L1_chain_extract_003
ok  L1_format_validate_002/correct -> complete (1.000)
ok  L1_format_validate_002/partial -> partial  (0.860)
ok  L1_format_validate_002/wrong   -> failed   (0.250)
PASS L1_format_validate_002
ok  L1_metric_calc_004/correct     -> complete (1.000)
ok  L1_metric_calc_004/partial     -> partial  (0.700)
ok  L1_metric_calc_004/wrong       -> failed   (0.234)
PASS L1_metric_calc_004
ok  L1_pdb_download_001/correct    -> complete (1.000)
ok  L1_pdb_download_001/partial    -> partial  (0.684)
ok  L1_pdb_download_001/wrong      -> failed   (0.000)
PASS L1_pdb_download_001
ok  L1_sequence_extract_005/correct -> complete (1.000)
ok  L1_sequence_extract_005/partial -> partial  (0.600)
ok  L1_sequence_extract_005/wrong   -> failed   (0.150)
PASS L1_sequence_extract_005

15/15 任务校准通过
```

**分数必须逐位一致。** 这些数字由纯 Python 计算、材料由脚本生成，
不含浮点随机性。分数不同说明环境或代码版本不同，别继续往下走。

### 4.2 基线评测

```bash
python -m sciflow.eval --tasks tasks/ --model stub --out export/out
```

**预期：15 个任务全部 `failed score=0.000`**

stub 模型不产生任何产物，所以每个任务都该拿 0 分。这一节验证的是
「没有产物时判 failed」这条底线，不是模型能力。

```
L1_atom_count_006            failed   score=0.000
L1_bfactor_filter_012        failed   score=0.000
L1_chain_extract_003         failed   score=0.000
L1_contact_009               failed   score=0.000
L1_dna_translate_011         failed   score=0.000
L1_file_organize_015         failed   score=0.000
L1_format_convert_010        failed   score=0.000
L1_format_validate_002       failed   score=0.000
L1_metric_calc_004           failed   score=0.000
L1_mutation_check_014        failed   score=0.000
L1_pdb_download_001          failed   score=0.000
L1_seq_identity_007          failed   score=0.000
L1_sequence_extract_005      failed   score=0.000
L1_ss_stats_008              failed   score=0.000
L1_table_aggregate_013       failed   score=0.000

导出：export/out/benchmark.json, sft.jsonl, rl.jsonl, episodes.json
```

**全 failed 是对的，不是 bug。** stub 策略只 reset、不执行任何动作，
所以没有产物、也没调过工具，理应一分不得。这是通过率的下界。

如果这里出现 complete，说明验证器在放水——那是严重问题，请提 issue。

### 4.3 reset 确定性

```bash
pytest tests/ -v -k "reset or deterministic"
```

**预期：`24 passed`**

这是 RL 训练的硬前提：同一个任务 reset 十次，初始状态指纹必须完全一致。
指纹 = `sha256(文件树 + 环境变量白名单 + 包版本)`，不含 mtime / inode / 绝对路径，
所以换机器、换目录都不会漂移。

## 5. 常见失败与排查

| 现象 | 原因 | 处理 |
|---|---|---|
| `ModuleNotFoundError: sciflow` | 没装或装到了别的 Python | 用 `python -m pip install -e ".[dev]"`，并确认 `python -m pytest` 用的是同一个解释器 |
| `python: command not found` | Windows 未加 PATH | 用完整路径调用，见第 0 节 |
| 校准某个任务判错档 | 代码版本与样本不匹配 | `git status` 确认无本地改动，`git rev-parse HEAD` 对照记录表 |
| 分数差在小数点后 | 几乎不可能是浮点误差 | 本项目全程纯 Python 确定性计算；先怀疑依赖版本，看 `pip list \| grep -i pyyaml` |
| Windows 上 `test_committed_tasks_match_generator` 报哈希不一致 | 材料换行符不同（`\n` vs `\r\n`） | 生成器已改用 `write_bytes`；确认用的是最新代码，必要时 `python tools/bootstrap_l1_tasks.py --root .` 重新生成 |
| `pytest` 收集到 0 个测试 | 在错误目录执行 | 必须在仓库根目录（有 `pyproject.toml` 那层） |

## 6. 复现记录表

完成一次复现后请填写，作为框架冻结第 5 条的依据。

| 项 | 值 |
|---|---|
| 复现人 | |
| 日期 | |
| 操作系统 | |
| Python 版本 | `python -V` |
| 提交 | `git rev-parse --short HEAD` |
| 测试结果 | 例：75 passed |
| 校准结果 | 例：5/5 |
| eval 结果 | 例：5 failed / 0 complete |
| 是否逐位一致 | 是 / 否（否则附差异） |

---

## 7. 已完成的复现记录

### 2026-12-25 · Windows 本地

| 项 | 值 |
|---|---|
| 复现人 | yixi |
| 操作系统 | Windows |
| Python | 3.11 |
| 对照环境 | Linux 沙箱 / Python 3.13 |
| 校准结果 | 5/5，15 个档位判定与分数**逐位一致** |
| eval 结果 | 5 failed / 0 complete，与对照环境一致 |
| 测试结果 | 123 passed（修复换行问题后） |
| 结论 | 跨操作系统、跨 Python 小版本，判定结果无差异 |

这次复现同时暴露了一个真实缺陷：`L1_pdb_download_001` 原本带 `setup.sh`，
Windows 上 reset 会跳过准备步骤并刷 `RuntimeWarning`。它**不影响判定**
（stub 产物本来就是空的，校准照样全绿），属于典型的被掩盖问题——
等真实 agent 跑起来才发现材料缺件，排查成本高得多。
现已改为 `prepare.py`，并加 `tests/test_task_packages.py` 固化契约：
不允许「只有 setup.sh」的任务包，reset 也不允许产生平台告警。

同一轮还抓到第二个、更严重的问题：`pytest` 在 Windows 上 **115 passed / 1 failed**，
失败的是 `test_committed_tasks_match_generator`——同一份生成器在 Windows 上产出的
`complex.pdb` 与仓库里的 sha256 不同。根因是 `Path.write_text` 的 `newline` 默认 `None`，
Windows 会把 `\n` 转成 `\r\n`。这直接打穿了「跨机器逐字节可复现」这个核心承诺，
而且**只有换到 Windows 才会暴露**——在 Linux 上跑一万次都是绿的。
修复是改用 `write_bytes`，并加 `test_no_crlf_in_materials` 防止回退。

### 2026-12-25 · GitHub Actions 首次运行（CI #1）

| 项 | 值 |
|---|---|
| 触发 | push `0130b13` |
| 结果 | 3 个 Linux job ✅ / 仓库卫生 ✅ / **3 个 Windows job ❌** |
| 失败步骤 | 全量测试（三个 Windows job 都挂在同一步） |
| 根因 | `core.autocrlf` |
| 结论 | 本地复现不够，干净 clone 才暴露 |

这一轮抓到第三个、也是最隐蔽的问题：**干净 clone 到 Windows runner 时，
所有文本文件被 git 转成了 CRLF**。

windows-latest runner 上 Git for Windows 默认 `core.autocrlf=true`，checkout 会把
`\n` 转成 `\r\n`。于是 `materials/complex.pdb` 的 sha256 与生成器输出不一致，
`test_committed_tasks_match_generator` 和 5 个 `test_no_crlf_in_materials` 一起挂。

为什么前两次复现都没发现：

| 环境 | 文件来源 | 实际换行 |
|---|---|---|
| Linux 沙箱 | 直接写盘 | LF |
| Windows 本地 | zip 解压 | LF（zip 不做换行转换） |
| Windows runner | git clone | **CRLF**（autocrlf 生效） |

只有「干净 clone + Windows」这个组合才触发。修复是加 `.gitattributes` 声明
`* text=auto eol=lf`——`eol` 属性优先级高于 `core.autocrlf`，是唯一不依赖
runner 本地 git 配置的约束。

同一轮还顺手堵了另一条同类隐患：Windows runner 的系统 locale 是 cp1252，
Python 3.10–3.12 默认拿 locale 编码做 stdout/stderr，`print` 一句中文就
`UnicodeEncodeError`；而本地中文 Windows 是 cp936，永远看不到。CI 里加
`PYTHONUTF8=1` + `PYTHONIOENCODING=utf-8` 从根上消掉。

两条约束都固化成测试（`TestRepoHygiene`），防止有人删掉 `.gitattributes`
或 CI 里的 UTF-8 环境变量。

---

## 附：为什么这些数字是确定的

三件事保证了「换机器结果不变」：

1. **材料由程序生成**，不用 `random` 模块而用自写的线性同余伪随机数
   （`random.gauss` 在不同 Python 版本间不保证逐位一致）。
   同一份生成器跑两次，sha256 必须相同——这条有测试锁着。
2. **计算全用纯 Python**，RMSD 用 Horn 四元数法而非 numpy（项目依赖里没有 numpy），
   实现已与 numpy Kabsch 交叉验证，差 1.8e-14。
3. **指纹不取易变属性**，mtime 被统一归一到固定值，绝对路径不参与哈希。
4. **写文件不做换行转换**，材料一律用 `write_bytes` 落盘。`write_text` 的
   `newline` 默认是 `None`，Windows 上会把 `\n` 转成 `\r\n`——同一份生成器
   在两端的 sha256 就不同了。这个坑在 2026-12-25 的 Windows 复现中真实触发过。

所以校准分数不是「大致相同」，是「必须相同」。
