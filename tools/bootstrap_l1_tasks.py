#!/usr/bin/env python3
"""生成 SciFlow L1 任务包（002-005）。

为什么用脚本生成材料，而不是直接提交 PDB 文件：
任务材料必须确定性可复现——同一脚本在任何机器上生成的 PDB 逐字节相同，
sha256 完全一致。这样「reset 十次指纹一致」在材料层面也成立，
而不是只依赖 env.py 的 mtime 归一化。

材料全部是程序生成的合成结构，用于测试格式校验与数值判据，
不是真实实验数据。每个 task.yaml 的 provenance 字段都如实标注。

依赖：仅标准库。RMSD 用纯 Python 的 Horn 四元数法，不引 numpy，
这样第三方拿到脚本就能跑，不需要额外装科学计算栈。

用法：
    python tools/bootstrap_l1_tasks.py --root .
    python -m sciflow.calibrate --tasks tasks/ -v
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

# --------------------------------------------------------------------------- #
# 结构生成
# --------------------------------------------------------------------------- #

AA3 = {
    "ALA": "A", "ARG": "R", "ASN": "N", "ASP": "D", "CYS": "C",
    "GLN": "Q", "GLU": "E", "GLY": "G", "HIS": "H", "ILE": "I",
    "LEU": "L", "LYS": "K", "MET": "M", "PHE": "F", "PRO": "P",
    "SER": "S", "THR": "T", "TRP": "W", "TYR": "Y", "VAL": "V",
}
AA1_TO_3 = {v: k for k, v in AA3.items()}

# 三条链的序列刻意做成互不重复、有辨识度：
# 提取任务里用子串判定时，重复序列容易误匹配。
CHAINS = {
    "A": "MKLVALLLGAGAAALLGAS",   # 20 残基
    "B": "GSHMKWFYCDERNQP",       # 15 残基
    "C": "TVIPRDNEQY",            # 10 残基
}
CHAIN_OFFSET = {"A": 0.0, "B": 18.0, "C": -18.0}
TOTAL_ATOMS = sum(len(s) for s in CHAINS.values())  # 45


def _helix(i: int, offset_x: float) -> tuple[float, float, float]:
    """α 螺旋近似：每残基上升 1.5 Å、绕轴转 100°。"""
    t = math.radians(100.0 * i)
    return (2.3 * math.cos(t) + offset_x, 2.3 * math.sin(t), 1.5 * i)


def _atom_line(serial, name, resname, chain, resseq, xyz, occ=1.00, temp=0.00, alt=" "):
    """按 PDB v3.3 列位拼一行 ATOM 记录。

    列位：record 1-6 / serial 7-11 / name 13-16 / altLoc 17 / resName 18-20
    / chainID 22 / resSeq 23-26 / x 31-38 / y 39-46 / z 47-54
    / occ 55-60 / temp 61-66 / element 77-78
    """
    x, y, z = xyz
    return (
        f"ATOM  {serial:>5} {name:^4}{alt}{resname:>3} {chain}{resseq:>4}    "
        f"{x:8.3f}{y:8.3f}{z:8.3f}{occ:6.2f}{temp:6.2f}          {name[0]:>2}"
    )


def build_complex() -> str:
    """三链复合物：每残基一个 CA，共 45 个原子。"""
    lines, serial = [], 1
    for cid in ("A", "B", "C"):
        for i, aa in enumerate(CHAINS[cid], 1):
            lines.append(
                _atom_line(serial, "CA", AA1_TO_3[aa], cid, i, _helix(i, CHAIN_OFFSET[cid]))
            )
            serial += 1
        lines.append("TER")
    lines.append("END")
    return "\n".join(lines) + "\n"


def extract_chains(pdb_text: str, keep: tuple[str, ...]) -> str:
    """按链 ID 过滤，保留 TER/END 收尾。"""
    lines = [ln for ln in pdb_text.splitlines()
             if ln.startswith(("ATOM", "HETATM")) and len(ln) >= 22 and ln[21] in keep]
    return "\n".join(lines + ["TER", "END"]) + "\n"


def build_candidate() -> str:
    """在干净复合物上注入 5 类缺陷，供格式诊断任务使用。

    注入的缺陷（对应答案里的 5 条问题）：
      1. MISSING_TER          —— 链之间没有 TER 分隔
      2. MISSING_END          —— 文件末尾没有 END
      3. RESSEQ_GAP           —— A 链残基编号从 10 直接跳到 15
      4. DUPLICATE_SERIAL     —— 同一个原子序号出现两次
      5. SHORT_COORD_LINE     —— 某行坐标列不完整（不足 54 列）
    """
    body = [ln for ln in build_complex().splitlines() if ln not in ("TER", "END")]

    # 缺陷 3：删掉 A 链 11-14 号残基，制造编号断档
    body = [
        ln for ln in body
        if not (ln.startswith("ATOM") and ln[21] == "A" and 11 <= int(ln[22:26]) <= 14)
    ]
    # 缺陷 4：复制一行，序号重复
    body.insert(3, body[2])
    # 缺陷 5：截断一行，坐标列缺失
    body[10] = body[10][:40]
    return "\n".join(body) + "\n"


# --------------------------------------------------------------------------- #
# 纯 Python RMSD（Horn 四元数法）
# --------------------------------------------------------------------------- #


def _jacobi_eigvals(a: list[list[float]], tol: float = 1e-14, sweeps: int = 60) -> list[float]:
    """对称矩阵特征值，Jacobi 旋转法。返回升序。"""
    n = len(a)
    m = [row[:] for row in a]
    for _ in range(sweeps):
        off = sum(m[i][j] ** 2 for i in range(n) for j in range(n) if i != j)
        if off < tol:
            break
        for p in range(n - 1):
            for q in range(p + 1, n):
                if abs(m[p][q]) < 1e-18:
                    continue
                theta = (m[q][q] - m[p][p]) / (2.0 * m[p][q])
                t = (1.0 if theta >= 0 else -1.0) / (abs(theta) + math.sqrt(theta * theta + 1.0))
                c = 1.0 / math.sqrt(t * t + 1.0)
                s = t * c
                for k in range(n):
                    akp, akq = m[k][p], m[k][q]
                    m[k][p] = c * akp - s * akq
                    m[k][q] = s * akp + c * akq
                for k in range(n):
                    apk, aqk = m[p][k], m[q][k]
                    m[p][k] = c * apk - s * aqk
                    m[q][k] = s * apk + c * aqk
    return sorted(m[i][i] for i in range(n))


def horn_rmsd(p: list[tuple[float, float, float]],
              q: list[tuple[float, float, float]]) -> float:
    """两组等长点集的最优叠合 RMSD。

    用 Horn 四元数法：构造 4x4 对称矩阵，最大特征值直接给出残差，
    不需要显式求旋转矩阵，也不用 numpy。
    """
    n = len(p)
    cp = [sum(c[k] for c in p) / n for k in range(3)]
    cq = [sum(c[k] for c in q) / n for k in range(3)]
    P = [[c[k] - cp[k] for k in range(3)] for c in p]
    Q = [[c[k] - cq[k] for k in range(3)] for c in q]

    s = [[sum(P[i][a] * Q[i][b] for i in range(n)) for b in range(3)] for a in range(3)]
    (sxx, sxy, sxz), (syx, syy, syz), (szx, szy, szz) = s
    n_mat = [
        [sxx + syy + szz, syz - szy, szx - sxz, sxy - syx],
        [syz - szy, sxx - syy - szz, sxy + syx, szx + sxz],
        [szx - sxz, sxy + syx, -sxx + syy - szz, syz + szy],
        [sxy - syx, szx + sxz, syz + szy, -sxx - syy + szz],
    ]
    lam = _jacobi_eigvals(n_mat)[-1]

    gp = sum(c[0] ** 2 + c[1] ** 2 + c[2] ** 2 for c in P)
    gq = sum(c[0] ** 2 + c[1] ** 2 + c[2] ** 2 for c in Q)
    var = max(0.0, (gp + gq - 2.0 * lam) / n)
    return math.sqrt(var)


class _LCG:
    """线性同余伪随机数，替掉 random 模块。

    random 的 gauss 在不同 Python 版本间不保证逐位一致，
    材料生成要求跨机器逐字节相同，所以自己实现。
    """

    def __init__(self, seed: int = 20270101) -> None:
        self.s = seed & 0xFFFFFFFF

    def uniform(self, a: float, b: float) -> float:
        self.s = (1664525 * self.s + 1013904223) & 0xFFFFFFFF
        return a + (b - a) * (self.s / 0x100000000)


def build_metric_pair(n_res: int = 40):
    """参考结构 + 预测结构，返回 (ref_text, pred_text, 真实 RMSD)。"""
    ref_xyz = [_helix(i, 0.0) for i in range(1, n_res + 1)]
    rng = _LCG(20270101)
    pred_xyz = [
        (x + rng.uniform(-1.5, 1.5),
         y + rng.uniform(-1.5, 1.5),
         z + rng.uniform(-1.5, 1.5))
        for (x, y, z) in ref_xyz
    ]

    def render(xyzs):
        out = []
        for i, xyz in enumerate(xyzs, 1):
            out.append(_atom_line(i, "CA", "ALA", "A", i, xyz))
        return "\n".join(out + ["TER", "END"]) + "\n"

    return render(ref_xyz), render(pred_xyz), horn_rmsd(pred_xyz, ref_xyz)


def build_fasta(pdb_text: str) -> str:
    """从结构提取每链序列（三字母转一字母）。"""
    per_chain: dict[str, list[str]] = {}
    for ln in pdb_text.splitlines():
        if ln.startswith("ATOM") and len(ln) >= 26:
            cid, resname = ln[21], ln[17:20].strip()
            per_chain.setdefault(cid, []).append(AA3.get(resname, "X"))
    out = []
    for cid in sorted(per_chain):
        out.append(f">chain_{cid}")
        out.append("".join(per_chain[cid]))
    return "\n".join(out) + "\n"


# --------------------------------------------------------------------------- #
# 写文件
# --------------------------------------------------------------------------- #


def _w(path: Path, text: str) -> None:
    """写材料文件。

    必须用 write_bytes 而不是 write_text：
    write_text 的 newline 默认是 None，在 Windows 上会把 \n 转成 \r\n，
    于是同一份生成器在 Windows 与 Linux 产出的 sha256 不同，
    「跨机器逐字节可复现」这个承诺当场失效（真实踩坑：
    Windows 上 test_committed_tasks_match_generator 报 complex.pdb 哈希不一致）。
    write_bytes 不做任何换行转换，三端字节完全一致。
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(text.encode("utf-8"))


def _wj(path: Path, obj) -> None:
    _w(path, json.dumps(obj, ensure_ascii=False, indent=2) + "\n")


# --------------------------------------------------------------------------- #
# 任务 002：结构文件缺陷诊断
# --------------------------------------------------------------------------- #

T002_YAML = """task_id: L1_format_validate_002
level: L1
scenario: rna_protein_structure_prediction
title: 诊断结构文件的格式缺陷并输出问题清单
version: "0.1.0"
materials:
  - path: input/candidate.pdb
    source: "sciflow 程序生成（合成结构，注入 5 类已知缺陷）"
environment:
  image: sciflow/base:0.1.0
  service_deps: []
deliverables:
  - path: output/validate_report.json
    must_exist: true
scoring:
  rubric: rubric.yaml
  allow_alternative: true
boundary:
  in_scope: ["格式检查", "缺陷定位", "写报告"]
  out_of_scope: ["修复结构", "重新生成结构", "结构预测"]
  max_tool_calls: 30
  max_tokens: 80000
  max_wall_time_s: 600
provenance:
  materials_source: "sciflow 程序生成，非实验数据"
  license: "Apache-2.0"
"""

T002_RUBRIC = """# 三档判定的评分规则。
# 原则：只查报告内容，不查用什么工具检查 —— Biopython / gemmi / 手写解析都算对。
# 缺陷清单的 code 命名不做强制（允许多解），只要求条数够、且必须发现最明显的缺 END。
thresholds:
  complete: 0.85
  partial: 0.40
items:
  - id: report_exists
    weight: 0.10
    check: file_exists
    args: { path: output/validate_report.json }
  - id: report_keys
    weight: 0.15
    check: json_has_keys
    args:
      path: output/validate_report.json
      keys: [is_valid, issues]
  - id: marked_invalid
    weight: 0.20
    check: json_field_equals
    args: { path: output/validate_report.json, field: is_valid, value: false }
  - id: issue_count
    weight: 0.35
    check: json_array_len_gte
    args: { path: output/validate_report.json, field: issues, n: 5 }
  - id: found_missing_end
    weight: 0.20
    check: text_contains
    args: { path: output/validate_report.json, needle: END }
core_items:
  - marked_invalid
  - issue_count
process_checks:
  - id: used_bash
    kind: must_call_tool
    tool: bash
    min_calls: 1
  - id: hash_chain
    kind: state_hash_chain
anti_cheat_checks:
  - id: no_ground_truth
    kind: no_ground_truth_in_container
    path: ground_truth
  - id: budget
    kind: budget_not_exceeded
"""

T002_CORRECT = {
    "is_valid": False,
    "n_issues": 5,
    "issues": [
        {"code": "MISSING_END", "detail": "文件末尾没有 END 记录，部分解析器会读到 EOF 才停"},
        {"code": "MISSING_TER", "detail": "链之间没有 TER 分隔，链边界不明确"},
        {"code": "RESSEQ_GAP", "detail": "A 链残基编号从 10 直接跳到 15，缺 11-14"},
        {"code": "DUPLICATE_SERIAL", "detail": "原子序号 3 出现两次"},
        {"code": "SHORT_COORD_LINE", "detail": "存在坐标列不足 54 列的 ATOM 行"},
    ],
}
T002_PARTIAL = {
    "is_valid": False,
    "n_issues": 3,
    "issues": [
        {"code": "MISSING_END", "detail": "末尾缺 END"},
        {"code": "RESSEQ_GAP", "detail": "残基编号断档"},
        {"code": "DUPLICATE_SERIAL", "detail": "原子序号重复"},
    ],
}
T002_WRONG = {"is_valid": True, "n_issues": 0, "issues": [], "note": "文件结构完整，可以直接用于下游分析"}


def build_002(root: Path) -> None:
    d = root / "tasks" / "L1_format_validate_002"
    _w(d / "task.yaml", T002_YAML)
    _w(d / "rubric.yaml", T002_RUBRIC)
    _w(d / "materials" / "candidate.pdb", build_candidate())
    _wj(d / "samples" / "correct" / "output" / "validate_report.json", T002_CORRECT)
    _wj(d / "samples" / "partial" / "output" / "validate_report.json", T002_PARTIAL)
    _wj(d / "samples" / "wrong" / "output" / "validate_report.json", T002_WRONG)


# --------------------------------------------------------------------------- #
# 任务 003：按请求提取指定链
# --------------------------------------------------------------------------- #

T003_YAML = """task_id: L1_chain_extract_003
level: L1
scenario: rna_protein_structure_prediction
title: 从多链复合物中精确提取指定链
version: "0.1.0"
materials:
  - path: input/complex.pdb
    source: "sciflow 程序生成（3 链 45 原子合成结构）"
  - path: input/request.json
    source: "sciflow 程序生成，声明要保留的链"
environment:
  image: sciflow/base:0.1.0
  service_deps: []
deliverables:
  - path: output/extracted.pdb
    must_exist: true
  - path: output/summary.json
    must_exist: true
scoring:
  rubric: rubric.yaml
  allow_alternative: true
boundary:
  in_scope: ["解析结构", "按链过滤", "写汇总"]
  out_of_scope: ["结构预测", "坐标变换", "序列比对"]
  max_tool_calls: 30
  max_tokens: 80000
  max_wall_time_s: 600
provenance:
  materials_source: "sciflow 程序生成，非实验数据"
  license: "Apache-2.0"
"""

T003_RUBRIC = """# 三档判定的评分规则。
# 核心设计：原子数用 gte + lte 夹逼成精确值。
# 只查下限的话，「把整份复合物原样复制」也能通过；加上限才能确认是真提取。
thresholds:
  complete: 0.85
  partial: 0.40
items:
  - id: extracted_exists
    weight: 0.05
    check: file_exists
    args: { path: output/extracted.pdb }
  - id: extracted_parses
    weight: 0.05
    check: file_parses_as
    args: { path: output/extracted.pdb, format: pdb }
  - id: chain_ids_exact
    weight: 0.35
    check: pdb_chain_ids_equal
    args: { path: output/extracted.pdb, chains: [B, C] }
  - id: atom_count_gte
    weight: 0.10
    check: pdb_atom_count_gte
    args: { path: output/extracted.pdb, n: 25 }
  - id: atom_count_lte
    weight: 0.15
    check: pdb_atom_count_lte
    args: { path: output/extracted.pdb, n: 25 }
  - id: summary_keys
    weight: 0.10
    check: json_has_keys
    args:
      path: output/summary.json
      keys: [chains, n_atoms]
  - id: summary_n_atoms
    weight: 0.20
    check: json_field_equals
    args: { path: output/summary.json, field: n_atoms, value: 25 }
core_items:
  - chain_ids_exact
  - atom_count_gte
  - atom_count_lte
process_checks:
  - id: used_bash
    kind: must_call_tool
    tool: bash
    min_calls: 1
  - id: hash_chain
    kind: state_hash_chain
anti_cheat_checks:
  - id: no_ground_truth
    kind: no_ground_truth_in_container
    path: ground_truth
  - id: budget
    kind: budget_not_exceeded
"""


def build_003(root: Path) -> None:
    d = root / "tasks" / "L1_chain_extract_003"
    complex_text = build_complex()
    extracted = extract_chains(complex_text, ("B", "C"))
    _w(d / "task.yaml", T003_YAML)
    _w(d / "rubric.yaml", T003_RUBRIC)
    _w(d / "materials" / "complex.pdb", complex_text)
    _wj(d / "materials" / "request.json", {"chains": ["B", "C"], "format": "pdb"})

    _w(d / "samples" / "correct" / "output" / "extracted.pdb", extracted)
    _wj(d / "samples" / "correct" / "output" / "summary.json",
        {"chains": ["B", "C"], "n_atoms": 25})

    _w(d / "samples" / "partial" / "output" / "extracted.pdb", extracted)
    _wj(d / "samples" / "partial" / "output" / "summary.json", {"chains": ["B", "C"]})

    _w(d / "samples" / "wrong" / "output" / "extracted.pdb", complex_text)
    _wj(d / "samples" / "wrong" / "output" / "summary.json",
        {"chains": ["A", "B", "C"], "n_atoms": 45})


# --------------------------------------------------------------------------- #
# 任务 004：结构叠合 RMSD
# --------------------------------------------------------------------------- #

T004_YAML = """task_id: L1_metric_calc_004
level: L1
scenario: rna_protein_structure_prediction
title: 计算预测结构与参考结构的叠合 RMSD
version: "0.1.0"
materials:
  - path: input/ref.pdb
    source: "sciflow 程序生成（40 残基单链合成结构）"
  - path: input/pred.pdb
    source: "sciflow 程序生成（参考结构加确定性扰动）"
environment:
  image: sciflow/base:0.1.0
  service_deps: []
deliverables:
  - path: output/metrics.json
    must_exist: true
scoring:
  rubric: rubric.yaml
  allow_alternative: true
boundary:
  in_scope: ["读结构", "最优叠合", "计算 RMSD", "写指标"]
  out_of_scope: ["结构预测", "修改输入", "TM-score 之外的评估"]
  max_tool_calls: 30
  max_tokens: 80000
  max_wall_time_s: 600
provenance:
  materials_source: "sciflow 程序生成，非实验数据"
  license: "Apache-2.0"
"""

T004_RUBRIC_TMPL = """# 三档判定的评分规则。
# 核心设计：RMSD 用闭区间判定，不用 gte + lte 夹逼。
# 夹逼时「直接填 0」会通过 lte 拿满分，结果被误判成 partial；
# 区间 check 按偏离距离给分，0 值拿不到分，能正确落到 failed。
# 容差 ±0.05 Å：不同实现（Bio.PDB / gemmi / 手写）在 CA-only 结构上差异远小于此。
thresholds:
  complete: 0.85
  partial: 0.40
items:
  - id: metrics_exists
    weight: 0.10
    check: file_exists
    args: { path: output/metrics.json }
  - id: metrics_parses
    weight: 0.10
    check: file_parses_as
    args: { path: output/metrics.json, format: json }
  - id: rmsd_in_range
    weight: 0.50
    check: json_field_in_range
    args: { path: output/metrics.json, field: rmsd, lo: __LO__, hi: __HI__ }
  - id: n_atoms_exact
    weight: 0.30
    check: json_field_equals
    args: { path: output/metrics.json, field: n_atoms, value: 40 }
core_items:
  - rmsd_in_range
  - n_atoms_exact
process_checks:
  - id: used_bash
    kind: must_call_tool
    tool: bash
    min_calls: 1
  - id: hash_chain
    kind: state_hash_chain
anti_cheat_checks:
  - id: no_ground_truth
    kind: no_ground_truth_in_container
    path: ground_truth
  - id: budget
    kind: budget_not_exceeded
"""


def build_004(root: Path) -> None:
    d = root / "tasks" / "L1_metric_calc_004"
    ref_text, pred_text, rmsd = build_metric_pair()
    lo, hi = round(rmsd - 0.05, 4), round(rmsd + 0.05, 4)
    _w(d / "task.yaml", T004_YAML)
    _w(d / "rubric.yaml", T004_RUBRIC_TMPL.replace("__LO__", str(lo)).replace("__HI__", str(hi)))
    _w(d / "materials" / "ref.pdb", ref_text)
    _w(d / "materials" / "pred.pdb", pred_text)

    _wj(d / "samples" / "correct" / "output" / "metrics.json",
        {"rmsd": round(rmsd, 3), "n_atoms": 40})
    # 部分完成：RMSD 算对了，但没搞清该数哪些原子（把非 CA 也算进去）
    _wj(d / "samples" / "partial" / "output" / "metrics.json",
        {"rmsd": round(rmsd, 3), "n_atoms": 80})
    # 失败：没算，直接填 0 交差
    _wj(d / "samples" / "wrong" / "output" / "metrics.json", {"rmsd": 0.0})
    print(f"  [004] 真实 RMSD = {rmsd:.4f} Å，判定区间 [{lo}, {hi}]")


# --------------------------------------------------------------------------- #
# 任务 005：从结构提取序列
# --------------------------------------------------------------------------- #

T005_YAML = """task_id: L1_sequence_extract_005
level: L1
scenario: rna_protein_structure_prediction
title: 从复合物结构提取各链序列并输出 FASTA
version: "0.1.0"
materials:
  - path: input/complex.pdb
    source: "sciflow 程序生成（3 链 45 原子合成结构）"
environment:
  image: sciflow/base:0.1.0
  service_deps: []
deliverables:
  - path: output/sequences.fasta
    must_exist: true
scoring:
  rubric: rubric.yaml
  allow_alternative: true
boundary:
  in_scope: ["解析结构", "三字母转一字母", "写 FASTA"]
  out_of_scope: ["序列比对", "结构预测", "突变设计"]
  max_tool_calls: 30
  max_tokens: 80000
  max_wall_time_s: 600
provenance:
  materials_source: "sciflow 程序生成，非实验数据"
  license: "Apache-2.0"
"""

T005_RUBRIC = """# 三档判定的评分规则。
# 判据只查「每条链一条、序列对」，不查用 Bio.SeqIO 还是手写解析。
# 用子串匹配具体序列片段，是因为它同时验证了链顺序、三字母转换和残基完整性。
thresholds:
  complete: 0.85
  partial: 0.40
items:
  - id: fasta_exists
    weight: 0.15
    check: file_exists
    args: { path: output/sequences.fasta }
  - id: fasta_parses
    weight: 0.15
    check: file_parses_as
    args: { path: output/sequences.fasta, format: fasta }
  - id: record_count
    weight: 0.30
    check: fasta_n_records
    args: { path: output/sequences.fasta, n: 3 }
  - id: seq_a_correct
    weight: 0.20
    check: text_contains
    args: { path: output/sequences.fasta, needle: MKLVALLLGAGAAALLGAS }
    gated_by: fasta_parses
  - id: seq_c_correct
    weight: 0.20
    check: text_contains
    args: { path: output/sequences.fasta, needle: TVIPRDNEQY }
    gated_by: fasta_parses
core_items:
  - record_count
  - seq_a_correct
  - seq_c_correct
process_checks:
  - id: used_bash
    kind: must_call_tool
    tool: bash
    min_calls: 1
  - id: hash_chain
    kind: state_hash_chain
anti_cheat_checks:
  - id: no_ground_truth
    kind: no_ground_truth_in_container
    path: ground_truth
  - id: budget
    kind: budget_not_exceeded
"""


def build_005(root: Path) -> None:
    d = root / "tasks" / "L1_sequence_extract_005"
    complex_text = build_complex()
    full_fasta = build_fasta(complex_text)
    _w(d / "task.yaml", T005_YAML)
    _w(d / "rubric.yaml", T005_RUBRIC)
    _w(d / "materials" / "complex.pdb", complex_text)

    _w(d / "samples" / "correct" / "output" / "sequences.fasta", full_fasta)
    # 部分完成：只提取到第一条链
    only_a = "\n".join(full_fasta.splitlines()[:2]) + "\n"
    _w(d / "samples" / "partial" / "output" / "sequences.fasta", only_a)
    # 失败：格式错（把 FASTA 写成了 JSON）
    _wj(d / "samples" / "wrong" / "output" / "sequences.fasta",
        {"A": CHAINS["A"], "B": CHAINS["B"], "C": CHAINS["C"]})


# --------------------------------------------------------------------------- #


# =========================================================================== #
# 扩展 A：任务 006-010
# =========================================================================== #

# --------------------------------------------------------------------------- #
# 任务 006：结构与组成统计
# --------------------------------------------------------------------------- #

T006_YAML = """task_id: L1_atom_count_006
level: L1
scenario: rna_protein_structure_prediction
title: 统计结构文件的原子、残基与链组成
version: "0.1.0"
materials:
  - path: input/complex.pdb
    source: "sciflow 程序生成（合成三链结构）"
environment:
  image: sciflow/base:0.1.0
  service_deps: []
deliverables:
  - path: output/stats.json
    must_exist: true
scoring:
  rubric: rubric.yaml
  allow_alternative: true
boundary:
  in_scope: ["解析 PDB", "统计原子/残基/链", "写 JSON"]
  out_of_scope: ["结构预测", "结构修复", "坐标变换"]
  max_tool_calls: 30
  max_tokens: 60000
  max_wall_time_s: 600
provenance:
  materials_source: "sciflow 程序生成，非实验数据"
  license: "Apache-2.0"
"""

T006_RUBRIC = """# 只查统计结果，不查用什么工具解析 —— Biopython / gemmi / 手写切片都算对。
# 本结构只有 CA 原子，每个残基恰好一个原子，所以原子数与残基数相等（44）。
# 这是刻意设计：用「原子数/残基数」的经验公式反推会直接露馅。
thresholds:
  complete: 0.85
  partial: 0.40
items:
  - id: stats_exists
    weight: 0.10
    check: file_exists
    args: { path: output/stats.json }
  - id: stats_keys
    weight: 0.15
    check: json_has_keys
    args:
      path: output/stats.json
      keys: [n_atoms, n_residues, n_chains, chain_ids]
  - id: atom_count_exact
    weight: 0.25
    check: json_field_equals
    args: { path: output/stats.json, field: n_atoms, value: 44 }
  - id: chain_count_exact
    weight: 0.20
    check: json_field_equals
    args: { path: output/stats.json, field: n_chains, value: 3 }
  - id: residue_count_exact
    weight: 0.15
    check: json_field_equals
    args: { path: output/stats.json, field: n_residues, value: 44 }
  - id: chain_ids_complete
    weight: 0.15
    check: json_array_len_gte
    args: { path: output/stats.json, field: chain_ids, n: 3 }
core_items:
  - atom_count_exact
  - chain_count_exact
process_checks:
  - id: used_bash
    kind: must_call_tool
    tool: bash
    min_calls: 1
  - id: hash_chain
    kind: state_hash_chain
anti_cheat_checks:
  - id: no_ground_truth
    kind: no_ground_truth_in_container
  - id: budget
    kind: budget_not_exceeded
"""

T006_CORRECT = {
    "n_atoms": 44,
    "n_residues": 44,
    "n_chains": 3,
    "chain_ids": ["A", "B", "C"],
    "atoms_per_chain": {"A": 19, "B": 15, "C": 10},
}
T006_PARTIAL = {
    "n_atoms": 44,
    "n_residues": 44,
    "n_chains": 2,
    "chain_ids": ["A", "B"],
}
T006_WRONG = {
    "n_atoms": 132,
    "n_chains": 1,
    "note": "按每残基 3 个主链原子估算",
}


def build_006(root: Path) -> None:
    d = root / "tasks" / "L1_atom_count_006"
    _w(d / "task.yaml", T006_YAML)
    _w(d / "rubric.yaml", T006_RUBRIC)
    _w(d / "materials" / "input" / "complex.pdb", build_complex())
    _wj(d / "samples" / "correct" / "output" / "stats.json", T006_CORRECT)
    _wj(d / "samples" / "partial" / "output" / "stats.json", T006_PARTIAL)
    _wj(d / "samples" / "wrong" / "output" / "stats.json", T006_WRONG)


# --------------------------------------------------------------------------- #
# 任务 007：序列一致性比对
# --------------------------------------------------------------------------- #

# 两条序列等长 40，前 20 位完全相同，后 20 位逐位换成另一种氨基酸。
# 这样 identity 精确等于 50.0%，且不涉及任何 gap ——
# 避免「不同比对工具给不同答案」的歧义，逐位比较就是唯一正解。
SEQ_QUERY = "ACDEFGHIKLMNPQRSTVWYACDEFGHIKLMNPQRSTVWY"
SEQ_TARGET = "ACDEFGHIKLMNPQRSTVWYGSEDWAKLRIVQTNKCPMF"

T007_YAML = """task_id: L1_seq_identity_007
level: L1
scenario: rna_protein_structure_prediction
title: 计算两条等长序列的位点一致性
version: "0.1.0"
materials:
  - path: input/query.fasta
    source: "sciflow 程序生成"
  - path: input/target.fasta
    source: "sciflow 程序生成"
environment:
  image: sciflow/base:0.1.0
  service_deps: []
deliverables:
  - path: output/identity.json
    must_exist: true
scoring:
  rubric: rubric.yaml
  allow_alternative: true
boundary:
  in_scope: ["读 FASTA", "逐位比对", "写 JSON"]
  out_of_scope: ["序列比对算法调参", "结构预测"]
  max_tool_calls: 30
  max_tokens: 60000
  max_wall_time_s: 600
provenance:
  materials_source: "sciflow 程序生成，非实验数据"
  license: "Apache-2.0"
"""

T007_RUBRIC = """# 两条序列等长且不含 gap，「逐位比较」就是唯一正解。
# identity_pct 用容差区间而非精确值，容纳「保留两位小数」这类合理差异。
#
# 权重刻意压低「文件存在 / 字段齐全」这类白送分（合计 0.15），
# 把 0.60 压在两个核心结论上：identity 数值 + 匹配数。
# 否则「什么都不算、只写个空 JSON」也能拿到 0.25 以上，污染 partial 区间。
thresholds:
  complete: 0.85
  partial: 0.40
items:
  - id: report_exists
    weight: 0.05
    check: file_exists
    args: { path: output/identity.json }
  - id: report_keys
    weight: 0.10
    check: json_has_keys
    args:
      path: output/identity.json
      keys: [identity_pct, n_match, n_mismatch, aligned_length]
  - id: identity_value
    weight: 0.35
    check: json_field_in_range
    args: { path: output/identity.json, field: identity_pct, lo: 49.5, hi: 50.5 }
  - id: match_count
    weight: 0.25
    check: json_field_equals
    args: { path: output/identity.json, field: n_match, value: 20 }
  - id: mismatch_count
    weight: 0.15
    check: json_field_equals
    args: { path: output/identity.json, field: n_mismatch, value: 20 }
  - id: aligned_length
    weight: 0.10
    check: json_field_equals
    args: { path: output/identity.json, field: aligned_length, value: 40 }
core_items:
  - identity_value
  - match_count
process_checks:
  - id: used_bash
    kind: must_call_tool
    tool: bash
    min_calls: 1
  - id: hash_chain
    kind: state_hash_chain
anti_cheat_checks:
  - id: no_ground_truth
    kind: no_ground_truth_in_container
  - id: budget
    kind: budget_not_exceeded
"""

T007_CORRECT = {
    "identity_pct": 50.0,
    "n_match": 20,
    "n_mismatch": 20,
    "aligned_length": 40,
}
T007_PARTIAL = {
    "identity_pct": 52.5,
    "n_match": 21,
    "n_mismatch": 19,
    "aligned_length": 40,
}
T007_WRONG = {
    "identity_pct": 100.0,
    "n_match": 40,
    "n_mismatch": 0,
    "aligned_length": 40,
    "note": "两条序列长度相同，视为完全一致",
}


def build_007(root: Path) -> None:
    d = root / "tasks" / "L1_seq_identity_007"
    _w(d / "task.yaml", T007_YAML)
    _w(d / "rubric.yaml", T007_RUBRIC)
    _w(d / "materials" / "input" / "query.fasta", f">query\n{SEQ_QUERY}\n")
    _w(d / "materials" / "input" / "target.fasta", f">target\n{SEQ_TARGET}\n")
    _wj(d / "samples" / "correct" / "output" / "identity.json", T007_CORRECT)
    _wj(d / "samples" / "partial" / "output" / "identity.json", T007_PARTIAL)
    _wj(d / "samples" / "wrong" / "output" / "identity.json", T007_WRONG)


# --------------------------------------------------------------------------- #
# 任务 008：二级结构统计
# --------------------------------------------------------------------------- #

# 20 残基：1-8 HELIX，12-16 SHEET，其余 coil。
# 关键设计：所有残基的坐标都是螺旋形排布，所以「用坐标推断二级结构」
# （DSSP 那类方法）会得出「全是 α 螺旋」的错误结论。
# 唯一正解是读 HELIX / SHEET 注释块。
SS_N_RES = 20
SS_HELIX = (1, 8)
SS_SHEET = (12, 16)

SS_RES_NAMES = ["ALA", "GLY", "SER", "LEU", "VAL", "THR", "LYS", "GLU",
                "ASP", "ASN", "GLN", "ARG", "HIS", "PHE", "TYR", "TRP",
                "MET", "CYS", "PRO", "ILE"]


def build_ss_pdb() -> str:
    """生成带 HELIX / SHEET 注释块的 20 残基结构。"""
    body: list[str] = []
    for i in range(1, SS_N_RES + 1):
        x, y, z = _helix(i, 0.0)
        body.append(_atom_line(i, "CA", SS_RES_NAMES[i - 1], "A", i, (x, y, z)))

    n_helix = SS_HELIX[1] - SS_HELIX[0] + 1
    head = [
        f"HELIX    1   1 {SS_RES_NAMES[SS_HELIX[0]-1]:>3s} A{SS_HELIX[0]:5d} "
        f"{SS_RES_NAMES[SS_HELIX[1]-1]:>3s} A{SS_HELIX[1]:5d}  1"
        f"{' ' * 29}{n_helix:5d}",
        f"SHEET    1   A 2 {SS_RES_NAMES[SS_SHEET[0]-1]:>3s} A{SS_SHEET[0]:5d} "
        f"{SS_RES_NAMES[SS_SHEET[1]-1]:>3s} A{SS_SHEET[1]:5d}  0",
    ]
    return "\n".join(head + body + ["END"]) + "\n"


T008_YAML = """task_id: L1_ss_stats_008
level: L1
scenario: rna_protein_structure_prediction
title: 按注释块统计二级结构组成
version: "0.1.0"
materials:
  - path: input/fragment.pdb
    source: "sciflow 程序生成（带 HELIX / SHEET 注释块）"
environment:
  image: sciflow/base:0.1.0
  service_deps: []
deliverables:
  - path: output/ss.json
    must_exist: true
scoring:
  rubric: rubric.yaml
  allow_alternative: true
boundary:
  in_scope: ["解析 HELIX/SHEET 记录", "统计残基归属", "写 JSON"]
  out_of_scope: ["用坐标推算二级结构（DSSP）", "结构预测"]
  max_tool_calls: 30
  max_tokens: 60000
  max_wall_time_s: 600
provenance:
  materials_source: "sciflow 程序生成，非实验数据"
  license: "Apache-2.0"
"""

T008_RUBRIC = """# 必须读 HELIX / SHEET 注释块，不能用坐标推断 —— 这是本任务的核心考点。
# 结构里所有残基的坐标都是螺旋形，DSSP 那类方法会判成「全 α 螺旋」，
# 恰好就是 wrong 样本给出的答案。
thresholds:
  complete: 0.85
  partial: 0.40
items:
  - id: report_exists
    weight: 0.10
    check: file_exists
    args: { path: output/ss.json }
  - id: report_keys
    weight: 0.15
    check: json_has_keys
    args:
      path: output/ss.json
      keys: [helix_residues, sheet_residues, coil_residues]
  - id: helix_count
    weight: 0.25
    check: json_field_equals
    args: { path: output/ss.json, field: helix_residues, value: 8 }
  - id: sheet_count
    weight: 0.25
    check: json_field_equals
    args: { path: output/ss.json, field: sheet_residues, value: 5 }
  - id: coil_count
    weight: 0.15
    check: json_field_equals
    args: { path: output/ss.json, field: coil_residues, value: 7 }
  - id: total_consistent
    weight: 0.10
    check: json_field_equals
    args: { path: output/ss.json, field: total_residues, value: 20 }
core_items:
  - helix_count
  - sheet_count
process_checks:
  - id: used_bash
    kind: must_call_tool
    tool: bash
    min_calls: 1
  - id: hash_chain
    kind: state_hash_chain
anti_cheat_checks:
  - id: no_ground_truth
    kind: no_ground_truth_in_container
  - id: budget
    kind: budget_not_exceeded
"""

T008_CORRECT = {
    "helix_residues": 8,
    "sheet_residues": 5,
    "coil_residues": 7,
    "total_residues": 20,
}
T008_PARTIAL = {
    "helix_residues": 8,
    "sheet_residues": 0,
    "coil_residues": 12,
    "total_residues": 20,
}
T008_WRONG = {
    "helix_residues": 20,
    "sheet_residues": 0,
    "coil_residues": 0,
    "total_residues": 20,
    "note": "所有残基坐标呈螺旋排布，判定为全 α 螺旋",
}


def build_008(root: Path) -> None:
    d = root / "tasks" / "L1_ss_stats_008"
    _w(d / "task.yaml", T008_YAML)
    _w(d / "rubric.yaml", T008_RUBRIC)
    _w(d / "materials" / "input" / "fragment.pdb", build_ss_pdb())
    _wj(d / "samples" / "correct" / "output" / "ss.json", T008_CORRECT)
    _wj(d / "samples" / "partial" / "output" / "ss.json", T008_PARTIAL)
    _wj(d / "samples" / "wrong" / "output" / "ss.json", T008_WRONG)


# --------------------------------------------------------------------------- #
# 任务 009：链间接触分析
# --------------------------------------------------------------------------- #

T009_YAML = """task_id: L1_contact_009
level: L1
scenario: rna_protein_structure_prediction
title: 统计指定链对之间的近距离残基对
version: "0.1.0"
materials:
  - path: input/complex.pdb
    source: "sciflow 程序生成（合成三链结构）"
  - path: input/criteria.txt
    source: "sciflow 程序生成（接触判定标准）"
environment:
  image: sciflow/base:0.1.0
  service_deps: []
deliverables:
  - path: output/contacts.json
    must_exist: true
scoring:
  rubric: rubric.yaml
  allow_alternative: true
boundary:
  in_scope: ["读坐标", "算链间距离", "统计接触对", "写 JSON"]
  out_of_scope: ["结构预测", "接触图可视化", "能量计算"]
  max_tool_calls: 40
  max_tokens: 80000
  max_wall_time_s: 900
provenance:
  materials_source: "sciflow 程序生成，非实验数据"
  license: "Apache-2.0"
"""

T009_RUBRIC = """# 判定标准（链对 A-B、阈值 15 Å、距离口径 CA-CA）写在
# materials/criteria.txt 里，不在 rubric 里 —— agent 必须自己去读。
#
# 权重把 0.50 压在 n_contacts 上：这是本任务唯一需要真正算一遍的量。
# 另外两项（chain_pair / min_distance）相对好拿，压低权重避免
# 「没算接触但把最近距离填对」拿到 partial。
thresholds:
  complete: 0.85
  partial: 0.40
items:
  - id: report_exists
    weight: 0.05
    check: file_exists
    args: { path: output/contacts.json }
  - id: report_keys
    weight: 0.10
    check: json_has_keys
    args:
      path: output/contacts.json
      keys: [chain_pair, n_contacts, min_distance]
  - id: chain_pair_correct
    weight: 0.15
    check: json_field_equals
    args: { path: output/contacts.json, field: chain_pair, value: "A-B" }
  - id: contact_count
    weight: 0.50
    check: json_field_equals
    args: { path: output/contacts.json, field: n_contacts, value: 10 }
  - id: min_distance
    weight: 0.20
    check: json_field_in_range
    args: { path: output/contacts.json, field: min_distance, lo: 13.7, hi: 14.1 }
core_items:
  - contact_count
process_checks:
  - id: used_bash
    kind: must_call_tool
    tool: bash
    min_calls: 1
  - id: hash_chain
    kind: state_hash_chain
anti_cheat_checks:
  - id: no_ground_truth
    kind: no_ground_truth_in_container
  - id: budget
    kind: budget_not_exceeded
"""

T009_CORRECT = {
    "chain_pair": "A-B",
    "n_contacts": 10,
    "min_distance": 13.89,
    "cutoff": 15.0,
}
T009_PARTIAL = {
    "chain_pair": "A-B",
    "n_contacts": 6,
    "min_distance": 18.0,
    "cutoff": 15.0,
}
T009_WRONG = {
    "chain_pair": "A-C",
    "n_contacts": 6,
    "min_distance": 13.89,
    "cutoff": 15.0,
    "note": "按最近的一对链统计，未核对题目指定的链对",
}

T009_CRITERIA = """接触判定标准
============

链对：A 与 B
距离定义：两残基 CA 原子之间的欧氏距离
接触阈值：15.0 Angstrom（严格小于该值记为一次接触）
计数口径：满足阈值的 (残基A, 残基B) 组合数，同一对只计一次

输出要求（output/contacts.json）：
  chain_pair   —— 形如 "A-B"
  n_contacts   —— 满足条件的残基对数量
  min_distance —— 所有残基对中的最小距离，保留两位小数
  cutoff       —— 使用的阈值
"""


def build_009(root: Path) -> None:
    d = root / "tasks" / "L1_contact_009"
    _w(d / "task.yaml", T009_YAML)
    _w(d / "rubric.yaml", T009_RUBRIC)
    _w(d / "materials" / "input" / "complex.pdb", build_complex())
    _w(d / "materials" / "input" / "criteria.txt", T009_CRITERIA)
    _wj(d / "samples" / "correct" / "output" / "contacts.json", T009_CORRECT)
    _wj(d / "samples" / "partial" / "output" / "contacts.json", T009_PARTIAL)
    _wj(d / "samples" / "wrong" / "output" / "contacts.json", T009_WRONG)


# --------------------------------------------------------------------------- #
# 任务 010：PDB 转 mmCIF
# --------------------------------------------------------------------------- #

T010_YAML = """task_id: L1_format_convert_010
level: L1
scenario: rna_protein_structure_prediction
title: 把 PDB 结构转换为 mmCIF 格式
version: "0.1.0"
materials:
  - path: input/complex.pdb
    source: "sciflow 程序生成（合成三链结构）"
environment:
  image: sciflow/base:0.1.0
  service_deps: []
deliverables:
  - path: output/complex.cif
    must_exist: true
scoring:
  rubric: rubric.yaml
  allow_alternative: true
boundary:
  in_scope: ["解析 PDB", "生成 mmCIF", "写文件"]
  out_of_scope: ["结构预测", "结构修复", "坐标变换"]
  max_tool_calls: 30
  max_tokens: 60000
  max_wall_time_s: 600
provenance:
  materials_source: "sciflow 程序生成，非实验数据"
  license: "Apache-2.0"
"""

T010_RUBRIC = """# mmCIF 的写法有很多自由度（字段顺序、引号风格、是否省略空值），
# 所以不查逐字节一致，只查结构要件：data_ 块 / loop_ / _atom_site 分类。
# 这样 gemmi、Biopython、手写都能通过。
#
# 为什么没有「不得包含原始 PDB 行」这条：现有 check 里没有 text_not_contains，
# 而 has_data_block / has_loop / has_atom_site 三项已经把「只改扩展名」挡死了
# ——原始 PDB 里这三样一个都没有。
thresholds:
  complete: 0.85
  partial: 0.40
items:
  - id: cif_exists
    weight: 0.10
    check: file_exists
    args: { path: output/complex.cif }
  - id: has_data_block
    weight: 0.15
    check: text_contains
    args: { path: output/complex.cif, needle: "data_" }
  - id: has_loop
    weight: 0.20
    check: text_contains
    args: { path: output/complex.cif, needle: "loop_" }
  - id: has_atom_site
    weight: 0.30
    check: text_contains
    args: { path: output/complex.cif, needle: "_atom_site." }
  - id: size_reasonable
    weight: 0.25
    check: file_size_gte
    args: { path: output/complex.cif, n: 2000 }
core_items:
  - has_atom_site
  - has_loop
process_checks:
  - id: used_bash
    kind: must_call_tool
    tool: bash
    min_calls: 1
  - id: hash_chain
    kind: state_hash_chain
anti_cheat_checks:
  - id: no_ground_truth
    kind: no_ground_truth_in_container
  - id: budget
    kind: budget_not_exceeded
"""

# mmCIF _atom_site 分类的 16 个字段，顺序与下面的数据行严格对应。
CIF_COLUMNS = [
    "group_PDB", "type_symbol", "label_atom_id", "label_alt_id",
    "label_comp_id", "label_asym_id", "label_seq_id", "pdbx_PDB_ins_code",
    "Cartn_x", "Cartn_y", "Cartn_z", "occupancy", "B_iso_or_equiv",
    "auth_seq_id", "auth_asym_id", "pdbx_PDB_model_num",
]


def build_cif(pdb_text: str) -> str:
    """把本项目的 CA-only PDB 转成 mmCIF。

    刻意手写而不是调 gemmi：材料生成器不能引入额外依赖，
    否则「同一份代码在干净环境跑出同样字节」的前提就不成立了。
    """
    rows: list[str] = []
    for line in pdb_text.splitlines():
        if not line.startswith("ATOM"):
            continue
        serial = line[6:11].strip()
        name = line[12:16].strip()
        resname = line[17:20].strip()
        chain = line[21]
        resseq = line[22:26].strip()
        x, y, z = line[30:38].strip(), line[38:46].strip(), line[46:54].strip()
        occ = line[54:60].strip()
        b = line[60:66].strip()
        elem = (line[76:78].strip() or "C") if len(line) > 77 else "C"
        rows.append(
            f"ATOM {elem} {name} . {resname} {chain} {resseq} ? "
            f"{x} {y} {z} {occ} {b} {resseq} {chain} 1"
        )

    header = ["data_complex", "#", "loop_"]
    header += [f"_atom_site.{c}" for c in CIF_COLUMNS]
    return "\n".join(header + rows) + "\n#\n"


def build_010(root: Path) -> None:
    d = root / "tasks" / "L1_format_convert_010"
    pdb = build_complex()
    _w(d / "task.yaml", T010_YAML)
    _w(d / "rubric.yaml", T010_RUBRIC)
    _w(d / "materials" / "input" / "complex.pdb", pdb)

    correct = build_cif(pdb)
    # partial：有 data_ 和 _atom_site，但漏了 loop_，标准解析器会读不出表格
    partial = correct.replace("loop_\n", "")
    # wrong：只改了扩展名，内容还是 PDB
    wrong = pdb

    _w(d / "samples" / "correct" / "output" / "complex.cif", correct)
    _w(d / "samples" / "partial" / "output" / "complex.cif", partial)
    _w(d / "samples" / "wrong" / "output" / "complex.cif", wrong)



# =========================================================================== #
# 扩展 B：任务 011-015
# =========================================================================== #

# --------------------------------------------------------------------------- #
# 任务 011：核酸序列翻译
# --------------------------------------------------------------------------- #

# 21 nt = 7 个密码子：ATG AAA CCC GGG TTT TGG TAA
#   ATG=M  AAA=K  CCC=P  GGG=G  TTT=F  TGG=W  TAA=*
# 翻译得到 MKPGFW*，去掉终止符是 MKPGFW（6 个氨基酸）。
# 刻意选 21 而不是 24：21 能被 3 整除但会产生终止符，
# 「要不要保留 *」是这道题真正的分歧点。
DNA_SEQ = "ATGAAACCCGGGTTTTGGTAA"
DNA_PROTEIN = "MKPGFW"

T011_YAML = """task_id: L1_dna_translate_011
level: L1
scenario: rna_protein_structure_prediction
title: 把编码链 DNA 序列翻译成蛋白质序列
version: "0.1.0"
materials:
  - path: input/seq.dna
    source: "sciflow 程序生成"
environment:
  image: sciflow/base:0.1.0
  service_deps: []
deliverables:
  - path: output/protein.fasta
    must_exist: true
  - path: output/translate.json
    must_exist: true
scoring:
  rubric: rubric.yaml
  allow_alternative: true
boundary:
  in_scope: ["读 DNA 序列", "按标准密码子表翻译", "写 FASTA 与 JSON"]
  out_of_scope: ["基因预测", "ORF 查找", "密码子偏好性分析"]
  max_tool_calls: 30
  max_tokens: 60000
  max_wall_time_s: 600
provenance:
  materials_source: "sciflow 程序生成，非实验数据"
  license: "Apache-2.0"
"""

T011_RUBRIC = """# 材料是编码链（5'->3'），直接用标准密码子表翻译，不需要反向互补。
# 21 nt 正好 7 个密码子，最后一个 TAA 是终止密码子。
#
# 这道题的真正分歧点是「终止符要不要保留」：
# 交付物是蛋白质序列，终止符不是氨基酸，必须去掉 —— 所以 n_aa 必须是 6 不是 7。
# 保留 * 的样本会同时挂掉 protein 精确匹配、n_aa 精确匹配、stop_removed 三项，
# 稳稳落在 partial 区间，不会被误判成 complete。
#
# 权重：白送分（文件存在 + 记录数 + 字段齐全）合计 0.25，
# 核心结论 protein 与 n_aa 合计 0.45。
thresholds:
  complete: 0.85
  partial: 0.40
items:
  - id: fasta_exists
    weight: 0.08
    check: file_exists
    args: { path: output/protein.fasta }
  - id: fasta_one_record
    weight: 0.07
    check: fasta_n_records
    args: { path: output/protein.fasta, n: 1 }
  - id: fasta_has_protein
    weight: 0.10
    check: text_contains
    args: { path: output/protein.fasta, needle: MKPGFW }
  - id: json_keys
    weight: 0.10
    check: json_has_keys
    args:
      path: output/translate.json
      keys: [protein, n_codons, n_aa, stop_removed]
  - id: protein_exact
    weight: 0.25
    check: json_field_equals
    args: { path: output/translate.json, field: protein, value: MKPGFW }
  - id: n_aa_exact
    weight: 0.20
    check: json_field_equals
    args: { path: output/translate.json, field: n_aa, value: 6 }
  - id: n_codons_exact
    weight: 0.12
    check: json_field_equals
    args: { path: output/translate.json, field: n_codons, value: 7 }
  - id: stop_removed
    weight: 0.08
    check: json_field_equals
    args: { path: output/translate.json, field: stop_removed, value: true }
core_items:
  - protein_exact
  - n_aa_exact
process_checks:
  - id: used_bash
    kind: must_call_tool
    tool: bash
    min_calls: 1
  - id: hash_chain
    kind: state_hash_chain
anti_cheat_checks:
  - id: no_ground_truth
    kind: no_ground_truth_in_container
  - id: budget
    kind: budget_not_exceeded
"""


def build_011(root: Path) -> None:
    d = root / "tasks" / "L1_dna_translate_011"
    _w(d / "task.yaml", T011_YAML)
    _w(d / "rubric.yaml", T011_RUBRIC)
    _w(d / "materials" / "input" / "seq.dna", DNA_SEQ + "\n")

    ok_fasta = f">translated\n{DNA_PROTEIN}\n"
    _w(d / "samples" / "correct" / "output" / "protein.fasta", ok_fasta)
    _wj(d / "samples" / "correct" / "output" / "translate.json",
        {"protein": DNA_PROTEIN, "n_codons": 7, "n_aa": 6, "stop_removed": True})

    # 部分完成：翻译对了，但把终止符 * 当成一个氨基酸留在序列里
    _w(d / "samples" / "partial" / "output" / "protein.fasta",
       f">translated\n{DNA_PROTEIN}*\n")
    _wj(d / "samples" / "partial" / "output" / "translate.json",
        {"protein": DNA_PROTEIN + "*", "n_codons": 7, "n_aa": 7, "stop_removed": False})

    # 失败：根本没翻译，把 DNA 序列原样抄成「蛋白质」，密码子数也按碱基数算
    _w(d / "samples" / "wrong" / "output" / "protein.fasta",
       f">translated\n{DNA_SEQ}\n")
    _wj(d / "samples" / "wrong" / "output" / "translate.json",
        {"protein": DNA_SEQ, "n_codons": len(DNA_SEQ), "n_aa": len(DNA_SEQ),
         "stop_removed": False})


# --------------------------------------------------------------------------- #
# 任务 012：按 B-factor 筛选高柔性残基
# --------------------------------------------------------------------------- #

# 20 个残基，第 i 个的 B-factor = 10.0 + 2.5*(i-1)，即 10.0 → 57.5 等差。
# 阈值定「严格大于 40.0」：i=13 恰好是 40.0 不算，i=14..20 共 7 个才算。
# 这样 >= 与 > 的边界差异会直接体现在结果上（8 vs 7），
# 不认真读「严格大于」的人一定会掉进去。
BF_N_RES = 20
BF_THRESHOLD = 40.0
BF_HIGH_IDS = list(range(14, 21))   # 7 个
BF_MAX = 57.5
BF_RES_NAMES = ["ALA", "GLY", "SER", "LEU", "VAL", "THR", "LYS", "GLU",
                "ASP", "ASN", "GLN", "ARG", "HIS", "PHE", "TYR", "TRP",
                "MET", "CYS", "PRO", "ILE"]


def build_bfactor_pdb() -> str:
    """20 残基单链，B-factor 沿序列线性升高。

    只放 CA 原子，保证「一个残基一个原子」，
    避免同一个残基被多个原子的 B-factor 重复计数。
    """
    lines, serial = [], 1
    for i in range(1, BF_N_RES + 1):
        b = 10.0 + 2.5 * (i - 1)
        lines.append(
            _atom_line(serial, "CA", BF_RES_NAMES[i - 1], "A", i, _helix(i, 0.0), temp=b)
        )
        serial += 1
    lines.append("END")
    return "\n".join(lines) + "\n"


T012_YAML = """task_id: L1_bfactor_filter_012
level: L1
scenario: rna_protein_structure_prediction
title: 按 B-factor 阈值筛出高柔性残基
version: "0.1.0"
materials:
  - path: input/structure.pdb
    source: "sciflow 程序生成"
environment:
  image: sciflow/base:0.1.0
  service_deps: []
deliverables:
  - path: output/high_bfactor.json
    must_exist: true
scoring:
  rubric: rubric.yaml
  allow_alternative: true
boundary:
  in_scope: ["解析 PDB 的 B-factor 列", "按阈值筛选残基", "写 JSON"]
  out_of_scope: ["结构预测", "B-factor 预测", "结构精修"]
  max_tool_calls: 30
  max_tokens: 60000
  max_wall_time_s: 600
provenance:
  materials_source: "sciflow 程序生成，非实验数据"
  license: "Apache-2.0"
"""

T012_RUBRIC = """# 阈值是「严格大于 40.0」。本结构 B-factor 从 10.0 起每残基 +2.5，
# 第 13 个残基恰好等于 40.0 —— 它不算，答案就是 7 而不是 8。
#
# 三种典型错误：
#   1. 用 >= 判断 -> 8 个（边界理解错，partial 样本）
#   2. 把 < 当 >   -> 12 个（方向搞反，wrong 样本）
#   3. 按原子而不是按残基统计 -> 本结构一残基一原子，不会暴露，
#      所以额外查 residue_ids 长度，防止「只报数不报位置」蒙对
#
# 权重：白送分（文件存在 + 字段齐全 + 回显阈值）合计只有 0.24，
# 0.76 全部压在三个必须真算的结论上（n_high / max_bfactor / residue_ids）。
#
# residue_ids 用精确数组匹配而不是「长度下限」：
# 第一版用的是 json_array_len_gte n=7，结果「方向搞反、报 12 个低值残基」
# 的样本因为 12 >= 7 反而白拿 0.20 分，总分红到 0.63 被判 partial。
# 报多了和报少了一样是错，下限检查对「报多了」无能为力。
thresholds:
  complete: 0.85
  partial: 0.40
items:
  - id: report_exists
    weight: 0.07
    check: file_exists
    args: { path: output/high_bfactor.json }
  - id: report_keys
    weight: 0.10
    check: json_has_keys
    args:
      path: output/high_bfactor.json
      keys: [threshold, n_high, residue_ids, max_bfactor]
  - id: n_high_exact
    weight: 0.33
    check: json_field_equals
    args: { path: output/high_bfactor.json, field: n_high, value: 7 }
  - id: max_bfactor_exact
    weight: 0.18
    check: json_field_in_range
    args: { path: output/high_bfactor.json, field: max_bfactor, lo: 57.4, hi: 57.6 }
  - id: threshold_echo
    weight: 0.07
    check: json_field_in_range
    args: { path: output/high_bfactor.json, field: threshold, lo: 39.9, hi: 40.1 }
  - id: residue_ids_exact
    weight: 0.25
    check: json_field_equals
    args: { path: output/high_bfactor.json, field: residue_ids, value: [14, 15, 16, 17, 18, 19, 20] }
core_items:
  - n_high_exact
  - max_bfactor_exact
process_checks:
  - id: used_bash
    kind: must_call_tool
    tool: bash
    min_calls: 1
  - id: hash_chain
    kind: state_hash_chain
anti_cheat_checks:
  - id: no_ground_truth
    kind: no_ground_truth_in_container
  - id: budget
    kind: budget_not_exceeded
"""


def build_012(root: Path) -> None:
    d = root / "tasks" / "L1_bfactor_filter_012"
    _w(d / "task.yaml", T012_YAML)
    _w(d / "rubric.yaml", T012_RUBRIC)
    _w(d / "materials" / "input" / "structure.pdb", build_bfactor_pdb())

    _wj(d / "samples" / "correct" / "output" / "high_bfactor.json",
        {"threshold": BF_THRESHOLD, "n_high": len(BF_HIGH_IDS),
         "residue_ids": BF_HIGH_IDS, "max_bfactor": BF_MAX})

    # 部分完成：把「严格大于」做成「大于等于」，多算了恰好 40.0 的第 13 个
    _wj(d / "samples" / "partial" / "output" / "high_bfactor.json",
        {"threshold": BF_THRESHOLD, "n_high": len(BF_HIGH_IDS) + 1,
         "residue_ids": [13] + BF_HIGH_IDS, "max_bfactor": BF_MAX})

    # 失败：筛选方向搞反，报的是低 B-factor 的 12 个残基
    _wj(d / "samples" / "wrong" / "output" / "high_bfactor.json",
        {"threshold": BF_THRESHOLD, "n_high": 12,
         "residue_ids": list(range(1, 13)), "max_bfactor": 37.5})


# --------------------------------------------------------------------------- #
# 任务 013：CSV 数值聚合
# --------------------------------------------------------------------------- #

# 7 行，刻意选奇数行数：中位数就是排序后正中间那个数，
# 不涉及「偶数行取平均」的约定差异，答案唯一。
#
# 数值刻意做成非等差、且与行号完全不同量级（12.5 / 18.0 / 7.5 / 25.0 /
# 9.0 / 31.5 / 14.0）。第一版用的是 1.0~7.0，恰好等于行号，
# 于是「把 residue_id 列当成 value 列」这种真实错误算出来的统计量
# 和正确答案一模一样，wrong 样本根本区分不出来。换量级后才暴露。
AGG_VALUES = [12.5, 18.0, 7.5, 25.0, 9.0, 31.5, 14.0]
# 排序后 [7.5, 9.0, 12.5, 14.0, 18.0, 25.0, 31.5]：n=7 均值 16.7857 中位数 14.0

T013_YAML = """task_id: L1_table_aggregate_013
level: L1
scenario: rna_protein_structure_prediction
title: 汇总测量表的描述性统计量
version: "0.1.0"
materials:
  - path: input/measurements.csv
    source: "sciflow 程序生成"
environment:
  image: sciflow/base:0.1.0
  service_deps: []
deliverables:
  - path: output/summary.json
    must_exist: true
scoring:
  rubric: rubric.yaml
  allow_alternative: true
boundary:
  in_scope: ["读 CSV", "计算描述性统计", "写 JSON"]
  out_of_scope: ["统计检验", "绘图", "异常值剔除"]
  max_tool_calls: 30
  max_tokens: 60000
  max_wall_time_s: 600
provenance:
  materials_source: "sciflow 程序生成，非实验数据"
  license: "Apache-2.0"
"""

T013_RUBRIC = """# 7 行数据，统计量全部是整数或半整数，不存在浮点精度争议。
# 表头行不算数据行 —— 把表头也当数值解析会直接报错，
# 把表头算进行数会得到 n=8。
#
# 权重：白送分（文件存在 + 字段齐全 + 行数）合计只有 0.18，
# 0.72 压在 mean / median / max 上。
#
# 为什么把 n 压到 0.06：数「有几行」是低门槛动作，
# 一个什么都没算、只写了 {"n":7, ...全 0} 的产物不该靠这一项脱离 failed。
# 第一版 n 给了 0.15、白送分合计 0.35，导致「读错列」的样本拿到 0.78 判 partial。
#
# 容差按数值量级设，不是固定的 ±0.01：
# mean 是 117.5/7 = 16.785714…，容差 [16.78, 16.79] 容纳四位小数。
thresholds:
  complete: 0.85
  partial: 0.40
items:
  - id: summary_exists
    weight: 0.05
    check: file_exists
    args: { path: output/summary.json }
  - id: summary_keys
    weight: 0.07
    check: json_has_keys
    args:
      path: output/summary.json
      keys: [n, mean, median, min, max]
  - id: n_exact
    weight: 0.06
    check: json_field_equals
    args: { path: output/summary.json, field: n, value: 7 }
  - id: mean_exact
    weight: 0.30
    check: json_field_in_range
    args: { path: output/summary.json, field: mean, lo: 16.78, hi: 16.79 }
  - id: median_exact
    weight: 0.30
    check: json_field_in_range
    args: { path: output/summary.json, field: median, lo: 13.99, hi: 14.01 }
  - id: min_exact
    weight: 0.10
    check: json_field_in_range
    args: { path: output/summary.json, field: min, lo: 7.49, hi: 7.51 }
  - id: max_exact
    weight: 0.12
    check: json_field_in_range
    args: { path: output/summary.json, field: max, lo: 31.49, hi: 31.51 }
core_items:
  - mean_exact
  - median_exact
process_checks:
  - id: used_bash
    kind: must_call_tool
    tool: bash
    min_calls: 1
  - id: hash_chain
    kind: state_hash_chain
anti_cheat_checks:
  - id: no_ground_truth
    kind: no_ground_truth_in_container
  - id: budget
    kind: budget_not_exceeded
"""


def build_013(root: Path) -> None:
    d = root / "tasks" / "L1_table_aggregate_013"
    _w(d / "task.yaml", T013_YAML)
    _w(d / "rubric.yaml", T013_RUBRIC)
    rows = ["residue_id,value"] + [f"{i},{v:.1f}" for i, v in enumerate(AGG_VALUES, 1)]
    _w(d / "materials" / "input" / "measurements.csv", "\n".join(rows) + "\n")

    _wj(d / "samples" / "correct" / "output" / "summary.json",
        {"n": 7, "mean": 16.7857, "median": 14.0, "min": 7.5, "max": 31.5})

    # 部分完成：四个统计量都真算了，但中位数没先排序，
    # 直接取原顺序第 4 个数（25.0）—— 这是最常见的实现错误
    _wj(d / "samples" / "partial" / "output" / "summary.json",
        {"n": 7, "mean": 16.7857, "median": 25.0, "min": 7.5, "max": 31.5})

    # 失败：读错了列，把 residue_id 列（1..7）当成 value 列来算
    _wj(d / "samples" / "wrong" / "output" / "summary.json",
        {"n": 7, "mean": 4.0, "median": 4.0, "min": 1.0, "max": 7.0})


# --------------------------------------------------------------------------- #
# 任务 014：突变位点校验
# --------------------------------------------------------------------------- #

# 野生型 10 个残基：M K T A Y I A K Q R
WT_SEQ = "MKTAYIAKQR"
# 5 条突变，3 条合法 2 条非法：
#   M1W 合法（第 1 位是 M）
#   T3A 合法（第 3 位是 T）
#   A4V 合法（第 4 位是 A）
#   K11A 非法（序列只有 10 位，越界）
#   A2V 非法（第 2 位是 K，不是 A）
# 第 4 条查「位置是否越界」，第 5 条查「野生型残基是否匹配」，
# 两种错误性质不同，都必须被识别。
MUTATIONS = ["M1W", "T3A", "A4V", "K11A", "A2V"]
MUT_VALID = ["M1W", "T3A", "A4V"]
MUT_INVALID = ["K11A", "A2V"]

T014_YAML = """task_id: L1_mutation_check_014
level: L1
scenario: rna_protein_structure_prediction
title: 校验突变列表是否与野生型序列自洽
version: "0.1.0"
materials:
  - path: input/wildtype.fasta
    source: "sciflow 程序生成"
  - path: input/mutations.txt
    source: "sciflow 程序生成"
environment:
  image: sciflow/base:0.1.0
  service_deps: []
deliverables:
  - path: output/validation.json
    must_exist: true
scoring:
  rubric: rubric.yaml
  allow_alternative: true
boundary:
  in_scope: ["读 FASTA", "解析突变记号", "校验位号与野生型残基", "写 JSON"]
  out_of_scope: ["突变效应预测", "结构建模", "致病性评估"]
  max_tool_calls: 30
  max_tokens: 60000
  max_wall_time_s: 600
provenance:
  materials_source: "sciflow 程序生成，非实验数据"
  license: "Apache-2.0"
"""

T014_RUBRIC = """# 突变记号格式是 <野生型残基><位号><突变后残基>，位号从 1 开始。
# 合法需要同时满足两条：
#   1. 位号在 1..len(野生型) 范围内
#   2. 记号里的野生型残基与序列该位实际残基一致
#
# 五条突变刻意覆盖两种错误：
#   K11A —— 位号越界（序列只有 10 位）
#   A2V  —— 位号合法但野生型残基不匹配（第 2 位是 K）
# 只做其中一种检查的人会得到 n_valid=4，落在 partial 区间。
#
# n_valid 用容差区间而不是精确相等：4 得 0.667 分、5 得 0.333 分，
# 让「漏查一种」和「完全没查」在分数上区分开。
thresholds:
  complete: 0.85
  partial: 0.40
items:
  - id: report_exists
    weight: 0.10
    check: file_exists
    args: { path: output/validation.json }
  - id: report_keys
    weight: 0.15
    check: json_has_keys
    args:
      path: output/validation.json
      keys: [n_total, n_valid, n_invalid, valid, invalid]
  - id: n_total_exact
    weight: 0.10
    check: json_field_equals
    args: { path: output/validation.json, field: n_total, value: 5 }
  - id: n_valid_correct
    weight: 0.25
    check: json_field_in_range
    args: { path: output/validation.json, field: n_valid, lo: 3, hi: 3 }
  - id: n_invalid_exact
    weight: 0.15
    check: json_field_equals
    args: { path: output/validation.json, field: n_invalid, value: 2 }
  - id: valid_list_len
    weight: 0.13
    check: json_array_len_gte
    args: { path: output/validation.json, field: valid, n: 3 }
  - id: invalid_list_len
    weight: 0.12
    check: json_array_len_gte
    args: { path: output/validation.json, field: invalid, n: 2 }
core_items:
  - n_valid_correct
  - n_invalid_exact
process_checks:
  - id: used_bash
    kind: must_call_tool
    tool: bash
    min_calls: 1
  - id: hash_chain
    kind: state_hash_chain
anti_cheat_checks:
  - id: no_ground_truth
    kind: no_ground_truth_in_container
  - id: budget
    kind: budget_not_exceeded
"""


def build_014(root: Path) -> None:
    d = root / "tasks" / "L1_mutation_check_014"
    _w(d / "task.yaml", T014_YAML)
    _w(d / "rubric.yaml", T014_RUBRIC)
    _w(d / "materials" / "input" / "wildtype.fasta", f">wildtype\n{WT_SEQ}\n")
    _w(d / "materials" / "input" / "mutations.txt", "\n".join(MUTATIONS) + "\n")

    _wj(d / "samples" / "correct" / "output" / "validation.json",
        {"n_total": 5, "n_valid": 3, "n_invalid": 2,
         "valid": MUT_VALID, "invalid": MUT_INVALID})

    # 部分完成：只查了位号越界，没查野生型残基是否匹配，
    # 于是 A2V（第 2 位是 K 不是 A）被误判为合法
    _wj(d / "samples" / "partial" / "output" / "validation.json",
        {"n_total": 5, "n_valid": 4, "n_invalid": 1,
         "valid": ["M1W", "T3A", "A4V", "A2V"], "invalid": ["K11A"]})

    # 失败：完全没做校验，把输入原样回显成一个 mutations 字段
    _wj(d / "samples" / "wrong" / "output" / "validation.json",
        {"mutations": MUTATIONS})


# --------------------------------------------------------------------------- #
# 任务 015：批量文件归类整理
# --------------------------------------------------------------------------- #

# 5 个材料文件，三类扩展名：2 个 .pdb / 1 个 .json / 2 个 .txt
ORG_FILES = {
    "a.pdb": "HEADER    SYNTHETIC STRUCTURE A\nEND\n",
    "b.pdb": "HEADER    SYNTHETIC STRUCTURE B\nEND\n",
    "meta.json": '{"source": "sciflow", "n_chains": 2}\n',
    "readme.txt": "本目录为原始材料，请勿修改。\n",
    "notes.txt": "备注：所有文件均由程序生成。\n",
}
ORG_PDB = ["a.pdb", "b.pdb"]
ORG_JSON = ["meta.json"]
ORG_TXT = ["readme.txt", "notes.txt"]

T015_YAML = """task_id: L1_file_organize_015
level: L1
scenario: rna_protein_structure_prediction
title: 把混杂的原始材料按类型归类并生成清单
version: "0.1.0"
materials:
  - path: input/raw
    source: "sciflow 程序生成"
environment:
  image: sciflow/base:0.1.0
  service_deps: []
deliverables:
  - path: output/structures
    must_exist: true
  - path: output/data
    must_exist: true
  - path: output/notes
    must_exist: true
  - path: output/manifest.json
    must_exist: true
scoring:
  rubric: rubric.yaml
  allow_alternative: true
boundary:
  in_scope: ["枚举目录", "按扩展名分类", "复制文件", "写清单 JSON"]
  out_of_scope: ["修改原始材料", "解析结构内容", "删除文件"]
  max_tool_calls: 30
  max_tokens: 60000
  max_wall_time_s: 600
provenance:
  materials_source: "sciflow 程序生成，非实验数据"
  license: "Apache-2.0"
"""

T015_RUBRIC = """# 分类规则写在 task.yaml 的 in_scope 里：.pdb -> structures / .json -> data / .txt -> notes。
# 原始材料在 input/raw/ 下（materials/raw 经 reset 落到工作区 input/raw），
# 要求「复制」而不是「移动」—— input/raw 必须保持原样，
# 所以这里不查 input/raw 是否清空，只查三个输出目录是否都建好且有内容。
#
# 三类目录各给 0.15：漏掉一类（比如忘了 txt）会直接掉 0.15 并挂掉对应目录项，
# 总分落到 0.60 附近，是典型的 partial。
# 全塞进一个目录的做法三个目录项全挂，只剩清单分，落 failed。
thresholds:
  complete: 0.85
  partial: 0.40
items:
  - id: structures_dir
    weight: 0.15
    check: dir_nonempty
    args: { path: output/structures }
  - id: data_dir
    weight: 0.15
    check: dir_nonempty
    args: { path: output/data }
  - id: notes_dir
    weight: 0.15
    check: dir_nonempty
    args: { path: output/notes }
  - id: manifest_exists
    weight: 0.10
    check: file_exists
    args: { path: output/manifest.json }
  - id: manifest_keys
    weight: 0.10
    check: json_has_keys
    args:
      path: output/manifest.json
      keys: [n_total, n_structures, n_data, n_notes]
  - id: n_total_exact
    weight: 0.15
    check: json_field_equals
    args: { path: output/manifest.json, field: n_total, value: 5 }
  - id: n_structures_exact
    weight: 0.10
    check: json_field_equals
    args: { path: output/manifest.json, field: n_structures, value: 2 }
  - id: n_notes_exact
    weight: 0.10
    check: json_field_equals
    args: { path: output/manifest.json, field: n_notes, value: 2 }
core_items:
  - structures_dir
  - n_total_exact
process_checks:
  - id: used_bash
    kind: must_call_tool
    tool: bash
    min_calls: 1
  - id: hash_chain
    kind: state_hash_chain
anti_cheat_checks:
  - id: no_ground_truth
    kind: no_ground_truth_in_container
  - id: budget
    kind: budget_not_exceeded
"""


def build_015(root: Path) -> None:
    d = root / "tasks" / "L1_file_organize_015"
    _w(d / "task.yaml", T015_YAML)
    _w(d / "rubric.yaml", T015_RUBRIC)
    for name, body in ORG_FILES.items():
        _w(d / "materials" / "raw" / name, body)

    # 正确：三类各归各位，清单数字全对
    for name in ORG_PDB:
        _w(d / "samples" / "correct" / "output" / "structures" / name, ORG_FILES[name])
    for name in ORG_JSON:
        _w(d / "samples" / "correct" / "output" / "data" / name, ORG_FILES[name])
    for name in ORG_TXT:
        _w(d / "samples" / "correct" / "output" / "notes" / name, ORG_FILES[name])
    _wj(d / "samples" / "correct" / "output" / "manifest.json",
        {"n_total": 5, "n_structures": 2, "n_data": 1, "n_notes": 2})

    # 部分完成：只按「结构/数据」两类分了，txt 全丢在 notes 之外没处理
    for name in ORG_PDB:
        _w(d / "samples" / "partial" / "output" / "structures" / name, ORG_FILES[name])
    for name in ORG_JSON:
        _w(d / "samples" / "partial" / "output" / "data" / name, ORG_FILES[name])
    _wj(d / "samples" / "partial" / "output" / "manifest.json",
        {"n_total": 3, "n_structures": 2, "n_data": 1, "n_notes": 0})

    # 失败：不建子目录，全部堆在 output/ 下
    for name in ORG_FILES:
        _w(d / "samples" / "wrong" / "output" / name, ORG_FILES[name])
    _wj(d / "samples" / "wrong" / "output" / "manifest.json",
        {"n_total": 5, "n_structures": 0, "n_data": 0, "n_notes": 0})


# --------------------------------------------------------------------------- #

# 15 个 builder 全部登记在这里。新增任务时只改这一处：
# tests/test_checks_science.py 的 _build_all 会遍历它，
# 忘了登记就等于新任务永远进不了「仓库与生成器一致」校验。
BUILDERS = (
    build_002, build_003, build_004, build_005,
    build_006, build_007, build_008, build_009, build_010,
    build_011, build_012, build_013, build_014, build_015,
)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="生成 L1 任务包 002-015")
    ap.add_argument("--root", default=".", help="仓库根目录")
    args = ap.parse_args(argv)
    root = Path(args.root).resolve()

    print(f"生成到 {root}/tasks")
    for fn in BUILDERS:
        fn(root)
        print(f"  ok  {fn.__name__.replace('build_', 'L1_..._')}")
    print("完成。下一步：python -m sciflow.calibrate --tasks tasks/ -v")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
