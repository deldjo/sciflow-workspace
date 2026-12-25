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

BUILDERS = (build_002, build_003, build_004, build_005)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="生成 L1 任务包 002-005")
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
