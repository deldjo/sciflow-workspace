"""科学计算专用声明式 check。

与 verify.py 里的通用文件 check 分工：
- verify.py   管「文件在不在、多大、sha256」这类与领域无关的判据；
- 本模块      管「PDB 链、FASTA 记录、CSV 表头、数值区间」这类科研数据判据。

新增 check 只需在这里写函数并登记进 SCIENCE_CHECKS，
verify.py 末尾会把它们并入 CHECK_REGISTRY，核心逻辑不动。

签名统一为 (workdir: Path, args: dict) -> (passed, evidence, score)。
score 允许 0~1 连续值，这样「部分完成」有自然度量，而不是二值翻转。
"""
from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

# --------------------------------------------------------------------------- #
# 内部工具
# --------------------------------------------------------------------------- #


def _json_arg(wd: Path, args: dict) -> tuple[Any, str | None]:
    p = wd / args["path"]
    if not p.is_file():
        return None, f"{args['path']} 缺失"
    try:
        return json.loads(p.read_text(encoding="utf-8")), None
    except (json.JSONDecodeError, OSError) as e:
        return None, f"{args['path']} 无法解析: {e}"


def _get_field(data: Any, dotted: str) -> tuple[bool, Any]:
    cur = data
    for part in dotted.split("."):
        if not isinstance(cur, dict) or part not in cur:
            return False, None
        cur = cur[part]
    return True, cur


def _pdb_atom_lines(p: Path) -> list[str]:
    try:
        text = p.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return []
    return [ln for ln in text.splitlines() if ln.startswith(("ATOM", "HETATM"))]


# --------------------------------------------------------------------------- #
# JSON 产物判据
# --------------------------------------------------------------------------- #


def _c_json_field_equals(wd: Path, args: dict) -> tuple[bool, str, float]:
    """字段精确匹配。布尔按类型严格判，数值允许 int/float 互通。

    用途：is_valid: false、chains: ["B","C"] 这类离散结论。
    为什么不用 json_field_gte：布尔和枚举没有大小关系，只有相等关系。
    """
    data, err = _json_arg(wd, args)
    if err:
        return False, err, 0.0
    fld = args["field"]
    expect = args["value"]
    found, cur = _get_field(data, fld)
    if not found:
        return False, f"字段 {fld} 不存在", 0.0
    if isinstance(expect, bool):
        # True == 1 在 Python 里成立，必须显式排掉，否则 1 会被当成 true
        ok = isinstance(cur, bool) and cur is expect
    elif isinstance(expect, (int, float)):
        ok = (
            isinstance(cur, (int, float))
            and not isinstance(cur, bool)
            and float(cur) == float(expect)
        )
    else:
        ok = cur == expect
    return ok, f"{fld}={cur!r}（期望 {expect!r}）", 1.0 if ok else 0.0


def _c_json_field_in_range(wd: Path, args: dict) -> tuple[bool, str, float]:
    """数值闭区间判定。

    为什么需要单独的区间 check，而不是 gte + lte 两条夹逼：
    夹逼时 actual=0 会通过 lte 拿满分、只在 gte 上丢分，
    结果「压根没算、直接填 0」被判成 partial。区间 check 按偏离距离给分，
    0 值拿不到分，能正确落到 failed。
    """
    data, err = _json_arg(wd, args)
    if err:
        return False, err, 0.0
    fld = args["field"]
    lo, hi = float(args["lo"]), float(args["hi"])
    found, cur = _get_field(data, fld)
    if not found:
        return False, f"字段 {fld} 不存在", 0.0
    try:
        actual = float(cur)
    except (TypeError, ValueError):
        return False, f"字段 {fld} 非数值: {cur!r}", 0.0
    if lo <= actual <= hi:
        return True, f"{fld}={actual:.4f}（区间 [{lo}, {hi}]）", 1.0
    dist = (lo - actual) if actual < lo else (actual - hi)
    ref = max(abs(lo), abs(hi), 1e-9)
    score = max(0.0, 1.0 - dist / ref)
    return False, f"{fld}={actual:.4f} 越界（区间 [{lo}, {hi}]，偏离 {dist:.4f}）", score


def _c_json_array_len_gte(wd: Path, args: dict) -> tuple[bool, str, float]:
    """数组长度下限。

    用途：缺陷清单至少报出 N 条、候选列表至少 N 个。
    连续分 = min(1, 实际/阈值)，报 3 条而要求 5 条得 0.6，
    天然落在 partial 区间，不会被判成 failed 也不会被判成 complete。
    """
    data, err = _json_arg(wd, args)
    if err:
        return False, err, 0.0
    fld = args["field"]
    need = int(args["n"])
    found, cur = _get_field(data, fld)
    if not found:
        return False, f"字段 {fld} 不存在", 0.0
    if not isinstance(cur, list):
        return False, f"字段 {fld} 不是数组（{type(cur).__name__}）", 0.0
    n = len(cur)
    return n >= need, f"长度 {n}（阈值 ≥{need}）", min(1.0, n / need) if need else 1.0


# --------------------------------------------------------------------------- #
# PDB 结构判据
# --------------------------------------------------------------------------- #


def _c_pdb_atom_count_lte(wd: Path, args: dict) -> tuple[bool, str, float]:
    """原子数上限。与 pdb_atom_count_gte 配合形成夹逼区间。

    为什么需要上限：只查下限时，「把整份复合物原样复制」也能通过。
    加上限才能确认是「精确提取」而不是「整份复制」。
    """
    p = wd / args["path"]
    n = int(args["n"])
    if not p.is_file():
        return False, f"{args['path']} 缺失", 0.0
    actual = len(_pdb_atom_lines(p))
    ok = actual <= n
    if ok:
        return True, f"原子数 {actual}（上限 {n}）", 1.0
    # 超上限按平方衰减：多出来的原子说明过滤逻辑没生效，扣分要比线性更陡
    return False, f"原子数 {actual} 超上限 {n}", (n / actual) ** 2 if actual else 0.0


def _c_pdb_chain_ids_equal(wd: Path, args: dict) -> tuple[bool, str, float]:
    """PDB 链 ID 集合精确匹配。

    用途：提取指定链。用集合比较而不是字符串包含，
    避免「A」误匹配「AA」这类子串问题。
    连续分用 Jaccard：多留一条链得 2/3，不会被直接判 0。
    """
    p = wd / args["path"]
    expect = sorted({str(c) for c in args["chains"]})
    if not p.is_file():
        return False, f"{args['path']} 缺失", 0.0
    ids = set()
    for ln in _pdb_atom_lines(p):
        if len(ln) >= 22:
            ids.add(ln[21])
    actual = sorted(ids)
    ok = actual == expect
    a_set, e_set = set(actual), set(expect)
    if ok:
        score = 1.0
    elif a_set - e_set:
        # 多留了链：说明过滤根本没做，不是精度问题，不给分。
        # 早先用 Jaccard 时「整份复制」能拿 2/3，把 failed 抬成了 partial。
        score = 0.0
    else:
        # 只漏了链：按覆盖比例给分，漏一半得一半
        score = len(a_set) / len(e_set) if e_set else 0.0
    return ok, f"链 {actual}（期望 {expect}）", score


# --------------------------------------------------------------------------- #
# 序列 / 表格判据
# --------------------------------------------------------------------------- #


def _c_fasta_n_records(wd: Path, args: dict) -> tuple[bool, str, float]:
    """FASTA 记录数精确匹配。

    用途：每链一条序列，三链就该三条。用精确相等而不是下限，
    因为多出来的记录同样说明提取逻辑有误。
    """
    p = wd / args["path"]
    need = int(args["n"])
    if not p.is_file():
        return False, f"{args['path']} 缺失", 0.0
    text = p.read_text(encoding="utf-8", errors="replace")
    n = sum(1 for ln in text.splitlines() if ln.startswith(">"))
    ok = n == need
    if ok:
        return True, f"记录数 {n}", 1.0
    score = max(0.0, 1 - abs(n - need) / need) if need else 0.0
    return False, f"记录数 {n}（期望 {need}）", score


def _c_csv_has_columns(wd: Path, args: dict) -> tuple[bool, str, float]:
    """CSV 表头包含指定列，不要求顺序。

    用途：L2 表格类任务的产物验收。
    只查列名不查数据，把「结构对不对」和「数值对不对」拆成两个判据，
    这样产物能落到正确的档位。
    """
    p = wd / args["path"]
    cols = list(args["columns"])
    if not p.is_file():
        return False, f"{args['path']} 缺失", 0.0
    try:
        with p.open(newline="", encoding="utf-8", errors="replace") as f:
            header = next(csv.reader(f), [])
    except OSError as e:
        return False, f"{args['path']} 读取失败: {e}", 0.0
    header = [h.strip() for h in header]
    missing = [c for c in cols if c not in header]
    score = (len(cols) - len(missing)) / len(cols) if cols else 1.0
    if missing:
        return False, f"缺失列 {missing}（实际表头 {header}）", score
    return True, f"列齐全 {header}", score


def _c_file_parses_as(wd: Path, args: dict) -> tuple[bool, str, float]:
    """格式合法性。支持 json / csv / fasta / pdb。

    与内容判据分开：先确认「能不能被解析」，再确认「内容对不对」。
    这样「格式写错」和「数值算错」能被区分到不同档位，
    也是官方「允许合理替代解法」的前提——只管格式，不管用什么工具产出。
    """
    p = wd / args["path"]
    fmt = str(args["format"]).lower()
    if not p.is_file():
        return False, f"{args['path']} 缺失", 0.0
    try:
        text = p.read_text(encoding="utf-8", errors="replace")
    except OSError as e:
        return False, f"读取失败: {e}", 0.0

    if fmt == "json":
        try:
            json.loads(text)
        except json.JSONDecodeError as e:
            return False, f"JSON 非法: {e}", 0.0
        return True, "JSON 可解析", 1.0

    if fmt == "fasta":
        lines = [ln for ln in text.splitlines() if ln.strip()]
        if not lines or not lines[0].startswith(">"):
            return False, "首行不是 > 头", 0.0
        return True, f"FASTA 可解析（{sum(1 for ln in lines if ln.startswith('>'))} 条）", 1.0

    if fmt == "pdb":
        atoms = _pdb_atom_lines(p)
        short = [ln for ln in atoms if len(ln) < 54]
        if not atoms:
            return False, "无 ATOM/HETATM 记录", 0.0
        if short:
            return False, f"{len(short)} 行坐标列不完整（<54 列）", 0.0
        return True, f"PDB 可解析（{len(atoms)} 个原子）", 1.0

    if fmt == "csv":
        rows = list(csv.reader(text.splitlines()))
        if not rows:
            return False, "空文件", 0.0
        width = len(rows[0])
        ragged = [i for i, r in enumerate(rows) if r and len(r) != width]
        if ragged:
            return False, f"{len(ragged)} 行列数与表头不一致（首个在第 {ragged[0]} 行）", 0.0
        return True, f"CSV 可解析（{len(rows)} 行 × {width} 列）", 1.0

    return False, f"未知格式 {fmt}", 0.0


# --------------------------------------------------------------------------- #
# 注册表
# --------------------------------------------------------------------------- #

SCIENCE_CHECKS = {
    "json_field_equals": _c_json_field_equals,
    "json_field_in_range": _c_json_field_in_range,
    "json_array_len_gte": _c_json_array_len_gte,
    "pdb_atom_count_lte": _c_pdb_atom_count_lte,
    "pdb_chain_ids_equal": _c_pdb_chain_ids_equal,
    "fasta_n_records": _c_fasta_n_records,
    "csv_has_columns": _c_csv_has_columns,
    "file_parses_as": _c_file_parses_as,
}
