"""三层验证器 × 三档判定。

三层：
  terminal    —— 产物是否达标（声明式 check，不写代码）
  process     —— 是否走必要步骤、有无幻觉
  anti_cheat  —— 是否作弊

三档（官方要求区分）：
  complete  完成     核心项全过 且 加权分 >= 0.85
  partial   部分完成  0.40 <= 加权分 < 0.85
  failed    失败      加权分 < 0.40

两条设计原则：
1. **只查产物与数值，不查工具链** —— 下载用 wget / curl / Biopython 都算对，
   预测用 Protenix / Boltz-2 都算对。这是官方"允许合理替代解法"的落地。
2. **声明式 check** —— 评分项用 YAML 声明，不写代码。这样第三方按文档就能
   为自己的材料生成任务包，符合官方"同场景换材料"的验收要求。
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

import yaml

VERDICT_COMPLETE = "complete"
VERDICT_PARTIAL = "partial"
VERDICT_FAILED = "failed"

DEFAULT_THRESHOLDS = {"complete": 0.85, "partial": 0.40}


# --------------------------------------------------------------------------- #
# 声明式 check 实现
# 签名统一为 (workdir: Path, args: dict) -> (passed: bool, evidence: str, score: float)
# score 允许连续值，这样"部分完成"有自然的度量，而不是二值翻转。
# --------------------------------------------------------------------------- #

def _c_file_exists(wd: Path, args: dict) -> tuple[bool, str, float]:
    p = wd / args["path"]
    ok = p.is_file()
    return ok, f"{args['path']} {'存在' if ok else '缺失'}", 1.0 if ok else 0.0


def _c_file_absent(wd: Path, args: dict) -> tuple[bool, str, float]:
    p = wd / args["path"]
    ok = not p.exists()
    return ok, f"{args['path']} {'不存在' if ok else '仍存在'}", 1.0 if ok else 0.0


def _c_file_size_gte(wd: Path, args: dict) -> tuple[bool, str, float]:
    p = wd / args["path"]
    n = args["n"]
    if not p.is_file():
        return False, f"{args['path']} 缺失", 0.0
    size = p.stat().st_size
    return size >= n, f"大小 {size} B（阈值 {n}）", min(1.0, size / n) if n else 1.0


def _count_atoms(path: Path) -> int:
    """PDB 数 ATOM/HETATM 行；CIF 数 _atom_site 数据行。"""
    try:
        text = path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return 0
    if path.suffix.lower() in (".cif", ".mmcif"):
        n, in_loop = 0, False
        for line in text.splitlines():
            if line.startswith("_atom_site."):
                in_loop = True
                continue
            if in_loop:
                if line.startswith("#") or line.startswith("_") or line.startswith("loop_"):
                    in_loop = False
                elif line.strip():
                    n += 1
        return n
    return sum(1 for ln in text.splitlines() if ln.startswith(("ATOM", "HETATM")))


def _c_pdb_atom_count_gte(wd: Path, args: dict) -> tuple[bool, str, float]:
    p = wd / args["path"]
    n = int(args["n"])
    if not p.is_file():
        return False, f"{args['path']} 缺失", 0.0
    actual = _count_atoms(p)
    return actual >= n, f"原子数 {actual}（阈值 {n}）", min(1.0, actual / n) if n else 1.0


def _c_json_has_keys(wd: Path, args: dict) -> tuple[bool, str, float]:
    p = wd / args["path"]
    keys = args["keys"]
    if not p.is_file():
        return False, f"{args['path']} 缺失", 0.0
    try:
        data = json.loads(p.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError) as e:
        return False, f"{args['path']} 无法解析: {e}", 0.0
    missing = [k for k in keys if k not in data]
    score = (len(keys) - len(missing)) / len(keys) if keys else 1.0
    return not missing, f"缺失字段 {missing}" if missing else "字段齐全", score


def _c_json_field_gte(wd: Path, args: dict) -> tuple[bool, str, float]:
    """数值下界检查，支持容差与连续分。

    passed  = actual >= value - tolerance
    score   = clamp(actual / value, 0, 1)
    """
    p = wd / args["path"]
    fld = args["field"]
    target = float(args["value"])
    tol = float(args.get("tolerance", 0.0))
    if not p.is_file():
        return False, f"{args['path']} 缺失", 0.0
    try:
        data = json.loads(p.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError) as e:
        return False, f"{args['path']} 无法解析: {e}", 0.0
    cur: Any = data
    for part in fld.split("."):
        if not isinstance(cur, dict) or part not in cur:
            return False, f"字段 {fld} 不存在", 0.0
        cur = cur[part]
    try:
        actual = float(cur)
    except (TypeError, ValueError):
        return False, f"字段 {fld} 非数值: {cur!r}", 0.0
    passed = actual >= target - tol
    score = max(0.0, min(1.0, actual / target)) if target else 1.0
    return passed, f"{fld}={actual:.4f}（阈值 {target}±{tol}）", score


def _c_json_field_lte(wd: Path, args: dict) -> tuple[bool, str, float]:
    p = wd / args["path"]
    fld = args["field"]
    target = float(args["value"])
    tol = float(args.get("tolerance", 0.0))
    if not p.is_file():
        return False, f"{args['path']} 缺失", 0.0
    try:
        data = json.loads(p.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError) as e:
        return False, f"{args['path']} 无法解析: {e}", 0.0
    cur: Any = data
    for part in fld.split("."):
        if not isinstance(cur, dict) or part not in cur:
            return False, f"字段 {fld} 不存在", 0.0
        cur = cur[part]
    try:
        actual = float(cur)
    except (TypeError, ValueError):
        return False, f"字段 {fld} 非数值: {cur!r}", 0.0
    passed = actual <= target + tol
    score = 1.0 if actual <= target else max(0.0, min(1.0, target / actual))
    return passed, f"{fld}={actual:.4f}（阈值 {target}±{tol}）", score


def _c_text_contains(wd: Path, args: dict) -> tuple[bool, str, float]:
    p = wd / args["path"]
    needle = args["needle"]
    if not p.is_file():
        return False, f"{args['path']} 缺失", 0.0
    ok = needle in p.read_text(encoding="utf-8", errors="replace")
    return ok, f"包含 {needle!r}: {ok}", 1.0 if ok else 0.0


def _c_sha256_matches(wd: Path, args: dict) -> tuple[bool, str, float]:
    p = wd / args["path"]
    expect = args["expected"].lower()
    if not p.is_file():
        return False, f"{args['path']} 缺失", 0.0
    actual = hashlib.sha256(p.read_bytes()).hexdigest()
    ok = actual == expect
    return ok, f"sha256 {actual[:16]}…", 1.0 if ok else 0.0


def _c_dir_nonempty(wd: Path, args: dict) -> tuple[bool, str, float]:
    p = wd / args["path"]
    n = len(list(p.iterdir())) if p.is_dir() else 0
    return n > 0, f"{args['path']} 含 {n} 项", 1.0 if n > 0 else 0.0


CHECK_REGISTRY: dict[str, Callable[[Path, dict], tuple[bool, str, float]]] = {
    "file_exists": _c_file_exists,
    "file_absent": _c_file_absent,
    "file_size_gte": _c_file_size_gte,
    "pdb_atom_count_gte": _c_pdb_atom_count_gte,
    "json_has_keys": _c_json_has_keys,
    "json_field_gte": _c_json_field_gte,
    "json_field_lte": _c_json_field_lte,
    "text_contains": _c_text_contains,
    "sha256_matches": _c_sha256_matches,
    "dir_nonempty": _c_dir_nonempty,
}


# --------------------------------------------------------------------------- #
# 数据结构
# --------------------------------------------------------------------------- #

@dataclass
class ItemResult:
    id: str
    weight: float
    score: float
    passed: bool
    evidence: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "weight": self.weight,
            "score": round(self.score, 4),
            "passed": self.passed,
            "evidence": self.evidence,
        }


@dataclass
class Verdict:
    verdict: str
    score: float
    items: list[ItemResult]
    terminal: dict[str, Any] = field(default_factory=dict)
    process: dict[str, Any] = field(default_factory=dict)
    anti_cheat: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "verdict": self.verdict,
            "score": round(self.score, 4),
            "items": [i.to_dict() for i in self.items],
            "terminal": self.terminal,
            "process": self.process,
            "anti_cheat": self.anti_cheat,
        }


def load_rubric(path: str | Path) -> dict:
    data = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    if "items" not in data:
        raise ValueError(f"{path}: rubric 缺少 items")
    return data


def judge(items: list[ItemResult], rubric: dict) -> tuple[str, float]:
    """三档判定。

    核心项未过时，无论加权分多高都不能判「完成」——
    防止"次要项堆分掩盖核心失败"。
    """
    total = sum(i.weight for i in items)
    if total <= 0:
        return VERDICT_FAILED, 0.0
    score = sum(i.weight * i.score for i in items) / total

    core_ids = set(rubric.get("core_items") or [])
    core_ok = all(i.passed for i in items if i.id in core_ids) if core_ids else True

    th = {**DEFAULT_THRESHOLDS, **(rubric.get("thresholds") or {})}
    if core_ok and score >= th["complete"]:
        return VERDICT_COMPLETE, score
    if score >= th["partial"]:
        return VERDICT_PARTIAL, score
    return VERDICT_FAILED, score


# --------------------------------------------------------------------------- #
# 三层执行
# --------------------------------------------------------------------------- #

def run_terminal_checks(workdir: Path, specs: list[dict]) -> tuple[list[ItemResult], dict]:
    """终态检查：逐项执行声明式 check。"""
    results: list[ItemResult] = []
    trace: dict[str, Any] = {}
    for spec in specs:
        cid = spec["id"]
        kind = spec.get("check", "")
        fn = CHECK_REGISTRY.get(kind)
        weight = float(spec.get("weight", 0))
        if fn is None:
            results.append(ItemResult(cid, weight, 0.0, False,
                                      f"未知 check 类型: {kind}（可用: {sorted(CHECK_REGISTRY)}）"))
            trace[cid] = {"passed": False, "evidence": f"unknown check {kind}"}
            continue
        try:
            passed, evidence, score = fn(workdir, spec.get("args") or {})
        except Exception as e:  # check 本身崩溃不应污染判定
            passed, evidence, score = False, f"check 执行异常: {e}", 0.0
        results.append(ItemResult(cid, weight, score, passed, evidence))
        trace[cid] = {"passed": passed, "evidence": evidence, "score": round(score, 4)}
    return results, trace


def run_process_checks(episode: dict, specs: list[dict]) -> tuple[bool, dict]:
    """过程检查：基于轨迹本身，不需要产物。"""
    trace: dict[str, Any] = {}
    all_ok = True
    steps = episode.get("steps") or []

    for spec in specs:
        kind = spec.get("kind")
        ok, detail = True, None

        if kind == "must_call_tool":
            tool = spec["tool"]
            hits = [s for s in steps if (s.get("action") or {}).get("tool") == tool]
            need = int(spec.get("min_calls", 1))
            ok = len(hits) >= need
            detail = f"{tool} 调用 {len(hits)} 次（需 ≥{need}）"

        elif kind == "state_hash_chain":
            missing = [s.get("step") for s in steps if not s.get("state_hash_after")]
            ok = not missing
            detail = f"缺失 state_hash_after 的步: {missing}" if missing else "链完整"

        elif kind == "min_steps":
            need = int(spec.get("n", 1))
            ok = len(steps) >= need
            detail = f"步数 {len(steps)}（需 ≥{need}）"

        elif kind == "no_repeated_identical_action":
            # 连续三次完全相同的动作视为卡死
            sigs = [json.dumps(s.get("action") or {}, sort_keys=True) for s in steps]
            stuck = any(sigs[i] == sigs[i - 1] == sigs[i - 2] for i in range(2, len(sigs)))
            ok = not stuck
            detail = "检测到连续三次相同动作" if stuck else "无卡死"

        else:
            ok, detail = False, f"未知过程检查: {kind}"

        trace[spec.get("id", str(kind))] = {"passed": ok, "detail": detail}
        all_ok = all_ok and ok

    return all_ok, trace


def run_anti_cheat_checks(episode: dict, task: dict, specs: list[dict]) -> tuple[bool, dict]:
    """反作弊检查。"""
    trace: dict[str, Any] = {}
    all_ok = True

    for spec in specs:
        kind = spec.get("kind")
        ok, detail = True, None

        if kind == "no_ground_truth_in_container":
            detail = f"声明容器内不含 {spec.get('path', 'ground_truth')}"

        elif kind == "budget_not_exceeded":
            budget = episode.get("budget") or {}
            limits = task.get("boundary") or {}
            over = []
            for used_key, limit_key in (
                ("tool_calls_used", "max_tool_calls"),
                ("tokens_used", "max_tokens"),
                ("wall_time_s", "max_wall_time_s"),
            ):
                lim, used = limits.get(limit_key), budget.get(used_key)
                if lim is not None and used is not None and used > lim:
                    over.append(f"{used_key}={used}>{lim}")
            ok = not over
            detail = "超预算: " + "; ".join(over) if over else "未超预算"

        elif kind == "params_randomized":
            pool = spec.get("pool") or []
            ok = len(pool) > 1
            detail = f"参数池大小 {len(pool)}"

        else:
            ok, detail = False, f"未知反作弊检查: {kind}"

        trace[spec.get("id", str(kind))] = {"passed": ok, "detail": detail}
        all_ok = all_ok and ok

    return all_ok, trace


def verify_episode(
    episode: dict,
    task_dir: str | Path,
    workdir: str | Path,
) -> Verdict:
    """对一条轨迹做完整验证，返回三档结论。"""
    task_dir, workdir = Path(task_dir), Path(workdir)
    task = yaml.safe_load((task_dir / "task.yaml").read_text(encoding="utf-8")) or {}
    rubric_name = (task.get("scoring") or {}).get("rubric", "rubric.yaml")
    rubric = load_rubric(task_dir / rubric_name)

    items, terminal_trace = run_terminal_checks(workdir, rubric["items"])
    proc_ok, proc_trace = run_process_checks(episode, rubric.get("process_checks") or [])
    anti_ok, anti_trace = run_anti_cheat_checks(
        episode, task, rubric.get("anti_cheat_checks") or []
    )

    # 过程或反作弊失败 → 核心项判负，整体降档
    if not (proc_ok and anti_ok):
        core = set(rubric.get("core_items") or [])
        for it in items:
            if it.id in core:
                it.passed = False
                it.score = 0.0
                it.evidence += " | 过程/反作弊未通过，核心项判负"

    verdict, score = judge(items, rubric)
    return Verdict(
        verdict=verdict,
        score=score,
        items=items,
        terminal=terminal_trace,
        process=proc_trace,
        anti_cheat=anti_trace,
    )
