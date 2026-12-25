"""科学计算 check 的单元测试。

为什么每个 check 都要正反例：
calibrate 只能证明「样本集整体判对」，证明不了单个 check 在边界值上的行为。
这里补的是边界——尤其「直接填 0」和「格式错但内容对」这两类，
它们正是三档判定最容易放水的地方，也都是实际校准跑出来的真实 bug。
"""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))

import bootstrap_l1_tasks as B  # noqa: E402

from sciflow.checks_science import SCIENCE_CHECKS  # noqa: E402
from sciflow.env import LocalEnv  # noqa: E402
from sciflow.verify import run_terminal_checks  # noqa: E402


def _w(tmp_path: Path, name: str, text: str) -> Path:
    p = tmp_path / name
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(text, encoding="utf-8")
    return p


def _wj(tmp_path: Path, name: str, obj) -> Path:
    return _w(tmp_path, name, json.dumps(obj))


# --------------------------------------------------------------------------- #
# json_field_equals
# --------------------------------------------------------------------------- #


class TestJsonFieldEquals:
    def test_bool_is_not_number(self, tmp_path):
        """JSON 里的 1 不能被当成 true。

        Python 里 True == 1 成立，不显式排掉布尔/数值混用会漏判。
        """
        _wj(tmp_path, "a.json", {"ok": 1})
        ok, _, score = SCIENCE_CHECKS["json_field_equals"](
            tmp_path, {"path": "a.json", "field": "ok", "value": True})
        assert not ok and score == 0.0

    def test_int_float_interchangeable(self, tmp_path):
        _wj(tmp_path, "a.json", {"n": 40})
        ok, _, _ = SCIENCE_CHECKS["json_field_equals"](
            tmp_path, {"path": "a.json", "field": "n", "value": 40.0})
        assert ok

    def test_nested_field(self, tmp_path):
        _wj(tmp_path, "a.json", {"stats": {"n": 3}})
        ok, _, _ = SCIENCE_CHECKS["json_field_equals"](
            tmp_path, {"path": "a.json", "field": "stats.n", "value": 3})
        assert ok

    def test_missing_field(self, tmp_path):
        _wj(tmp_path, "a.json", {"other": 1})
        ok, evidence, score = SCIENCE_CHECKS["json_field_equals"](
            tmp_path, {"path": "a.json", "field": "n", "value": 3})
        assert not ok and score == 0.0 and "不存在" in evidence


# --------------------------------------------------------------------------- #
# json_field_in_range
# --------------------------------------------------------------------------- #


class TestJsonFieldInRange:
    ARGS = {"path": "m.json", "field": "rmsd", "lo": 1.35, "hi": 1.45}

    def test_inside_range(self, tmp_path):
        _wj(tmp_path, "m.json", {"rmsd": 1.40})
        ok, _, score = SCIENCE_CHECKS["json_field_in_range"](tmp_path, self.ARGS)
        assert ok and score == 1.0

    def test_zero_gets_no_credit(self, tmp_path):
        """核心回归：直接填 0 必须拿不到分。

        用 gte + lte 夹逼时，0 会通过 lte 拿满分，
        结果「压根没算、填个 0 交差」被判成 partial。
        区间 check 按偏离距离给分，才能让它落到 failed。
        """
        _wj(tmp_path, "m.json", {"rmsd": 0.0})
        ok, _, score = SCIENCE_CHECKS["json_field_in_range"](tmp_path, self.ARGS)
        assert not ok
        assert score < 0.1, f"0 值拿到了 {score} 分，会污染三档判定"

    def test_far_too_high(self, tmp_path):
        _wj(tmp_path, "m.json", {"rmsd": 9.9})
        ok, _, score = SCIENCE_CHECKS["json_field_in_range"](tmp_path, self.ARGS)
        assert not ok and score == 0.0

    def test_non_numeric(self, tmp_path):
        _wj(tmp_path, "m.json", {"rmsd": "unknown"})
        ok, _, score = SCIENCE_CHECKS["json_field_in_range"](tmp_path, self.ARGS)
        assert not ok and score == 0.0


# --------------------------------------------------------------------------- #
# json_array_len_gte
# --------------------------------------------------------------------------- #


class TestJsonArrayLenGte:
    ARGS = {"path": "r.json", "field": "issues", "n": 5}

    def test_enough(self, tmp_path):
        _wj(tmp_path, "r.json", {"issues": list(range(5))})
        ok, _, score = SCIENCE_CHECKS["json_array_len_gte"](tmp_path, self.ARGS)
        assert ok and score == 1.0

    def test_partial_count_is_continuous(self, tmp_path):
        """报 3 条而要求 5 条得 0.6，天然落在 partial 区间。"""
        _wj(tmp_path, "r.json", {"issues": list(range(3))})
        ok, _, score = SCIENCE_CHECKS["json_array_len_gte"](tmp_path, self.ARGS)
        assert not ok
        assert 0.55 < score < 0.65

    def test_not_a_list(self, tmp_path):
        _wj(tmp_path, "r.json", {"issues": 3})
        ok, _, score = SCIENCE_CHECKS["json_array_len_gte"](tmp_path, self.ARGS)
        assert not ok and score == 0.0


# --------------------------------------------------------------------------- #
# PDB 判据
# --------------------------------------------------------------------------- #


class TestPdbChecks:
    def test_extra_chain_scores_zero(self, tmp_path):
        """核心回归：多留了链必须 0 分。

        早先用 Jaccard，「把整份复合物原样复制」能拿 2/3，
        把本该 failed 的答案抬成了 partial。
        """
        _w(tmp_path, "x.pdb", B.build_complex())
        ok, _, score = SCIENCE_CHECKS["pdb_chain_ids_equal"](
            tmp_path, {"path": "x.pdb", "chains": ["B", "C"]})
        assert not ok and score == 0.0

    def test_missing_chain_partial(self, tmp_path):
        """只漏了链时按覆盖比例给分，不能一棍子打死。"""
        _w(tmp_path, "x.pdb", B.extract_chains(B.build_complex(), ("B",)))
        ok, _, score = SCIENCE_CHECKS["pdb_chain_ids_equal"](
            tmp_path, {"path": "x.pdb", "chains": ["B", "C"]})
        assert not ok
        assert 0.4 < score < 0.6

    def test_exact_match(self, tmp_path):
        _w(tmp_path, "x.pdb", B.extract_chains(B.build_complex(), ("B", "C")))
        ok, _, score = SCIENCE_CHECKS["pdb_chain_ids_equal"](
            tmp_path, {"path": "x.pdb", "chains": ["B", "C"]})
        assert ok and score == 1.0

    def test_atom_count_upper_bound(self, tmp_path):
        _w(tmp_path, "x.pdb", B.build_complex())  # 45 原子
        bad, _, _ = SCIENCE_CHECKS["pdb_atom_count_lte"](tmp_path, {"path": "x.pdb", "n": 25})
        good, _, _ = SCIENCE_CHECKS["pdb_atom_count_lte"](tmp_path, {"path": "x.pdb", "n": 45})
        assert not bad and good


# --------------------------------------------------------------------------- #
# 格式判据
# --------------------------------------------------------------------------- #


class TestFileParsesAs:
    def test_json_written_as_fasta(self, tmp_path):
        """核心回归：格式错必须判错，哪怕内容里含正确序列。

        005 的 wrong 样本就是这种形态——把 FASTA 写成 JSON，
        序列串还在文件里，早先靠 text_contains 白拿了 0.4 分。
        """
        _w(tmp_path, "s.fasta", json.dumps({"A": "MKLVALLLGAGAAALLGAS"}))
        ok, _, score = SCIENCE_CHECKS["file_parses_as"](
            tmp_path, {"path": "s.fasta", "format": "fasta"})
        assert not ok and score == 0.0

    def test_fasta_ok(self, tmp_path):
        _w(tmp_path, "s.fasta", ">chain_A\nMKLV\n")
        ok, _, _ = SCIENCE_CHECKS["file_parses_as"](
            tmp_path, {"path": "s.fasta", "format": "fasta"})
        assert ok

    def test_pdb_short_coord_line(self, tmp_path):
        _w(tmp_path, "x.pdb", "ATOM      1  CA  ALA A   1      0.000\n")
        ok, _, _ = SCIENCE_CHECKS["file_parses_as"](
            tmp_path, {"path": "x.pdb", "format": "pdb"})
        assert not ok

    def test_csv_ragged_rows(self, tmp_path):
        _w(tmp_path, "t.csv", "a,b,c\n1,2\n")
        ok, _, _ = SCIENCE_CHECKS["file_parses_as"](
            tmp_path, {"path": "t.csv", "format": "csv"})
        assert not ok

    def test_json_ok(self, tmp_path):
        _w(tmp_path, "a.json", '{"k": 1}')
        ok, _, _ = SCIENCE_CHECKS["file_parses_as"](
            tmp_path, {"path": "a.json", "format": "json"})
        assert ok


# --------------------------------------------------------------------------- #
# gated_by
# --------------------------------------------------------------------------- #


class TestGatedBy:
    SPECS = [
        {"id": "fmt", "weight": 0.5, "check": "file_parses_as",
         "args": {"path": "s.fasta", "format": "fasta"}},
        {"id": "content", "weight": 0.5, "check": "text_contains",
         "args": {"path": "s.fasta", "needle": "MKLVALLLGAGAAALLGAS"},
         "gated_by": "fmt"},
    ]

    def test_gate_blocks_content_score(self, tmp_path):
        """门禁生效：前置格式判据不过时，内容判据直接 0 分。

        这条正是 005 wrong 从 0.55 掉到 0.15 的原因，必须锁死。
        """
        _w(tmp_path, "s.fasta", json.dumps({"A": "MKLVALLLGAGAAALLGAS"}))
        items, _ = run_terminal_checks(tmp_path, self.SPECS)
        by_id = {i.id: i for i in items}
        assert by_id["fmt"].passed is False
        assert by_id["content"].score == 0.0
        assert "前置判据" in by_id["content"].evidence

    def test_gate_opens_when_format_ok(self, tmp_path):
        _w(tmp_path, "s.fasta", ">chain_A\nMKLVALLLGAGAAALLGAS\n")
        items, _ = run_terminal_checks(tmp_path, self.SPECS)
        by_id = {i.id: i for i in items}
        assert by_id["fmt"].passed and by_id["content"].passed


# --------------------------------------------------------------------------- #
# 材料可复现性
# --------------------------------------------------------------------------- #


def _digests(root: Path) -> dict[str, str]:
    out = {}
    for p in sorted((root / "tasks").rglob("*")):
        if p.is_file():
            out[str(p.relative_to(root))] = hashlib.sha256(p.read_bytes()).hexdigest()
    return out


def _build_all(root: Path) -> None:
    # 遍历 BUILDERS 而不是逐个写死：新增任务包时这里自动覆盖，
    # 否则新任务永远进不了「仓库与生成器一致」这条校验，形同虚设。
    for fn in B.BUILDERS:
        fn(root)


class TestMaterialsReproducible:
    def test_bootstrap_is_deterministic(self, tmp_path):
        """材料生成必须逐字节可复现。

        这是「reset 十次指纹一致」在材料层面的前提：
        bootstrap 每次生成的 PDB 若不同，任务包本身就不可复现。
        """
        _build_all(tmp_path / "a")
        _build_all(tmp_path / "b")
        first, second = _digests(tmp_path / "a"), _digests(tmp_path / "b")
        assert first, "没有生成任何文件"
        assert first == second, "两次生成的文件内容不一致"

    def test_committed_tasks_match_generator(self, tmp_path):
        """仓库里的任务包必须与生成器输出一致，防止手工改动后忘了同步。"""
        _build_all(tmp_path)
        for rel, digest in _digests(tmp_path).items():
            committed = ROOT / rel
            assert committed.exists(), f"仓库缺少 {rel}，需要跑 bootstrap 并提交"
            assert hashlib.sha256(committed.read_bytes()).hexdigest() == digest, \
                f"{rel} 与生成器输出不一致"


# --------------------------------------------------------------------------- #
# 新任务的 reset 确定性
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize("task_id", [
    "L1_format_validate_002",
    "L1_chain_extract_003",
    "L1_metric_calc_004",
    "L1_sequence_extract_005",
])
def test_new_task_reset_is_stable(task_id, tmp_path):
    env = LocalEnv(ROOT / "tasks" / task_id, workdir=tmp_path / "wd")
    prints = {env.reset().fingerprint for _ in range(3)}
    assert len(prints) == 1, f"{task_id} reset 不确定：{len(prints)} 种指纹"


@pytest.mark.parametrize("task_id", [
    "L1_format_validate_002",
    "L1_chain_extract_003",
    "L1_metric_calc_004",
    "L1_sequence_extract_005",
])
def test_new_task_materials_land_in_input(task_id, tmp_path):
    """materials 必须落到 workdir/input，不能出现 input/input 双层。"""
    env = LocalEnv(ROOT / "tasks" / task_id, workdir=tmp_path / "wd")
    env.reset()
    wd = Path(env.workdir)
    assert (wd / "input").is_dir()
    assert not (wd / "input" / "input").exists()
    assert list((wd / "input").iterdir()), f"{task_id} 的 input 是空的"
