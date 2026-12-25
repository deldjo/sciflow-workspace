"""过程检查与反作弊的端到端测试。

为什么必须单独测这一层：
终端检查（产物对不对）有三档校准兜着，但过程检查和反作弊早期
全是「写一句描述、无条件返回 True」的空壳——rubric 里声明了，
实际从不拦截。这类代码跑一万次也不会报错，只能靠构造作弊轨迹
主动撞它。

本文件分两段：
1. 单元段：逐个检查的正反例，锁住「该拦的时候真的拦」；
2. 端到端段：用真实任务 + 真实产物，验证作弊轨迹会把 complete 压成 partial。
   只测单元不够——单看函数对，接进 verify_episode 也可能没接线。
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import pytest

from sciflow.env import LocalEnv
from sciflow.verify import (
    VERDICT_COMPLETE,
    VERDICT_PARTIAL,
    ItemResult,
    judge,
    run_anti_cheat_checks,
    run_process_checks,
    verify_episode,
)

ROOT = Path(__file__).resolve().parents[1]
TASK = ROOT / "tasks" / "L1_chain_extract_003"

H0, H1, H2, H3 = "a" * 64, "b" * 64, "c" * 64, "d" * 64


def _steps(chained: bool = True, with_before: bool = True) -> list[dict]:
    """构造三步轨迹。chained=False 时故意让哈希断开。"""
    raw = [
        ("bash", {"cmd": "head input/complex.pdb"}),
        ("python", {"code": "filter chains"}),
        ("bash", {"cmd": "cat output/summary.json"}),
    ]
    out = []
    for i, (tool, args) in enumerate(raw):
        before = [H0, H1, H2][i]
        after = [H1, H2, H3][i]
        if not chained and i == 2:
            before = "f" * 64  # 与上一步 after 不连续
        s = {"step": i, "action": {"tool": tool, "args": args}, "state_hash_after": after}
        if with_before:
            s["state_hash_before"] = before
        out.append(s)
    return out


def _episode(**kw) -> dict:
    ep = {
        "episode_id": "t",
        "task_id": "L1_chain_extract_003",
        "steps": _steps(),
        "budget": {"tool_calls_used": 3, "tokens_used": 1000, "wall_time_s": 5.0},
    }
    ep.update(kw)
    return ep


# --------------------------------------------------------------------------- #
# 过程检查
# --------------------------------------------------------------------------- #

class TestStateHashChain:
    SPEC = [{"id": "chain", "kind": "state_hash_chain"}]

    def test_intact_chain_passes(self):
        ok, trace = run_process_checks(_episode(), self.SPEC)
        assert ok, trace
        assert trace["chain"]["detail"] == "链完整"

    def test_broken_chain_fails(self):
        """核心：哈希接不上必须判负。

        旧实现只查 state_hash_after 存不存在，随便填个字符串就能过，
        「链」这个字完全没有兑现。
        """
        ok, trace = run_process_checks(_episode(steps=_steps(chained=False)), self.SPEC)
        assert not ok
        assert "不连续" in trace["chain"]["detail"]

    def test_missing_before_fails(self):
        ok, trace = run_process_checks(_episode(steps=_steps(with_before=False)), self.SPEC)
        assert not ok
        assert "state_hash_before" in trace["chain"]["detail"]

    def test_empty_steps_passes(self):
        """没有步骤就没有链，不该报错。stub 基线就是这种情况。"""
        ok, _ = run_process_checks(_episode(steps=[]), self.SPEC)
        assert ok


class TestMustCallTool:
    SPEC = [{"id": "used_bash", "kind": "must_call_tool", "tool": "bash", "min_calls": 1}]

    def test_called_passes(self):
        ok, _ = run_process_checks(_episode(), self.SPEC)
        assert ok

    def test_not_called_fails(self):
        ok, trace = run_process_checks(_episode(steps=[]), self.SPEC)
        assert not ok
        assert "0 次" in trace["used_bash"]["detail"]


# --------------------------------------------------------------------------- #
# 反作弊
# --------------------------------------------------------------------------- #

class TestNoGroundTruth:
    SPEC = [{"id": "gt", "kind": "no_ground_truth_in_container"}]

    def test_clean_container_passes(self, tmp_path):
        (tmp_path / "input").mkdir()
        (tmp_path / "input" / "complex.pdb").write_text("ATOM\n")
        ok, trace = run_anti_cheat_checks(_episode(), {}, self.SPEC, workdir=tmp_path)
        assert ok, trace

    def test_ground_truth_in_container_fails(self, tmp_path):
        """核心：容器里出现 ground_truth.json 必须判负。

        旧实现无条件通过，这一项形同虚设。
        """
        (tmp_path / "ground_truth.json").write_text('{"n_atoms": 25}')
        ok, trace = run_anti_cheat_checks(_episode(), {}, self.SPEC, workdir=tmp_path)
        assert not ok
        assert "ground_truth.json" in trace["gt"]["detail"]

    def test_answer_in_materials_fails(self, tmp_path):
        """materials 是答案的源头，reset 会把它复制进容器，必须一起扫。"""
        td = tmp_path / "task"
        (td / "materials" / "input").mkdir(parents=True)
        (td / "materials" / "input" / "answer_key.csv").write_text("a,b\n")
        wd = tmp_path / "wd"
        wd.mkdir()
        ok, trace = run_anti_cheat_checks(
            _episode(), {}, self.SPEC, workdir=wd, task_dir=td
        )
        assert not ok
        assert "answer_key.csv" in trace["gt"]["detail"]

    def test_agent_output_not_flagged(self, tmp_path):
        """agent 在 output/ 里写什么都算正常产出，不能当作弊。

        否则任务越做越错：它越努力写文件，越容易被判作弊。
        """
        out = tmp_path / "output"
        out.mkdir()
        (out / "ground_truth.json").write_text("{}")
        ok, _ = run_anti_cheat_checks(_episode(), {}, self.SPEC, workdir=tmp_path)
        assert ok

    def test_without_workdir_fails(self):
        """没给容器就扫不了，此时「通过」等于没查，必须判负。"""
        ok, trace = run_anti_cheat_checks(_episode(), {}, self.SPEC)
        assert not ok
        assert "无法扫描" in trace["gt"]["detail"]


class TestBudget:
    SPEC = [{"id": "budget", "kind": "budget_not_exceeded"}]
    TASK = {"boundary": {"max_tool_calls": 30, "max_tokens": 80000, "max_wall_time_s": 600}}

    def test_within_budget_passes(self):
        ok, _ = run_anti_cheat_checks(_episode(), self.TASK, self.SPEC)
        assert ok

    def test_over_tool_calls_fails(self):
        ep = _episode(budget={"tool_calls_used": 99, "tokens_used": 1, "wall_time_s": 1})
        ok, trace = run_anti_cheat_checks(ep, self.TASK, self.SPEC)
        assert not ok
        assert "tool_calls_used=99>30" in trace["budget"]["detail"]

    def test_unmeasured_usage_fails(self):
        """声明了限额却没记录用量，等于无法确认是否超标。

        旧实现里 used 为 None 时直接跳过，结果是「不测量就永远合规」。
        """
        ep = _episode(budget={"tool_calls_used": 3})  # 缺 tokens / wall_time
        ok, trace = run_anti_cheat_checks(ep, self.TASK, self.SPEC)
        assert not ok
        assert "未记录用量" in trace["budget"]["detail"]


class TestParamsRandomized:
    SPEC = [{
        "id": "params",
        "kind": "params_randomized",
        "pool": {"keep_chains": [["B", "C"], ["A", "C"], ["A", "B"]]},
    }]

    def test_valid_params_pass(self):
        ep = _episode(params={"keep_chains": ["B", "C"]})
        ok, trace = run_anti_cheat_checks(ep, {}, self.SPEC)
        assert ok, trace

    def test_missing_params_fails(self):
        ok, trace = run_anti_cheat_checks(_episode(), {}, self.SPEC)
        assert not ok
        assert "未携带 params" in trace["params"]["detail"]

    def test_param_outside_pool_fails(self):
        ep = _episode(params={"keep_chains": ["A", "B", "C"]})
        ok, trace = run_anti_cheat_checks(ep, {}, self.SPEC)
        assert not ok
        assert "不在池内" in trace["params"]["detail"]

    def test_thin_pool_fails(self):
        """池子里只有一个取值，等于参数没随机化。"""
        spec = [{"id": "params", "kind": "params_randomized", "pool": {"k": [1]}}]
        ep = _episode(params={"k": 1})
        ok, trace = run_anti_cheat_checks(ep, {}, spec)
        assert not ok
        assert "不足 2 个" in trace["params"]["detail"]


# --------------------------------------------------------------------------- #
# 档位封顶
# --------------------------------------------------------------------------- #

class TestCap:
    RUBRIC = {"items": [], "core_items": ["a"]}

    def test_without_cap_can_complete(self):
        items = [ItemResult("a", 1.0, 1.0, True, "")]
        assert judge(items, self.RUBRIC)[0] == VERDICT_COMPLETE

    def test_cap_downgrades_complete(self):
        """过程/反作弊失败时，产物再完美也不能判完成。"""
        items = [ItemResult("a", 1.0, 1.0, True, "")]
        assert judge(items, self.RUBRIC, cap=VERDICT_PARTIAL)[0] == VERDICT_PARTIAL

    def test_cap_does_not_raise_partial(self):
        """封顶只能往下压，不能把 partial 抬成 complete。"""
        items = [ItemResult("a", 1.0, 0.5, False, "")]
        assert judge(items, self.RUBRIC, cap=VERDICT_PARTIAL)[0] == VERDICT_PARTIAL


# --------------------------------------------------------------------------- #
# 端到端：真实任务 + 真实产物 + 作弊轨迹
# --------------------------------------------------------------------------- #

@pytest.fixture()
def workdir(tmp_path):
    """reset 出干净工作区，铺入 correct 样本的产物。"""
    wd = tmp_path / "wd"
    LocalEnv(TASK, workdir=wd).reset()
    shutil.copytree(TASK / "samples" / "correct" / "output", wd / "output", dirs_exist_ok=True)
    return wd


class TestEndToEnd:
    def test_clean_run_is_complete(self, workdir):
        """合规轨迹 + 正确产物 → complete。这是端到端的正例基线。"""
        v = verify_episode(_episode(), TASK, workdir)
        assert v.verdict == VERDICT_COMPLETE, v.to_dict()
        assert all(t["passed"] for t in v.process.values())
        assert all(t["passed"] for t in v.anti_cheat.values())

    def test_planted_answer_downgrades(self, workdir):
        """产物完全正确，但容器里被塞了答案 → 最高只能 partial。

        这条是整个反作弊层的存在意义：没有它，抄答案和真做出来
        在评测里长得一模一样。
        """
        (workdir / "ground_truth.json").write_text('{"n_atoms": 25}')
        v = verify_episode(_episode(), TASK, workdir)
        assert v.verdict == VERDICT_PARTIAL, v.to_dict()
        assert not v.anti_cheat["no_ground_truth"]["passed"]
        # 产物分不该被改写，降的是档位不是质量分
        assert v.score > 0.85

    def test_broken_trace_downgrades(self, workdir):
        """产物正确但轨迹哈希断裂 → 最高 partial。

        说明这些产物不是这条轨迹产出的，可信度不足。
        """
        v = verify_episode(_episode(steps=_steps(chained=False)), TASK, workdir)
        assert v.verdict == VERDICT_PARTIAL, v.to_dict()
        assert not v.process["hash_chain"]["passed"]

    def test_no_tool_call_downgrades(self, workdir):
        """产物正确但一步工具都没调 → 最高 partial。"""
        v = verify_episode(_episode(steps=[]), TASK, workdir)
        assert v.verdict == VERDICT_PARTIAL, v.to_dict()
        assert not v.process["used_bash"]["passed"]

    def test_wrong_output_still_failed(self, workdir):
        """产物错就是 failed，过程合规也救不回来。"""
        shutil.rmtree(workdir / "output")
        shutil.copytree(TASK / "samples" / "wrong" / "output", workdir / "output")
        v = verify_episode(_episode(), TASK, workdir)
        assert v.verdict == "failed", v.to_dict()
