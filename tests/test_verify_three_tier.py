"""三档判定测试：完成 / 部分完成 / 失败 必须能被区分。

这是本项目的核心能力 —— 官方在 CAD 示例里点出"尺寸改对装配失效"，
就是在要求评分能识别"做了一半"。
"""

from pathlib import Path

import yaml

from sciflow.verify import (
    VERDICT_COMPLETE,
    VERDICT_FAILED,
    VERDICT_PARTIAL,
    ItemResult,
    judge,
    load_rubric,
    run_terminal_checks,
)

TASK = Path("tasks/L1_pdb_download_001")


def test_calibration_samples_hit_expected_tiers():
    """三个校准样本必须分别命中 complete / partial / failed。"""
    rubric = load_rubric(TASK / "rubric.yaml")
    expected = {
        "correct": VERDICT_COMPLETE,
        "partial": VERDICT_PARTIAL,
        "wrong": VERDICT_FAILED,
    }
    for name, want in expected.items():
        items, _ = run_terminal_checks(TASK / "samples" / name, rubric["items"])
        got, score = judge(items, rubric)
        assert got == want, f"{name} 期望 {want}，实得 {got}（score={score:.3f}）"


def test_partial_is_not_complete_when_core_fails():
    """核心项失败时，即使加权分很高也不能判完成。"""
    rubric = {
        "items": [],
        "core_items": ["core"],
        "thresholds": {"complete": 0.85, "partial": 0.40},
    }
    items = [
        ItemResult("core", weight=0.1, score=0.0, passed=False),
        ItemResult("a", weight=0.3, score=1.0, passed=True),
        ItemResult("b", weight=0.3, score=1.0, passed=True),
        ItemResult("c", weight=0.3, score=1.0, passed=True),
    ]
    verdict, score = judge(items, rubric)
    assert score >= 0.85, "构造应满足高分"
    assert verdict == VERDICT_PARTIAL, "核心项失败不能判完成"


def test_all_core_pass_and_high_score_is_complete():
    rubric = {"items": [], "core_items": ["core"],
              "thresholds": {"complete": 0.85, "partial": 0.40}}
    items = [
        ItemResult("core", weight=0.5, score=1.0, passed=True),
        ItemResult("x", weight=0.5, score=1.0, passed=True),
    ]
    verdict, score = judge(items, rubric)
    assert verdict == VERDICT_COMPLETE


def test_low_score_is_failed():
    rubric = {"items": [], "core_items": [], "thresholds": {}}
    items = [ItemResult("x", weight=1.0, score=0.1, passed=False)]
    verdict, _ = judge(items, rubric)
    assert verdict == VERDICT_FAILED


def test_unknown_check_does_not_crash():
    """rubric 写错 check 名时，应给出失败而非崩溃。"""
    items, trace = run_terminal_checks(
        TASK / "samples" / "correct",
        [{"id": "bad", "weight": 1.0, "check": "not_a_real_check", "args": {}}],
    )
    assert len(items) == 1
    assert items[0].passed is False
    assert "未知 check" in items[0].evidence
