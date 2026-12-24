"""rubric 质量门禁。

对每个任务的 samples/{correct,partial,wrong} 跑终态检查，
核对判出的档位是否与目录名一致。

判错 = rubric 有问题，不是样本有问题。

用法：
    python -m sciflow.calibrate --tasks tasks/
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import yaml

from .verify import judge, load_rubric, run_terminal_checks

EXPECTED = {
    "correct": "complete",
    "partial": "partial",
    "wrong": "failed",
}


def calibrate_task(task_dir: Path, verbose: bool = False) -> tuple[bool, list[str]]:
    """返回 (是否全部通过, 问题列表)。"""
    issues: list[str] = []
    task_yaml = task_dir / "task.yaml"
    if not task_yaml.exists():
        return False, [f"{task_dir.name}: 缺少 task.yaml"]

    task = yaml.safe_load(task_yaml.read_text(encoding="utf-8")) or {}
    rubric_name = (task.get("scoring") or {}).get("rubric", "rubric.yaml")
    rubric_path = task_dir / rubric_name
    if not rubric_path.exists():
        return False, [f"{task_dir.name}: 缺少 {rubric_name}"]
    rubric = load_rubric(rubric_path)

    samples_dir = task_dir / "samples"
    if not samples_dir.exists():
        return False, [f"{task_dir.name}: 缺少 samples/（无法校准）"]

    for sample_name, expected in EXPECTED.items():
        sample_dir = samples_dir / sample_name
        if not sample_dir.exists():
            issues.append(f"{task_dir.name}/{sample_name}: 样本目录缺失")
            continue
        items, _ = run_terminal_checks(sample_dir, rubric["items"])
        verdict, score = judge(items, rubric)
        if verdict != expected:
            detail = ", ".join(
                f"{i.id}={'P' if i.passed else 'F'}({i.score:.2f})" for i in items
            )
            issues.append(
                f"{task_dir.name}/{sample_name}: 期望 {expected}，实得 {verdict} "
                f"(score={score:.3f}) [{detail}]"
            )
        elif verbose:
            print(f"  ok  {task_dir.name}/{sample_name} -> {verdict} ({score:.3f})")

    return not issues, issues


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="用三档样本反向验证 rubric")
    ap.add_argument("--tasks", default="tasks", help="任务根目录")
    ap.add_argument("-v", "--verbose", action="store_true")
    args = ap.parse_args(argv)

    root = Path(args.tasks)
    task_dirs = sorted(p for p in root.iterdir() if (p / "task.yaml").exists()) \
        if root.exists() else []

    if not task_dirs:
        print(f"未找到任务: {root}", file=sys.stderr)
        return 2

    failed = 0
    for td in task_dirs:
        ok, issues = calibrate_task(td, verbose=args.verbose)
        if ok:
            if args.verbose:
                print(f"PASS {td.name}")
        else:
            failed += 1
            print(f"FAIL {td.name}")
            for i in issues:
                print(f"     {i}")

    print(f"\n{len(task_dirs) - failed}/{len(task_dirs)} 任务校准通过")
    return 0 if failed == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
