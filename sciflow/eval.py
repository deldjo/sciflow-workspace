"""基线评测入口。

当前实现 stub 策略：reset 后不执行任何动作，直接验证。
用途是打通"任务 → 执行 → 验证 → 导出"全链路，并作为通过率的下界。
真实模型基线通过 --model 接入（待实现）。

用法：
    python -m sciflow.eval --tasks tasks/ --model stub --out export/out
"""

from __future__ import annotations

import argparse
import json
import time
import uuid
from pathlib import Path

import yaml

from .env import LocalEnv
from .export import to_benchmark, to_rl, to_sft, write_json, write_jsonl
from .verify import verify_episode


def run_stub(task_dir: Path, workdir: Path) -> dict:
    """空策略：只 reset，不做任何动作。"""
    env = LocalEnv(task_dir, workdir=workdir)
    state = env.reset()
    return {
        "episode_id": str(uuid.uuid4()),
        "task_id": env.task.task_id,
        "task_version": env.task.version,
        "env_version": env.task.environment.get("image", "local"),
        "model": {"name": "stub", "version": "0.0.0"},
        "system_prompt": "你是科研计算助手，按任务要求完成工作。",
        "task_prompt": env.task.title or env.task.task_id,
        "initial_state_hash": state.fingerprint,
        "steps": [],
        "outcome": {},
        "budget": {"tool_calls_used": 0, "tokens_used": 0, "wall_time_s": 0},
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="基线评测")
    ap.add_argument("--tasks", default="tasks")
    ap.add_argument("--model", default="stub")
    ap.add_argument("--out", default="export/out")
    args = ap.parse_args(argv)

    if args.model != "stub":
        print(f"模型 {args.model} 尚未接入；当前仅支持 stub。")
        return 2

    root, out = Path(args.tasks), Path(args.out)
    task_dirs = sorted(p for p in root.iterdir() if (p / "task.yaml").exists())
    if not task_dirs:
        print(f"未找到任务: {root}")
        return 2

    episodes: list[dict] = []
    for td in task_dirs:
        t0 = time.time()
        ep = run_stub(td, out / "workdir" / td.name)
        # 先落执行耗时再验证：反作弊的 budget_not_exceeded 要读 wall_time_s，
        # 若在验证之后才写，它永远看到初始值 0，等于没查。
        ep["budget"]["wall_time_s"] = round(time.time() - t0, 3)
        verdict = verify_episode(ep, td, out / "workdir" / td.name)
        ep["outcome"] = verdict.to_dict()
        episodes.append(ep)
        print(f"{td.name:<28} {verdict.verdict:<8} score={verdict.score:.3f}")

    bench = to_benchmark(episodes)
    write_json(bench, out / "benchmark.json")
    write_jsonl([to_sft(e) for e in episodes], out / "sft.jsonl")
    write_jsonl([to_rl(e) for e in episodes], out / "rl.jsonl")
    write_json(episodes, out / "episodes.json")

    # 用 Path 拼接而非手写斜杠：Windows 下 out 是 export\\out，
    # 手拼会得到 export\\out/benchmark.json 这种混用分隔符的路径。
    print(f"\n导出目录：{out}")
    for name in ("benchmark.json", "sft.jsonl", "rl.jsonl", "episodes.json"):
        print(f"  {out / name}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
