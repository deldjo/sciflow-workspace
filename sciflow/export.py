"""导出：同一批轨迹导出成三种下游格式。

  SFT       —— ms-swift 兼容的 messages + tool_calls
  RL        —— verl 兼容的 prompt / response / reward
  Benchmark —— 冻结版本的任务 + 结果表 + 一键评测脚本
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Iterable


def _action_to_tool_call(step: dict) -> dict | None:
    action = step.get("action") or {}
    if action.get("type") not in (None, "tool_call"):
        return None
    tool = action.get("tool")
    if not tool:
        return None
    return {
        "id": f"call_{step.get('step')}",
        "type": "function",
        "function": {
            "name": tool,
            "arguments": json.dumps(action.get("input") or {}, ensure_ascii=False),
        },
    }


def _observation_text(step: dict) -> str:
    res = step.get("result") or {}
    parts = []
    if res.get("stdout"):
        parts.append(res["stdout"])
    if res.get("stderr"):
        parts.append(f"[stderr] {res['stderr']}")
    if res.get("exit_code") is not None:
        parts.append(f"[exit_code] {res['exit_code']}")
    return "\n".join(parts).strip() or "<no output>"


def to_sft(episode: dict) -> dict:
    """ms-swift SFT 格式：system / user / assistant(tool_calls) / tool 交替。"""
    messages: list[dict[str, Any]] = [
        {"role": "system", "content": episode.get("system_prompt", "")},
        {"role": "user", "content": episode.get("task_prompt", "")},
    ]
    for step in episode.get("steps") or []:
        call = _action_to_tool_call(step)
        if call:
            messages.append({"role": "assistant", "content": "", "tool_calls": [call]})
        else:
            messages.append({
                "role": "assistant",
                "content": json.dumps(step.get("action") or {}, ensure_ascii=False),
            })
        messages.append({
            "role": "tool",
            "tool_call_id": f"call_{step.get('step')}",
            "content": _observation_text(step),
        })
    return {
        "messages": messages,
        "metadata": {
            "episode_id": episode.get("episode_id"),
            "task_id": episode.get("task_id"),
            "verdict": (episode.get("outcome") or {}).get("verdict"),
            "score": (episode.get("outcome") or {}).get("score"),
        },
    }


def to_rl(episode: dict) -> dict:
    """verl 兼容：prompt / response / reward，轨迹序列化进 response 便于 reward_fn 复算。"""
    steps = episode.get("steps") or []
    trajectory = [
        {
            "step": s.get("step"),
            "action": s.get("action"),
            "observation": _observation_text(s),
            "state_hash_after": s.get("state_hash_after"),
        }
        for s in steps
    ]
    outcome = episode.get("outcome") or {}
    return {
        "task_id": episode.get("task_id"),
        "episode_id": episode.get("episode_id"),
        "prompt": episode.get("task_prompt", ""),
        "response": json.dumps(trajectory, ensure_ascii=False),
        "reward": float(outcome.get("score") or 0.0),
        "reward_components": (outcome.get("items") or {}),
        "verdict": outcome.get("verdict"),
        "extra_info": {
            "initial_state_hash": episode.get("initial_state_hash"),
            "task_version": episode.get("task_version"),
            "env_version": episode.get("env_version"),
            "budget": episode.get("budget"),
        },
    }


def to_benchmark(
    episodes: Iterable[dict],
    task_versions: dict[str, str] | None = None,
) -> dict:
    """Benchmark 结果表：按模型聚合，区分完成 / 部分完成 / 失败。"""
    task_versions = task_versions or {}
    table: dict[str, dict[str, Any]] = {}

    for ep in episodes:
        model = (ep.get("model") or {}).get("name", "unknown")
        row = table.setdefault(model, {
            "model": model,
            "version": (ep.get("model") or {}).get("version"),
            "complete": 0,
            "partial": 0,
            "failed": 0,
            "total": 0,
            "score_sum": 0.0,
            "tasks": [],
        })
        outcome = ep.get("outcome") or {}
        verdict = outcome.get("verdict", "failed")
        row[verdict] = row.get(verdict, 0) + 1
        row["total"] += 1
        row["score_sum"] += float(outcome.get("score") or 0.0)
        row["tasks"].append({
            "task_id": ep.get("task_id"),
            "task_version": task_versions.get(ep.get("task_id"), ep.get("task_version")),
            "verdict": verdict,
            "score": outcome.get("score"),
        })

    for row in table.values():
        n = row["total"] or 1
        row["avg_score"] = round(row["score_sum"] / n, 4)
        row["pass_rate"] = round(row["complete"] / n, 4)
        row.pop("score_sum")

    return {
        "generated_by": "sciflow-workspace",
        "n_models": len(table),
        "n_episodes": sum(r["total"] for r in table.values()),
        "models": sorted(table.values(), key=lambda r: -r["avg_score"]),
    }


# 导出文件统一用 \n 换行。
# 不指定 newline 时 Windows 会把 \n 转成 \r\n，同一份训练数据在两端导出的
# sha256 就不同——数据集校验和、断点续传、增量 diff 全部对不上。
# 材料生成踩过同一个坑（见 tools/bootstrap_l1_tasks.py 的 _w），这里一并堵住。
NEWLINE = "\n"


def write_json(obj: Any, path: str | Path) -> Path:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(
        json.dumps(obj, ensure_ascii=False, indent=2),
        encoding="utf-8",
        newline=NEWLINE,
    )
    return p


def write_jsonl(objs: Iterable[Any], path: str | Path) -> Path:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("w", encoding="utf-8", newline=NEWLINE) as f:
        for o in objs:
            f.write(json.dumps(o, ensure_ascii=False) + "\n")
    return p
