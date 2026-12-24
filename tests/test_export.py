"""导出格式测试：三种格式都必须能被下游直接消费。"""

import json

from sciflow.export import to_benchmark, to_rl, to_sft

EPISODE = {
    "episode_id": "ep-1",
    "task_id": "L1_pdb_download_001",
    "task_version": "0.1.0",
    "env_version": "sciflow/base:0.1.0",
    "model": {"name": "qwen3.5-32b", "version": "2026-12"},
    "system_prompt": "你是科研计算助手",
    "task_prompt": "下载 7XYZ 并写报告",
    "initial_state_hash": "sha256:abc",
    "steps": [
        {
            "step": 1,
            "observation": {"cwd": "/workspace"},
            "action": {"type": "tool_call", "tool": "bash",
                       "input": {"command": "wget -q https://files.rcsb.org/download/7XYZ.pdb"}},
            "result": {"exit_code": 0, "stdout": "", "stderr": "", "duration_ms": 842},
            "state_hash_after": "sha256:s1",
        },
        {
            "step": 2,
            "observation": {"cwd": "/workspace"},
            "action": {"type": "tool_call", "tool": "bash",
                       "input": {"command": "python -c 'import json;...'"}},
            "result": {"exit_code": 0, "stdout": "ok", "stderr": "", "duration_ms": 120},
            "state_hash_after": "sha256:s2",
        },
    ],
    "outcome": {
        "verdict": "partial",
        "score": 0.68,
        "items": {"structure_downloaded": 1.0, "report_fields": 0.5},
    },
    "budget": {"tool_calls_used": 2, "tokens_used": 1200, "wall_time_s": 30},
}


def test_sft_has_tool_calls_and_tool_messages():
    out = to_sft(EPISODE)
    msgs = out["messages"]
    assert msgs[0]["role"] == "system"
    assert msgs[1]["role"] == "user"
    assistant = [m for m in msgs if m["role"] == "assistant"]
    tool = [m for m in msgs if m["role"] == "tool"]
    assert len(assistant) == 2 and len(tool) == 2
    call = assistant[0]["tool_calls"][0]
    assert call["function"]["name"] == "bash"
    assert json.loads(call["function"]["arguments"])["command"].startswith("wget")
    assert tool[0]["tool_call_id"] == call["id"]
    assert out["metadata"]["verdict"] == "partial"


def test_rl_has_reward_and_serialized_trajectory():
    out = to_rl(EPISODE)
    assert out["reward"] == 0.68
    assert out["verdict"] == "partial"
    traj = json.loads(out["response"])
    assert len(traj) == 2
    assert traj[0]["state_hash_after"] == "sha256:s1"
    assert out["extra_info"]["initial_state_hash"] == "sha256:abc"


def test_benchmark_aggregates_by_model():
    ep2 = json.loads(json.dumps(EPISODE))
    ep2["episode_id"] = "ep-2"
    ep2["outcome"] = {"verdict": "complete", "score": 0.95, "items": {}}
    out = to_benchmark([EPISODE, ep2])
    assert out["n_episodes"] == 2
    row = out["models"][0]
    assert row["model"] == "qwen3.5-32b"
    assert row["complete"] == 1 and row["partial"] == 1 and row["failed"] == 0
    assert row["avg_score"] == pytest_approx(0.815)


def pytest_approx(v, tol=1e-3):
    class _A:
        def __eq__(self, other):
            return abs(other - v) < tol
    return _A()
