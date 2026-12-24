"""reset 确定性测试 —— 框架的硬门禁。

同一任务 reset 任意多次，初始状态指纹必须完全一致。
这是 RL 训练的硬前提：如果初始状态会漂移，同一策略的回报就不可比。
"""

from pathlib import Path

import pytest

from sciflow.env import LocalEnv, hash_filetree, hash_env, hash_packages, normalize_mtime

TASK = "tasks/L1_pdb_download_001"


def test_reset_ten_times_same_fingerprint(tmp_path):
    """核心不变量：reset 十次，指纹完全一致。"""
    env = LocalEnv(TASK, workdir=tmp_path / "wd")
    fingerprints = [env.reset().fingerprint for _ in range(10)]
    unique = set(fingerprints)
    assert len(unique) == 1, (
        f"reset 不确定：10 次出现 {len(unique)} 种指纹\n"
        + "\n".join(sorted(unique))
    )


def test_fingerprint_detects_mutation(tmp_path):
    """反向验证：改一个字节，指纹必须变。

    没有这条，上面的测试可能因为指纹恒定而假通过。
    """
    env = LocalEnv(TASK, workdir=tmp_path / "wd")
    state = env.reset()
    before = state.fingerprint

    target = Path(state.workdir) / "input" / "target.txt"
    target.write_text("9ABC\n", encoding="utf-8")

    after = env.state().fingerprint
    assert before != after, "内容变了但指纹没变 —— 指纹实现失效"


def test_fingerprint_detects_added_file(tmp_path):
    """新增文件也必须改变指纹。"""
    env = LocalEnv(TASK, workdir=tmp_path / "wd")
    state = env.reset()
    before = state.fingerprint

    (Path(state.workdir) / "output" / "extra.txt").write_text("x", encoding="utf-8")

    assert env.state().fingerprint != before, "新增文件未反映在指纹中"


def test_reset_clears_previous_output(tmp_path):
    """reset 必须清除上一轮产物，不能残留。"""
    env = LocalEnv(TASK, workdir=tmp_path / "wd")
    state = env.reset()
    dirty = Path(state.workdir) / "output" / "dirty.txt"
    dirty.write_text("leftover", encoding="utf-8")
    assert dirty.exists()

    env.reset()
    assert not dirty.exists(), "reset 未清除上一轮产物"


def test_fingerprint_parts_are_stable(tmp_path):
    """三个分量各自稳定。"""
    env = LocalEnv(TASK, workdir=tmp_path / "wd")
    a = env.reset()
    b = env.reset()
    assert a.parts == b.parts


def test_hash_filetree_ignores_mtime(tmp_path):
    """文件树 hash 不应受 mtime 影响（否则每次 reset 都会变）。"""
    d = tmp_path / "tree"
    d.mkdir()
    (d / "a.txt").write_text("hello", encoding="utf-8")

    h1 = hash_filetree(d)
    normalize_mtime(d)
    h2 = hash_filetree(d)
    assert h1 == h2


def test_hash_filetree_ignores_absolute_path(tmp_path):
    """同样的相对结构，放在不同绝对路径下，hash 必须相同。"""
    for name in ("p1", "p2"):
        d = tmp_path / name
        d.mkdir()
        (d / "x.txt").write_text("same", encoding="utf-8")
    assert hash_filetree(tmp_path / "p1") == hash_filetree(tmp_path / "p2")


def test_hash_env_is_whitelist(tmp_path):
    """环境变量 hash 只覆盖白名单，不受无关变量影响。"""
    import os
    before = hash_env()
    os.environ["SCIFLOW_NOISE_VAR"] = "should-not-matter"
    try:
        assert hash_env() == before
    finally:
        del os.environ["SCIFLOW_NOISE_VAR"]


def test_hash_packages_returns_digest():
    digest = hash_packages()
    assert len(digest) == 64 and digest == hash_packages()
