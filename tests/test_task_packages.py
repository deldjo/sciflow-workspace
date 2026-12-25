"""任务包契约测试。

为什么单独测这一层：
单个 check 的行为有 test_checks_science 兜着，验证流程有 test_process_anticheat 兜着，
但「任务包本身合不合规」没人管——task.yaml 写的路径对不对、准备脚本能不能跨平台、
deliverables 有没有落在 output/ 里。

这类问题的共同点是**不会让测试变红**：路径写错只是 check 恒 fail（看起来像 agent 没做对），
准备脚本平台不兼容只是刷条警告。等真实 agent 跑起来才发现，排查成本高得多。
所以把契约显式写成测试。

本文件直接来自一次真实踩坑：L1_pdb_download_001 原本带 setup.sh，
Windows 上每次 reset 都告警「跳过准备步骤」——而校准和 stub 评测照样全绿，
问题完全被掩盖。
"""

from __future__ import annotations

import warnings
from pathlib import Path

import pytest
import yaml

from sciflow.env import LocalEnv

ROOT = Path(__file__).resolve().parents[1]
TASK_DIRS = sorted(p for p in (ROOT / "tasks").iterdir() if (p / "task.yaml").exists())
TASK_IDS = [p.name for p in TASK_DIRS]


def _load(td: Path) -> dict:
    return yaml.safe_load((td / "task.yaml").read_text(encoding="utf-8")) or {}


def test_there_are_task_packages():
    assert TASK_DIRS, "tasks/ 下没有任何任务包"


@pytest.mark.parametrize("td", TASK_DIRS, ids=TASK_IDS)
class TestTaskPackageContract:
    def test_materials_land_in_workdir(self, td, tmp_path):
        """task.yaml 声明的材料必须在 reset 后的工作区里真实存在。

        注意 path 是**工作区内**的相对路径（如 input/complex.pdb），
        不是 materials/ 内的路径——materials 支持两种布局：
            materials/input/x  -> workdir/input/x   （带 input/ 子目录）
            materials/x        -> workdir/input/x   （平铺）
        所以必须 reset 之后再看，直接拼 materials/path 会全部误报。
        """
        wd = tmp_path / "wd"
        LocalEnv(td, workdir=wd).reset()
        for m in _load(td).get("materials") or []:
            rel = m.get("path") if isinstance(m, dict) else m
            assert (wd / rel).exists(), f"reset 后工作区缺材料: {rel}"

    def test_deliverables_under_output(self, td):
        """交付物必须落在 output/ 下，否则 agent 不知道往哪写。"""
        for d in _load(td).get("deliverables") or []:
            rel = d.get("path") if isinstance(d, dict) else d
            assert rel.startswith("output/"), f"交付物不在 output/ 下: {rel}"

    def test_prepare_script_is_cross_platform(self, td):
        """准备脚本必须跨平台。

        env.py 的执行顺序是 prepare.py 优先、setup.sh 仅在 POSIX 执行。
        只要 prepare.py 存在，setup.sh 就永远不会被跑到；两者都不存在则 reset 纯复制材料。
        不允许「只有 setup.sh」——那等于 Windows 上必然跳过准备步骤。
        """
        has_py = (td / "prepare.py").exists()
        has_sh = (td / "setup.sh").exists()
        assert has_py or not has_sh, (
            f"{td.name}: 只有 setup.sh，Windows 会跳过准备步骤。"
            f"请改写成 prepare.py。"
        )

    def test_declared_prepare_exists(self, td):
        """task.yaml 里声明的 prepare 文件必须存在。"""
        declared = (_load(td).get("environment") or {}).get("prepare")
        if declared:
            assert (td / declared).exists(), f"声明的准备脚本不存在: {declared}"

    def test_reset_emits_no_platform_warning(self, td, tmp_path):
        """reset 不应产生任何平台相关警告。

        这是本次修复的核心回归：001 带 setup.sh 时，Windows 上每次 reset
        都刷一条 RuntimeWarning，把真正的告警淹掉。
        """
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            LocalEnv(td, workdir=tmp_path / "wd").reset()
        noisy = [str(w.message) for w in caught if "setup.sh" in str(w.message)]
        assert not noisy, f"{td.name}: reset 产生平台告警 -> {noisy}"

    def test_reset_creates_output_dir(self, td, tmp_path):
        """reset 后 output/ 必须存在，不依赖准备脚本。"""
        wd = tmp_path / "wd"
        LocalEnv(td, workdir=wd).reset()
        assert (wd / "output").is_dir()

    def test_samples_cover_three_tiers(self, td):
        """三档校准样本必须齐，否则 calibrate 无法验证 rubric。"""
        for tier in ("correct", "partial", "wrong"):
            assert (td / "samples" / tier).is_dir(), f"{td.name}: 缺 {tier} 样本"

    def test_no_crlf_in_materials(self, td):
        """材料与样本文件不得含 \\r。

        这是跨平台可复现的直接防线。真实踩坑：生成器原用 write_text，
        在 Windows 上把 \\n 转成 \\r\\n，同一份代码生成的 complex.pdb
        sha256 与 Linux 不同，`test_committed_tasks_match_generator` 当场红。
        现已改用 write_bytes，本测试防止有人改回去。
        """
        for p in td.rglob("*"):
            if not p.is_file():
                continue
            if "materials" not in p.parts and "samples" not in p.parts:
                continue
            assert b"\r" not in p.read_bytes(), (
                f"{p.relative_to(td)} 含 CRLF，会破坏跨平台哈希一致"
            )

    def test_rubric_core_items_exist(self, td):
        """core_items 引用的 id 必须在 items 里真实存在。

        引用写错时，judge 里 `all(... if i.id in core_ids)` 会退化成「空集全真」，
        核心项约束静默失效——这是最隐蔽的一类错误。
        """
        rubric = yaml.safe_load((td / "rubric.yaml").read_text(encoding="utf-8")) or {}
        ids = {it["id"] for it in rubric.get("items") or []}
        for core in rubric.get("core_items") or []:
            assert core in ids, f"{td.name}: core_items 引用了不存在的 item: {core}"


class TestRepoHygiene:
    """仓库级约束。不针对单个任务包，但缺了整个 CI 会红。

    这一类问题的共同点是「本地全绿、CI 全红」——本地开发机是中文 Windows
    且工作区来自 zip 解压，两个条件恰好把换行和编码问题都遮住了。
    """

    def test_gitattributes_forces_lf(self):
        """仓库必须有 .gitattributes 且强制 LF。

        CI 首跑（0130b13）三个 Windows job 全红、三个 Linux job 全绿：
        windows-latest 上 Git for Windows 默认 core.autocrlf=true，
        checkout 把 \n 转成 \r\n，materials/complex.pdb 的 sha256
        与生成器输出不一致。

        .gitattributes 的 eol 优先级高于 core.autocrlf，
        是唯一不依赖 runner 本地配置的约束。
        """
        ga = ROOT / ".gitattributes"
        assert ga.exists(), "缺 .gitattributes，Windows CI 会把文本转成 CRLF"
        text = ga.read_text(encoding="utf-8")
        assert "eol=lf" in text, ".gitattributes 必须声明 eol=lf"

    def test_ci_forces_utf8_mode(self):
        """CI 必须设 PYTHONUTF8，否则 Windows 上 print 中文直接崩。

        Windows runner 系统 locale 是 cp1252，Python 3.10-3.12 默认用
        locale 编码做 stdout/stderr。本地中文 Windows 是 cp936，看不出问题。
        """
        ci = (ROOT / ".github" / "workflows" / "ci.yml").read_text(encoding="utf-8")
        assert "PYTHONUTF8" in ci, "CI 缺 PYTHONUTF8=1，Windows 上输出中文会 UnicodeEncodeError"
