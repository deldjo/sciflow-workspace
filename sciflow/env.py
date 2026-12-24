"""任务环境：状态指纹与可重置执行环境。

设计要点
--------
1. 指纹只取「内容 + 结构 + 权限」，不取 mtime / inode / 绝对路径，
   否则换一台机器、换一个目录指纹就变，reset 的确定性无从谈起。
2. 准备脚本优先用 prepare.py（跨平台），setup.sh 仅在 POSIX 下执行。
   Windows 的 Git Bash / WSL 无法处理 D:\\ 这类原生路径，硬跑只会崩。
"""
from __future__ import annotations

import hashlib
import os
import shutil
import subprocess
import sys
import tempfile
import warnings
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

# 平台判定独立成常量：既便于阅读，也让测试可以直接替换，
# 不必去 mock os.name（那样会连带影响 pathlib 的路径实现选择）。
IS_WINDOWS = os.name == "nt"

# 统一 mtime，消除时间戳对指纹的干扰
FIXED_MTIME = 1704067200  # 2024-01-01T00:00:00Z

# 参与环境指纹的环境变量白名单：只保留影响执行结果的，
# 避免把主机名、用户目录、会话 ID 这类噪声算进去。
ENV_WHITELIST = (
    "PATH",
    "LANG",
    "LC_ALL",
    "TZ",
    "PYTHONHASHSEED",
    "SCIFLOW_TASK_ID",
)

# 参与指纹的包：科学计算链路的关键依赖，版本变化会改变结果
TRACKED_PACKAGES = ("numpy", "scipy", "pandas", "biopython", "gemmi")


def hash_filetree(root: str | Path) -> str:
    """对目录树做内容哈希。

    只纳入 (类型, 相对路径, 内容 sha256, 权限位)：
    - 不含 mtime / inode / 绝对路径
    - 空目录不单独计入，避免临时残留让指纹漂移
    """
    root = Path(root)
    h = hashlib.sha256()
    if not root.exists():
        return h.hexdigest()

    entries: list[tuple[str, str, str, str]] = []
    for p in root.rglob("*"):
        rel = p.relative_to(root).as_posix()
        if p.is_symlink():
            try:
                target = os.readlink(p)
            except OSError:
                target = ""
            entries.append(("link", rel, target, ""))
        elif p.is_dir():
            continue
        elif p.is_file():
            try:
                digest = hashlib.sha256(p.read_bytes()).hexdigest()
                mode = oct(p.stat().st_mode & 0o777)
            except OSError:
                continue
            entries.append(("file", rel, digest, mode))

    for kind, rel, digest, mode in sorted(entries):
        h.update(f"{kind}\0{rel}\0{digest}\0{mode}\n".encode())

    return h.hexdigest()


def hash_env(whitelist: tuple[str, ...] = ENV_WHITELIST) -> str:
    h = hashlib.sha256()
    for key in whitelist:
        h.update(f"{key}={os.environ.get(key, '')}\n".encode())
    return h.hexdigest()


def hash_packages(names: tuple[str, ...] = TRACKED_PACKAGES) -> str:
    """记录关键包版本。缺失的包记为 absent，不抛异常。"""
    from importlib.metadata import PackageNotFoundError, version

    h = hashlib.sha256()
    for name in names:
        try:
            v = version(name)
        except (PackageNotFoundError, ValueError):
            v = "absent"
        h.update(f"{name}=={v}\n".encode())
    return h.hexdigest()


def normalize_mtime(root: str | Path, mtime: int = FIXED_MTIME) -> None:
    root = Path(root)
    if not root.exists():
        return
    for p in [root, *root.rglob("*")]:
        try:
            os.utime(p, (mtime, mtime), follow_symlinks=False)
        except (OSError, NotImplementedError, ValueError):
            pass


@dataclass
class TaskSpec:
    """task.yaml 的结构化表示。"""

    task_id: str
    level: str = "L1"
    scenario: str = ""
    title: str = ""
    version: str = "0.1.0"
    materials: list[Any] = field(default_factory=list)
    environment: dict[str, Any] = field(default_factory=dict)
    deliverables: list[Any] = field(default_factory=list)
    scoring: dict[str, Any] = field(default_factory=dict)
    boundary: dict[str, Any] = field(default_factory=dict)
    provenance: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_yaml(cls, path: str | Path) -> "TaskSpec":
        path = Path(path)
        data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
        known = set(cls.__dataclass_fields__)
        kwargs = {k: v for k, v in data.items() if k in known and v is not None}
        kwargs.setdefault("task_id", path.parent.name)
        return cls(**kwargs)

    @property
    def max_tool_calls(self) -> int:
        return int(self.boundary.get("max_tool_calls", 0) or 0)


@dataclass
class State:
    task_id: str
    workdir: str
    fingerprint: str
    parts: dict[str, str] = field(default_factory=dict)


class LocalEnv:
    """不依赖 Docker 的本地执行环境。

    用临时目录模拟工作空间，让 Windows / macOS / Linux 都能立刻验证框架。
    Docker 后端后续单独实现，接口保持一致。
    """

    def __init__(self, task_dir: str | Path, workdir: str | Path | None = None):
        self.task_dir = Path(task_dir).resolve()
        self.task = TaskSpec.from_yaml(self.task_dir / "task.yaml")
        # 一律 resolve：reset 会把 cwd 切到 workdir，
        # 相对路径在子进程里会二次拼接而失效。
        self.workdir = (
            Path(workdir).resolve()
            if workdir
            else Path(tempfile.mkdtemp(prefix=f"sciflow_{self.task.task_id}_")).resolve()
        )

    # ---------- 核心 ----------

    def reset(self) -> State:
        """把工作空间还原到确定的初始状态，并返回状态指纹。"""
        if self.workdir.exists():
            shutil.rmtree(self.workdir)
        self.workdir.mkdir(parents=True, exist_ok=True)

        src = self.task_dir / "materials"
        if src.exists():
            # materials 支持两种布局，避免任务作者踩坑：
            #   a) 工作空间快照：materials/input/x.txt -> workdir/input/x.txt
            #   b) 仅输入材料：    materials/x.txt       -> workdir/input/x.txt
            # 判断依据是顶层有没有 input/ 或 output/，有就按快照整体复制。
            top = {p.name for p in src.iterdir()} if src.is_dir() else set()
            if top & {"input", "output"}:
                shutil.copytree(src, self.workdir, dirs_exist_ok=True)
            else:
                shutil.copytree(src, self.workdir / "input")

        # 产物目录统一先建好：准备脚本在部分平台上可能被跳过，
        # 不能依赖它来创建 output/。
        (self.workdir / "output").mkdir(exist_ok=True)

        self._run_prepare()

        normalize_mtime(self.workdir)
        return self.state()

    def state(self) -> State:
        """读取当前工作空间的状态，不修改任何东西。"""
        parts = {
            "filetree": hash_filetree(self.workdir),
            "env": hash_env(),
            "packages": hash_packages(),
        }
        h = hashlib.sha256()
        for key in sorted(parts):
            h.update(f"{key}={parts[key]}\n".encode())
        return State(
            task_id=self.task.task_id,
            workdir=str(self.workdir),
            fingerprint=h.hexdigest(),
            parts=parts,
        )

    # ---------- 准备脚本 ----------

    def _run_prepare(self) -> None:
        """执行任务准备脚本，按跨平台优先级选择。

        1. prepare.py —— Python 脚本，Windows / Linux / Docker 都能跑，首选。
        2. setup.sh  —— 仅 POSIX。Windows 的 Git Bash / WSL 无法处理
           D:\\ 这类原生路径（cd "D:\\x" 会失败），因此在 Windows 上
           只告警不执行，避免整个 reset 崩掉。
        """
        env = {**os.environ, "SCIFLOW_WORKDIR": str(self.workdir)}

        py = (self.task_dir / "prepare.py").resolve()
        if py.exists():
            subprocess.run(
                [sys.executable, str(py)],
                cwd=str(self.workdir),
                check=True,
                capture_output=True,
                env=env,
            )
            return

        sh = (self.task_dir / "setup.sh").resolve()
        if not sh.exists():
            return

        if IS_WINDOWS:
            warnings.warn(
                f"{self.task.task_id}: 检测到 setup.sh，但 Windows 无法执行 POSIX 脚本，"
                f"本次 reset 跳过准备步骤。若该脚本承担实质工作（下载/生成材料），"
                f"请改写成 prepare.py。",
                RuntimeWarning,
                stacklevel=2,
            )
            return

        subprocess.run(
            ["bash", str(sh)],
            cwd=str(self.workdir),
            check=True,
            capture_output=True,
            env=env,
        )


__all__ = [
    "IS_WINDOWS",
    "FIXED_MTIME",
    "ENV_WHITELIST",
    "TRACKED_PACKAGES",
    "TaskSpec",
    "State",
    "LocalEnv",
    "hash_filetree",
    "hash_env",
    "hash_packages",
    "normalize_mtime",
]
