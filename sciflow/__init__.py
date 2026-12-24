"""SciFlow-Workspace: 把真实科研工作空间转成可重置、可验证、可训练的 Agent 任务。"""

__version__ = "0.1.0"

from .env import LocalEnv, State, TaskSpec, hash_filetree, hash_env, hash_packages
from .verify import VERDICT_COMPLETE, VERDICT_PARTIAL, VERDICT_FAILED, ItemResult, Verdict, judge

__all__ = [
    "LocalEnv",
    "State",
    "TaskSpec",
    "hash_filetree",
    "hash_env",
    "hash_packages",
    "VERDICT_COMPLETE",
    "VERDICT_PARTIAL",
    "VERDICT_FAILED",
    "ItemResult",
    "Verdict",
    "judge",
]
