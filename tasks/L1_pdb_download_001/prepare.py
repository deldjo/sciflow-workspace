"""任务准备脚本：跨平台版本。

为什么是 .py 而不是 .sh：
本地开发机是 Windows，原生 Windows 无法执行 POSIX 脚本。用 setup.sh 会让
「Windows 上 reset 跳过准备」变成常态——一旦材料真的依赖准备脚本，就会静默缺件，
而校准和 stub 评测照样通过（因为产物本来就是空的），问题被掩盖到真实 agent 跑起来才暴露。
写成 prepare.py 则三端行为完全一致。

当前它只确保 output/ 存在。这一步 LocalEnv.reset() 本身也会做，
这里重复一次是为了让准备脚本成为可扩展的钩子：将来若改为真实下载 PDB，
改动落在这个文件，不需要动框架。
"""
from pathlib import Path

Path("output").mkdir(exist_ok=True)
