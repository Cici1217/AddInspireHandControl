"""Single command entry point for scene modeling."""

import argparse
from pathlib import Path
import shutil
import subprocess
import sys

from .paths import PACKAGE, ROOT, tool_python


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("setup", help="安装独立 USD 转换环境")
    sub.add_parser("editor", help="安装或更新 RialTo 编辑器")
    export = sub.add_parser("export", help="将已准备的 RialTo 项目导出到 G1 MuJoCo")
    export.add_argument("--project", required=True)
    export.add_argument("--revision", required=True, type=int)
    export.add_argument("--name", required=True)
    export.add_argument("--alignment", nargs=4, type=float, default=[0, 0, 0, 0], metavar=("X", "Y", "Z", "YAW"))
    export.add_argument("--sim-python", type=Path)
    args = parser.parse_args()
    root = args.root.resolve()
    if args.command == "setup":
        uv = shutil.which("uv")
        if not uv:
            raise ValueError("请先安装 uv")
        python = tool_python(root)
        if not python.exists():
            subprocess.run([uv, "venv", str(python.parent.parent), "--python", "3.12"], check=True)
        subprocess.run(
            [uv, "pip", "install", "--python", str(python), "-r", str(PACKAGE / "requirements.lock")], check=True
        )
    elif args.command == "editor":
        from .editor.setup import setup

        setup(root)
    else:
        python = tool_python(root)
        if not python.exists():
            raise ValueError("先运行 python3 -m gear_sonic.scene_modeling setup")
        # Always run the importer with its own pinned dependencies.
        if Path(sys.executable).absolute() != python.absolute():
            return subprocess.call([str(python), "-m", "gear_sonic.scene_modeling", *sys.argv[1:]], cwd=root)
        from .converter import build

        build(root, args.project, args.name, args.revision, sim_python=args.sim_python, alignment=args.alignment)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
