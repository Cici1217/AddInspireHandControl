"""Locations shared by scene editing, conversion, and the console adapter."""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PACKAGE = Path(__file__).resolve().parent
WORKSPACE = Path("outputs/scene_modeling")


def tool_python(root=ROOT):
    return Path(root) / WORKSPACE / "tools/usd_env/bin/python"
