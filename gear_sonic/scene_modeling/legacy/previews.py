"""Bounded, read-only artifact access for the Scene modeling panel."""

import json
from pathlib import Path
from urllib.parse import urlencode

from gear_sonic.scene_modeling.legacy.rgbd import REFERENCE_REL, RUNS_REL, run_dir, run_name

REFERENCE_VIEWS = {
    "scene_environment_overview",
    "scene_head_camera",
    "cup_inspection_profile",
    "cup_inspection_oblique",
    "scene_cup_detail",
    "scene_cup_handle_side",
}


def preview_file(root, run, view):
    root = Path(root).resolve()
    if run.startswith("mujoco:"):
        name = run_name(run.split(":", 1)[1])
        if view not in {"overview", "robot_camera", "collisions"}:
            raise ValueError("未知 MuJoCo 视图")
        base = root / "scenes/inspire" / name / "preview"
        if not base.resolve().is_relative_to(root / "scenes/inspire"):
            raise ValueError("预览路径无效")
    elif run == "reference":
        if view not in REFERENCE_VIEWS:
            raise ValueError("未知模型视图")
        base = root / REFERENCE_REL / "preview"
    else:
        if view not in {"rgb", "depth"}:
            raise ValueError("未知扫描视图")
        base = run_dir(root, run)
    path = base / (view + ".png")
    if path.resolve().parent != base.resolve() or path.is_symlink():
        raise ValueError("预览路径无效")
    if path.stat().st_size > 10_000_000:
        raise ValueError("预览图片过大")
    return path


def snapshot(root):
    root = Path(root).resolve()
    reference = root / REFERENCE_REL

    def url(run, view):
        return "/api/modeling-preview?" + urlencode(dict(root=str(root), run=run, view=view))

    result = {
        "reference": {"exists": (reference / "scene.xml").is_file(), "images": []},
        "runs": [],
        "mujoco_scenes": [],
    }
    for path in sorted((root / "scenes/inspire").glob("*/manifest.json")):
        try:
            meta = json.loads(path.read_text())
            if meta.get("purpose") != "robot simulation workflow test":
                continue
            name = run_name(path.parent.name)
            row = {"name": name, "manifest": meta, "path": str(path.parent / "scene.xml"), "images": []}
            for view in ["overview", "robot_camera", "collisions"]:
                if (path.parent / "preview" / f"{view}.png").is_file():
                    row["images"].append({"view": view, "url": url("mujoco:" + name, view)})
            result["mujoco_scenes"].append(row)
        except (ValueError, OSError):
            continue
    if (reference / "parameters.json").is_file():
        result["reference"]["parameters"] = json.loads((reference / "parameters.json").read_text())
    for view in ("scene_environment_overview", "cup_inspection_profile", "scene_head_camera"):
        if (reference / "preview" / (view + ".png")).is_file():
            result["reference"]["images"].append({"view": view, "url": url("reference", view)})
    folder = root / RUNS_REL
    if folder.exists():
        for path in sorted(folder.iterdir(), key=lambda p: p.stat().st_mtime, reverse=True)[:40]:
            if not path.is_dir() or path.is_symlink():
                continue
            try:
                meta = json.loads((run_dir(root, path.name) / "manifest.json").read_text())
                row = {"name": path.name, "manifest": meta, "images": [], "path": str(path)}
                for view in ("rgb", "depth"):
                    if (path / (view + ".png")).is_file():
                        row["images"].append({"view": view, "url": url(path.name, view)})
                row["has_points"] = (path / "points.json").is_file()
                result["runs"].append(row)
            except (ValueError, OSError):
                continue
    return result


def points(root, name):
    folder = run_dir(root, name)
    path = folder / "points.json"
    if path.is_symlink() or path.stat().st_size > 5_000_000:
        raise ValueError("点云预览文件无效或过大")
    return json.loads(path.read_text())
