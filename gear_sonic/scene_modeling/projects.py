"""Versioned local projects for the upstream RialTo scene editor."""

from datetime import datetime, timezone
import json
from pathlib import Path
import re
import threading
import uuid

RIALTO_COMMIT = "9f0191453d7884d6eaf301a12e6f1cdb24a0ae28"
RIALTO_REL = "outputs/scene_modeling/tools/RialToGUI"
PROJECTS_REL = "outputs/scene_modeling/projects"
LOCK = threading.RLock()


def folder(root, project):
    if not isinstance(project, str) or not re.fullmatch("[a-f0-9]{32}", project):
        raise ValueError("场景项目编号无效")
    base = (Path(root) / PROJECTS_REL).resolve()
    path = base / project
    if path.is_symlink() or path.resolve().parent != base:
        raise ValueError("场景项目路径无效")
    return path


def atomic(path, data):
    tmp = path.with_name(path.name + "." + uuid.uuid4().hex + ".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, allow_nan=False))
    tmp.replace(path)


def create(root, name):
    if not isinstance(name, str) or not name.strip() or len(name) > 100 or any(ord(c) < 32 for c in name):
        raise ValueError("请填写 1–100 字符的场景名称")
    project = uuid.uuid4().hex
    path = folder(root, project)
    path.mkdir(parents=True)
    meta = {
        "id": project,
        "name": name.strip(),
        "revision": 0,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "method": "RialTo",
        "upstream_commit": RIALTO_COMMIT,
        "objects": [],
        "units": "meter",
        "up_axis": "Y",
        "geometry_target_mm": 0.5,
        "metrology_status": "unmeasured",
        "editor_saved": False,
    }
    atomic(path / "project.json", meta)
    return meta


def read(root, project):
    path = folder(root, project)
    meta = json.loads((path / "project.json").read_text())
    editor = None
    if meta["revision"]:
        editor = json.loads((path / f"revision_{meta['revision']:06d}.json").read_text())
    return {"project": meta, "editor": editor}


def save(root, project, revision, editor):
    if not isinstance(editor, dict) or editor.get("schema") != "rialto.project.v1":
        raise ValueError("场景保存格式无效")
    if (
        not isinstance(editor.get("scene"), dict)
        or not isinstance(editor.get("tree"), list)
        or not isinstance(editor.get("objects"), list)
    ):
        raise ValueError("场景缺少几何、层级或物体记录")
    if editor["scene"].get("object", {}).get("type") != "Group":
        raise ValueError("场景几何根节点应为 Group")
    with LOCK:
        path = folder(root, project)
        meta = json.loads((path / "project.json").read_text())
        if type(revision) is not int or revision != meta["revision"]:
            raise ValueError("场景已在另一窗口更新，请重新打开后继续编辑")
        next_rev = revision + 1
        atomic(path / f"revision_{next_rev:06d}.json", editor)
        meta.update(
            revision=next_rev,
            editor_saved=True,
            updated_utc=datetime.now(timezone.utc).isoformat(),
            objects=[
                {k: row.get(k) for k in ("uuid", "name", "role", "source", "source_sha256", "extent_m")}
                for row in editor["objects"]
            ],
            metrology_status="unmeasured",
        )
        atomic(path / "project.json", meta)
    return meta


def list_projects(root):
    base = Path(root) / PROJECTS_REL
    result = []
    if base.exists():
        for path in base.glob("*/project.json"):
            try:
                row = json.loads((folder(root, path.parent.name) / "project.json").read_text())
                result.append(row)
            except (ValueError, OSError):
                continue
    return sorted(result, key=lambda row: row.get("updated_utc", row["created_utc"]), reverse=True)


def static_file(root, relative):
    base = (Path(root) / RIALTO_REL / "build").resolve()
    path = (base / (relative or "index.html")).resolve()
    if not path.is_relative_to(base) or not path.is_file():
        raise ValueError("RialTo 编辑器尚未安装，先执行安装步骤")
    return path
