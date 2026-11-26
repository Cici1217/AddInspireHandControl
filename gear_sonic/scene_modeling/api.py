"""Small console adapter; scene data and conversion belong to this package."""

import base64
import binascii
import hashlib
import io
import json
from pathlib import Path
import zipfile

from . import projects
from .paths import PACKAGE, ROOT


def save_usd(root, project, revision, encoded):
    try:
        content = base64.b64decode(encoded, validate=True)
    except (ValueError, binascii.Error, TypeError) as exc:
        raise ValueError("USDZ 数据无效") from exc
    try:
        with zipfile.ZipFile(io.BytesIO(content)) as archive:
            if "model.usda" not in archive.namelist():
                raise ValueError("需要 RialTo 导出的 USDZ")
            if sum(i.file_size for i in archive.infolist()) > 512 * 1024 * 1024:
                raise ValueError("USDZ 解压后超过 512 MiB")
            for item in archive.infolist():
                path = Path(item.filename)
                if path.is_absolute() or ".." in path.parts:
                    raise ValueError("USDZ 包含非法路径")
    except zipfile.BadZipFile as exc:
        raise ValueError("USDZ 归档损坏") from exc
    with projects.LOCK:
        data = projects.read(root, project)["project"]
        if type(revision) is not int or revision <= 0 or data["revision"] != revision:
            raise ValueError("场景版本已变化，请保存后重新准备导出")
        folder = projects.folder(root, project) / f"exports/revision_{revision:06d}"
        folder.mkdir(parents=True, exist_ok=True)
        dest = folder / "scene.usdz"
        if dest.exists() and dest.read_bytes() != content:
            raise ValueError("该版本已有不同导出，请重新保存场景创建新版本")
        temporary = folder / "scene.usdz.tmp"
        temporary.write_bytes(content)
        temporary.replace(dest)
        data.update(prepared_revision=revision, usd_sha256=hashlib.sha256(content).hexdigest())
        projects.atomic(projects.folder(root, project) / "project.json", data)
    return {"id": project, "revision": revision, "prepared": True}


def exports(root):
    result = []
    for path in sorted((Path(root) / "scenes/inspire").glob("*/manifest.json")):
        try:
            row = json.loads(path.read_text())
        except (OSError, ValueError):
            continue
        if row.get("schema") == "rialto.mujoco.v1" and row.get("validation_status") == "passed":
            result.append(
                {
                    "name": path.parent.name,
                    "project": row.get("project"),
                    "revision": row.get("revision"),
                    "path": str(path.parent / "scene.xml"),
                }
            )
    return result


def handle(path, data, root):
    if path == "/api/scene-projects":
        return {
            "projects": projects.list_projects(root),
            "exports": exports(root),
            "editor_ready": (ROOT / projects.RIALTO_REL / "build/index.html").is_file(),
            "upstream_commit": projects.RIALTO_COMMIT,
        }
    if path == "/api/scene-project-create":
        return projects.create(root, data["name"])
    if path == "/api/scene-project-open":
        return projects.read(root, data["id"])
    if path == "/api/scene-project-save":
        return projects.save(root, data["id"], data["revision"], data["editor"])
    if path == "/api/scene-project-usd":
        return save_usd(root, data["id"], data["revision"], data["usdz"])
    raise ValueError("未知场景接口")


ROUTES = (
    "/api/scene-projects",
    "/api/scene-project-create",
    "/api/scene-project-open",
    "/api/scene-project-save",
    "/api/scene-project-usd",
)
STATIC = {
    "/modeling.js": (PACKAGE / "ui/modeling.js", "text/javascript"),
    "/scene-modeling.css": (PACKAGE / "ui/modeling.css", "text/css"),
}
