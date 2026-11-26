import base64
import io
import json
import zipfile

import pytest

from gear_sonic.scene_modeling.api import save_usd
from gear_sonic.utils.console import scene_projects as projects
from gear_sonic.utils.console.catalog import build_plan
from gear_sonic.utils.console.config import ROOT, defaults


def test_create_append_versions_and_reopen(tmp_path):
    p = projects.create(tmp_path, "桌面场景")
    initial = {
        "schema": "rialto.project.v1",
        "scene": {"object": {"type": "Group"}},
        "tree": [],
        "objects": [
            {
                "uuid": "table",
                "name": "桌子",
                "role": "environment",
                "source_sha256": "abc",
                "extent_m": [1, 0.7, 0.02],
            }
        ],
    }
    saved = projects.save(tmp_path, p["id"], 0, initial)
    assert saved["geometry_target_mm"] == 0.5 and saved["metrology_status"] == "unmeasured"
    expanded = json.loads(json.dumps(initial))
    expanded["objects"].append({"uuid": "cup", "name": "杯子", "role": "object"})
    projects.save(tmp_path, p["id"], 1, expanded)
    latest = projects.read(tmp_path, p["id"])
    assert latest["editor"]["objects"][0] == initial["objects"][0]
    assert latest["project"]["revision"] == 2
    first = json.loads((projects.folder(tmp_path, p["id"]) / "revision_000001.json").read_text())
    assert first == initial
    with pytest.raises(ValueError, match="另一窗口"):
        projects.save(tmp_path, p["id"], 1, initial)
    assert len(projects.list_projects(tmp_path)) == 1


def test_project_path_rejects_traversal_and_symlink(tmp_path):
    for name in ["../secrets", "/tmp/x", "abc", "a" * 31]:
        with pytest.raises(ValueError):
            projects.folder(tmp_path, name)
    p = projects.create(tmp_path, "abc")
    base = projects.folder(tmp_path, p["id"]).parent
    (base / ("f" * 32)).symlink_to(tmp_path, target_is_directory=True)
    with pytest.raises(ValueError):
        projects.folder(tmp_path, "f" * 32)


def test_paper_workflows_use_author_tools_without_control():
    for workflow, ids in [
        ("rialto", ["rialto_setup", "rialto_tools"]),
        ("nerfstudio", ["nerf_setup", "nerf_process", "nerf_train", "nerf_export"]),
    ]:
        plan = build_plan(defaults() | {"modeling.workflow": workflow}, "modeling", "local")
        assert [s["id"] for s in plan["steps"]] == ids
        assert all(s["machine"] == "local" and s["device_context"] is None for s in plan["steps"])
        assert all("run_sim_loop" not in " ".join(s["argv"]) for s in plan["steps"])


def test_prepared_usd_is_bound_to_immutable_project_revision(tmp_path):
    p = projects.create(tmp_path, "table")
    editor = {"schema": "rialto.project.v1", "scene": {"object": {"type": "Group"}}, "tree": [], "objects": []}
    projects.save(tmp_path, p["id"], 0, editor)

    def encoded(text):
        stream = io.BytesIO()
        with zipfile.ZipFile(stream, "w") as archive:
            archive.writestr("model.usda", text)
        return base64.b64encode(stream.getvalue()).decode()

    usd = encoded("#usda 1.0")
    save_usd(tmp_path, p["id"], 1, usd)
    assert projects.read(tmp_path, p["id"])["project"]["prepared_revision"] == 1
    with pytest.raises(ValueError, match="不同导出"):
        save_usd(tmp_path, p["id"], 1, encoded("different data"))
    projects.save(tmp_path, p["id"], 1, editor)
    with pytest.raises(ValueError, match="版本已变化"):
        save_usd(tmp_path, p["id"], 1, usd)
    source = projects.folder(tmp_path, p["id"]) / "exports/revision_000001/scene.usdz"
    assert source.read_bytes() == base64.b64decode(usd)


def test_rialto_export_plan_uses_selected_revision_and_runtime():
    config = defaults() | {
        "modeling.workflow": "rialto_export",
        "modeling.project": "a" * 32,
        "modeling.revision": 7,
        "modeling.alignment": "0.2 -0.1 0 90",
    }
    plan = build_plan(config, "modeling", "local")
    assert len(plan["steps"]) == 1
    step = plan["steps"][0]
    assert step["id"] == "rialto_export" and step["device_context"] is None
    argv = step["argv"]
    assert argv[argv.index("--project") + 1] == "a" * 32
    assert argv[argv.index("--revision") + 1] == "7"
    assert argv[argv.index("--alignment") + 1 :] == ["0.2", "-0.1", "0.0", "90.0"]
    assert argv[argv.index("--sim-python") + 1] == str(ROOT / config["local.sim_python"])
