"""Scene modeling contracts: isolated plans, honest artifacts and open handles."""

import json

import numpy as np
import pytest

from gear_sonic.scripts.model_scene import REFERENCE_REL, run_dir, run_name
from gear_sonic.utils.console.catalog import build_plan
from gear_sonic.utils.console.config import ROOT, defaults, validate
from gear_sonic.utils.console.modeling import preview_file, snapshot


def test_modeling_plans_are_local_without_robot_control():
    for workflow, operations in [("reference", ["reference"]), ("scan", ["setup", "inspect", "reconstruct"])]:
        plan = build_plan(
            defaults() | {"modeling.workflow": workflow, "modeling.bag": "/tmp/scan with spaces.bag"},
            "modeling",
            "local",
        )
        assert len(plan["steps"]) == len(operations)
        for step, operation in zip(plan["steps"], operations):
            assert step["machine"] == "local"
            assert step["argv"][4:6] == ["gear_sonic.scripts.model_scene", operation]
            assert step["device_context"] is None
            assert not step["service"]
        if workflow == "scan":
            assert plan["steps"][1]["depends"] == ["model_tools"]
            assert plan["steps"][2]["depends"] == ["model_import"]
            assert "/tmp/scan with spaces.bag" in plan["steps"][1]["argv"]
    with pytest.raises(ValueError):
        build_plan(defaults(), "modeling", "real")


@pytest.mark.parametrize("name", ["../escape", "/tmp/x", ".", "a/b", "a b", "", "reference"])
def test_invalid_scan_names(name):
    with pytest.raises(ValueError):
        run_name(name)
    with pytest.raises(ValueError):
        validate(defaults() | {"modeling.name": name})


def test_preview_allowlist_and_symlinks(tmp_path):
    with pytest.raises(ValueError):
        preview_file(tmp_path, "reference", "../../secrets")
    folder = run_dir(tmp_path, "scan")
    folder.mkdir(parents=True)
    target = tmp_path / "outside.png"
    target.write_bytes(b"private")
    (folder / "rgb.png").symlink_to(target)
    with pytest.raises(ValueError):
        preview_file(tmp_path, "scan", "rgb")
    (folder / "manifest.json").write_text("{incomplete")
    assert snapshot(tmp_path)["runs"] == []


def test_cup_has_open_handle_and_measured_dimensions():
    import mujoco

    path = ROOT / REFERENCE_REL
    cfg = json.loads((path / "parameters.json").read_text())
    assert cfg["table"]["top_height_m"] == 0.72
    assert cfg["cup"]["mass_kg"] is None
    assert cfg["provenance"]["calibrated_digital_twin"] is False
    m = mujoco.MjModel.from_xml_path(str(path / "cup_inspection.xml"))
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    geom = np.array([-1], dtype=np.int32)
    # Across the handle aperture: no convex hull is allowed to fill this space.
    dist = mujoco.mj_ray(m, d, np.array([0.086, -0.1, 0.102]), np.array([0.0, 1.0, 0.0]), None, 1, -1, geom)
    assert dist < 0
    # Across the cup body: must hit a real wall, not visual-only geometry.
    dist = mujoco.mj_ray(m, d, np.array([0.0, -0.1, 0.102]), np.array([0.0, 1.0, 0.0]), None, 1, -1, geom)
    assert 0 < dist < 0.1 and m.geom_contype[geom[0]] != 0
    for _ in range(1000):
        mujoco.mj_step(m, d)
    assert np.isfinite(d.qpos).all() and np.linalg.norm(d.qvel) < 0.02
    assert abs(d.qpos[2]) < 0.003
    robot = mujoco.MjModel.from_xml_path(str(path / "scene.xml"))
    source = mujoco.MjModel.from_xml_path(str(path.parent / "grape_grasp/scene.xml"))
    assert [robot.actuator(i).name for i in range(robot.nu)] == [source.actuator(i).name for i in range(source.nu)]


def test_failed_import_preserves_original_and_records_failure(tmp_path, monkeypatch):
    # Exercise import exception handling without needing hardware or a real bag.
    import sys
    from types import SimpleNamespace

    from gear_sonic.scripts.model_scene import inspect_bag

    class BadReader:
        def open(self, path):
            return False

    monkeypatch.setitem(
        sys.modules, "open3d", SimpleNamespace(t=SimpleNamespace(io=SimpleNamespace(RSBagReader=BadReader)))
    )
    source = tmp_path / "original.bag"
    source.write_bytes(b"not a RealSense file")
    with pytest.raises(ValueError):
        inspect_bag(tmp_path, "bad_scan", source, 10, 3)
    assert source.read_bytes() == b"not a RealSense file"
    result = json.loads((run_dir(tmp_path, "bad_scan") / "manifest.json").read_text())
    assert result["status"] == "failed"
    with pytest.raises(FileExistsError):
        inspect_bag(tmp_path, "bad_scan", source, 10, 3)
