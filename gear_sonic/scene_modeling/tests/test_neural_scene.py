"""Coordinate and local-only integration regressions for neural MuJoCo scenes."""

import json

import numpy as np
import pytest

from gear_sonic.scripts.export_scene_mujoco import rigid_transform, training_to_dataset
from gear_sonic.scripts.reconstruct_nerf import training_config
from gear_sonic.utils.console.catalog import build_plan
from gear_sonic.utils.console.config import defaults
from gear_sonic.utils.console.modeling import preview_file


def test_restore_metric_scale_and_rotated_dataparser_frame(tmp_path):
    rotation = np.array([[0.0, -1, 0], [1, 0, 0], [0, 0, 1]])
    translation = np.array([0.4, -0.2, 1.1])
    original = np.array([0.3, 0.7, 0.72])
    scale = 2.7
    path = tmp_path / "dataparser_transforms.json"
    path.write_text(json.dumps({"transform": np.c_[rotation, translation].tolist(), "scale": scale}))
    normalized = scale * (rotation @ original + translation)
    restored = training_to_dataset(path) @ np.r_[normalized, 1]
    np.testing.assert_allclose(restored, np.r_[original, 1], atol=1e-12)
    aligned = rigid_transform([[-1, 0, 0, 1.4], [0, -1, 0, 0], [0, 0, 1, 0.9], [0, 0, 0, 1]]) @ restored
    np.testing.assert_allclose(aligned[:3], [1.1, -0.7, 1.62])


def test_alignment_rejects_scale_and_reflection():
    for value in [np.diag([1000, 1000, 1000, 1]), np.diag([-1, 1, 1, 1])]:
        with pytest.raises(ValueError):
            rigid_transform(value)


def test_export_finds_depth_model_without_hardcoded_run(tmp_path):
    path = tmp_path / "training/scan/depth-nerfacto/rgbd_run/config.yml"
    path.parent.mkdir(parents=True)
    path.write_text("test")
    assert training_config(tmp_path) == path
    other = tmp_path / "training/scan/nerfacto/run/config.yml"
    other.parent.mkdir(parents=True)
    other.write_text("test")
    with pytest.raises(ValueError):
        training_config(tmp_path)


def test_mujoco_web_plan_never_starts_controller():
    config = defaults() | {"modeling.workflow": "mujoco", "modeling.recipe": "/tmp/scan recipe.json"}
    plan = build_plan(config, "modeling", "local")
    assert [s["id"] for s in plan["steps"]] == ["nerf_mujoco", "nerf_validate"]
    for step in plan["steps"]:
        assert not step["service"] and step["device_context"] is None
        assert "/tmp/scan recipe.json" in step["argv"]
    with pytest.raises(ValueError):
        build_plan(config, "modeling", "real")


def test_scene_preview_rejects_path_escape(tmp_path):
    for name in ["mujoco:../escape", "mujoco:/tmp/escape"]:
        with pytest.raises(ValueError):
            preview_file(tmp_path, name, "overview")
    with pytest.raises(ValueError):
        preview_file(tmp_path, "mujoco:scan", "../recipe")
