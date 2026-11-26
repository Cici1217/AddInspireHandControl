"""Physical scene checks: real object contact, concave clearance and device compatibility."""
from pathlib import Path

import mujoco
import numpy as np
import pytest

from gear_sonic.utils.mujoco_sim.scenes import check_scene


ROOT = Path(__file__).resolve().parents[2]
SCENE = ROOT / 'scenes/inspire/grape_grasp/scene.xml'


@pytest.fixture
def scene():
    model = mujoco.MjModel.from_xml_path(str(SCENE))
    data = mujoco.MjData(model)
    mujoco.mj_resetDataKeyframe(model, data, model.key('grape_ready').id)
    mujoco.mj_forward(model, data)
    return model, data


def test_grape_scene_preserves_robot_and_ready_pose_has_clearance(scene):
    reference = ROOT / 'gear_sonic/devices/inspire/assets/scene_41dof_rh56dfx.xml'
    assert check_scene(SCENE, reference) == SCENE
    model, data = scene
    robot_end = model.body('grape_table').id
    for contact in data.contact:
        bodies = model.geom_bodyid[[contact.geom1, contact.geom2]]
        robot_scene_pair = (0 < bodies[0] < robot_end <= bodies[1]) or (0 < bodies[1] < robot_end <= bodies[0])
        assert not (robot_scene_pair and contact.dist < -0.001)
    assert model.joint('grape_free').type[0] == mujoco.mjtJoint.mjJNT_FREE


def test_ready_pose_preserves_all_measured_actuated_joints(scene):
    import json
    model,data=scene
    ready=json.loads((SCENE.parent/'reference_fit.json').read_text())['ready_pose']
    measured=[data.qpos[model.joint(name).qposadr[0]] for name in ready['joint_names']]
    np.testing.assert_allclose(measured,ready['joint_positions'],atol=1e-8)


def test_dropped_grapes_land_on_table_and_remain_stable(scene):
    model, data = scene
    joint = model.joint('grape_free')
    qa, da = int(joint.qposadr[0]), int(joint.dofadr[0])
    robot_pose = data.qpos[:qa].copy()
    initial_xy = data.qpos[qa:qa+2].copy()
    data.qpos[qa+2] += 0.08
    start_z = data.qpos[qa+2]
    for _ in range(1600):
        data.qpos[:qa] = robot_pose
        data.qvel[:da] = 0
        mujoco.mj_step(model, data)
    assert data.qpos[qa+2] < start_z - 0.07
    assert data.qpos[qa+2] == pytest.approx(0.72, abs=0.001)
    np.testing.assert_allclose(data.qpos[qa:qa+2], initial_xy, atol=0.003)
    assert np.linalg.norm(data.qvel[da:da+3]) < 1e-4
    assert not any(w.number for w in data.warning)
    assert any('table_surface_' in model.geom(c.geom1).name or 'table_surface_' in model.geom(c.geom2).name
               for c in data.contact)


def test_table_collision_keeps_front_cutout_open(scene):
    model, data = scene
    # Group 3 contains the table's convex collision strips. A single convex
    # hull of the decorative concave mesh would incorrectly block the first ray.
    groups = np.array([0, 0, 0, 1, 0, 0], dtype=np.uint8)
    # mj_ray skips fully transparent geoms, even if their group is selected.
    model.geom_rgba[model.geom_group == 3, 3] = 1
    geom = np.array([-1], dtype=np.int32)
    def down(x, y):
        return mujoco.mj_ray(model, data, np.array([x, y, 1.0]), np.array([0., 0., -1.]),
                             groups, True, -1, geom)
    # Probe inside a strip, away from the shared triangle edge at exactly Y=0.
    assert down(0.30, 0.008) == -1
    assert down(0.34, 0.008) == pytest.approx(0.28, abs=1e-5)
    assert down(0.30, 0.30) == pytest.approx(0.28, abs=1e-5)
