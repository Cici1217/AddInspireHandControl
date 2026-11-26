"""Exercise startup support against real G1 physics, without DDS or robot access."""
from pathlib import Path
from types import SimpleNamespace

import mujoco
import numpy as np
import pytest

from gear_sonic.utils.hand_control.registry import deployment_for_mode
from gear_sonic.utils.mujoco_sim.base_sim import DefaultEnv
from gear_sonic.utils.mujoco_sim.configs import SimLoopConfig
from gear_sonic.utils.mujoco_sim.unitree_sdk2py_bridge import ElasticBand


ROOT = Path(__file__).resolve().parents[2]
# SONIC's nominal joint targets, used here with a static PD controller. This
# tests the handover mechanics, not learned-policy balance or tracking quality.
STANDING = ([-.312, 0, 0, .669, -.363, 0] * 2 + [0, 0, 0]
            + [.2, .2, 0, .6, 0, 0, 0] + [.2, -.2, 0, .6, 0, 0, 0])


def environment(keyframe=None, enabled=True):
    device = deployment_for_mode('inspire', 'sim')
    launch = SimLoopConfig(hand='inspire', enable_onscreen=False)
    config, _ = device.body_integration().simulation(launch.load_wbc_yaml(), launch)
    config['ROBOT_SCENE'] = str(ROOT / 'scenes/inspire/grape_grasp/scene.xml')
    config['ENABLE_ELASTIC_BAND'] = enabled
    if keyframe:
        config['INITIAL_KEYFRAME'] = keyframe
    env = DefaultEnv(config)
    commands = [SimpleNamespace(q=q, dq=0., tau=0., kp=kp, kd=kd)
                for q, kp, kd in zip(STANDING, config['MOTOR_KP'], config['MOTOR_KD'])]
    env.unitree_bridge = SimpleNamespace(
        PublishLowState=lambda obs: None, joystick=False,
        low_cmd_received=True, low_cmd=SimpleNamespace(motor_cmd=commands),
        num_body_motor=29, num_hand_motor=0, use_sensor=False,
    )
    return env


@pytest.mark.parametrize('keyframe', [None, 'grape_ready'])
def test_support_uses_scene_pose_and_reset_restores_it(keyframe):
    env = environment(keyframe)
    band = env.elastic_band
    np.testing.assert_allclose(band.point, env.mj_data.body('pelvis').xpos)
    assert band.point[2] < .81
    initial = band.point.copy()
    band.enable = False
    env.mj_data.qpos[0] += .2
    mujoco.mj_forward(env.mj_model, env.mj_data)
    env.handle_keyboard_button('9')
    env.sim_step()
    assert band.point[0] == pytest.approx(.2)
    env.reset()
    np.testing.assert_allclose(band.point, initial)
    assert band.enable and not band.releasing


@pytest.mark.parametrize('command', ['absent', 'damping', 'arms_only'])
def test_early_release_waits_for_leg_control(command):
    env = environment()
    if command == 'absent':
        env.unitree_bridge.low_cmd_received = False
    else:
        for i, motor in enumerate(env.unitree_bridge.low_cmd.motor_cmd):
            if command == 'damping' or i in env.support_leg_motor_indices:
                motor.kp = 0
    env.handle_keyboard_button('9')
    env.sim_step()
    assert env.elastic_band.enable and not env.elastic_band.releasing


def test_release_is_gradual_and_attitude_is_relative_to_scene():
    quat = np.array([np.cos(.4), 0, 0, np.sin(.4)])
    point = np.array([.4, -.3, .76])
    band = ElasticBand(point, quat)
    pose = np.r_[point, quat, np.zeros(6)]
    np.testing.assert_allclose(band.Advance(pose, .005), 0, atol=1e-12)
    pose[:3] -= .01
    full = band.Advance(pose, .005)
    band.handle_keyboard_button('9')
    first = band.Advance(pose, .005, can_release=True)
    assert first[2] > .99 * full[2]
    for _ in range(199):
        halfway = band.Advance(pose, .005)
    assert abs(halfway[2]) < 1e-9
    assert halfway[0] == pytest.approx(full[0])
    for _ in range(201):
        final = band.Advance(pose, .005)
    np.testing.assert_array_equal(final, np.zeros(6))
    assert not band.enable


def test_ground_support_reduces_initial_drop_velocity_without_obstacle_bracing():
    results = {}
    for legacy in [True, False]:
        env = environment()
        # Exclude scene obstacles from this support-only comparison. A hand
        # braced on the table can falsely make static PD look like free balance.
        model = env.mj_model
        for body in range(model.body('grape_table').id, model.nbody):
            start, count = model.body_geomadr[body], model.body_geomnum[body]
            model.geom_contype[start:start+count] = 0
            model.geom_conaffinity[start:start+count] = 0
        if legacy:
            env.elastic_band.point[:] = [0, 0, 1]
        trajectory = []
        # A static PD target is not a balancing policy. Compare the landing
        # transient; only run the new support long enough to verify full release.
        steps = 700 if legacy else 1002
        for step in range(steps):  # Production timestep: 200 Hz.
            if step == 600:
                if legacy:
                    env.elastic_band.enable = False  # Previous instantaneous release.
                else:
                    env.handle_keyboard_button('9')
            env.sim_step()
            trajectory.append(np.r_[env.mj_data.qpos[:3], env.mj_data.qvel[:3]])
        results[legacy] = np.asarray(trajectory)
        assert env.mj_data.time == pytest.approx(steps * env.sim_dt)  # No hidden fall/reset.
        assert not any(w.number for w in env.mj_data.warning)
        assert not env.elastic_band.enable
        np.testing.assert_array_equal(env.mj_data.xfrc_applied[env.band_attached_link], np.zeros(6))
    assert results[True][599, 2] > .95
    assert results[True][600:700, 5].min() < -1.
    assert .74 < results[False][599, 2] < .79
    assert results[False][600:700, 5].min() > -.1
    assert np.linalg.norm(results[False][600:700, 3:5], axis=1).max() < .03
    assert results[False][:, 2].min() > .73


def test_grape_default_start_and_initialization_do_not_sweep_hands_through_table():
    env = environment()
    model, data = env.mj_model, env.mj_data
    # This is the ordinary console path: no explicit INITIAL_KEYFRAME override.
    np.testing.assert_allclose(data.qpos, model.key('scene_start').qpos)
    commands = env.unitree_bridge.low_cmd.motor_cmd
    gains = [(c.kp, c.kd) for c in commands]
    for command in commands:
        command.kp = command.kd = 0
    hand_bodies = {i for i in range(model.nbody)
                   if any(part in model.body(i).name for part in ('inspire', 'wrist'))}
    table = model.body('grape_table').id
    for step in range(1800):
        if step == 600:
            start = data.qpos[env.body_qpos_index].copy()
            for command, (kp, kd) in zip(commands, gains):
                command.kp, command.kd = kp, kd
        if step >= 600:
            fraction = min((step-600)/600, 1.)
            for i, command in enumerate(commands):
                command.q = start[i] + fraction * (STANDING[i] - start[i])
        env.sim_step()
        for contact in data.contact:
            bodies = set(model.geom_bodyid[[contact.geom1, contact.geom2]])
            assert not (table in bodies and bodies & hand_bodies), (step, bodies)
    assert data.time == pytest.approx(9.)
    assert not any(w.number for w in data.warning)


def test_simulation_can_run_without_startup_support():
    env = environment(enabled=False)
    assert env.elastic_band is None
    env.sim_step()
