"""Console contract and real Balance ONNX / MuJoCo physics, without robot access."""
from pathlib import Path
from types import SimpleNamespace as NS
import json
import time

import numpy as np
import pytest

from gear_sonic.utils.console.catalog import FEATURES, build_plan
from gear_sonic.utils.console.config import defaults


def test_decoupled_sim_plan_shares_body_lock():
    plan = build_plan(defaults(), 'decoupled', 'sim')
    check, scene, control = plan['steps']
    assert [s['id'] for s in plan['steps']] == ['decoupled_check', 'scene', 'decoupled']
    assert '--check' in check['argv']
    assert 'gear_sonic.scripts.run_sim_loop' in scene['argv']
    assert 'gear_sonic.scripts.run_decoupled_wbc' in control['argv']
    assert control['resources'] == ['local:body']  # Conflicts with SONIC, allows hand producer.
    assert control['depends'] == ['scene']
    assert control['ready'] == 'DECOUPLED_READY'
    assert set(']owsadqez12345678nm').issubset(control['inputs'])
    assert not any('deploy.sh' in arg for step in plan['steps'] for arg in step['argv'])
    assert [f['id'] for f in FEATURES][:3] == ['body', 'decoupled', 'hands']


def test_decoupled_real_reuses_01_connection_and_body_lock():
    c = defaults()
    c.update({'g1.ssh_host':'g1.example', 'g1.ssh_user':'robot', 'g1.ssh_port':2222,
              'g1.body_root':'/home/robot/body with space'})
    control, = build_plan(c, 'decoupled', 'real')['steps']
    body = build_plan(c, 'body', 'real')['steps'][-1]
    assert control['argv'][1] == c['g1.body_root']+'/run_decoupled_body.sh'
    assert control['launch_argv'][:-1] == body['launch_argv'][:-1]
    assert control['machine'] == 'g1'
    assert control['resources'] == body['resources'] == ['g1:body']
    assert control['depends'] == []
    assert set(']owsadqez12345678nmlrb0hO`') == set(control['inputs'])
    assert '--hand-config' not in control['argv']  # No local asset paths on G1.


@pytest.fixture
def physics():
    pytest.importorskip('onnxruntime')
    pytest.importorskip('gymnasium')
    pytest.importorskip('mujoco')
    pytest.importorskip('pinocchio')
    root = Path(__file__).resolve().parents[2]
    policies = root / 'decoupled_wbc/sim2mujoco/resources/robots/g1/policy'
    if any(p.stat().st_size < 1024 for p in policies.glob('*.onnx')):
        pytest.skip('Run git lfs pull for the original WBC ONNX models')
    from gear_sonic.utils.hand_control.registry import deployment_for_mode
    from gear_sonic.utils.mujoco_sim.configs import SimLoopConfig
    from gear_sonic.utils.mujoco_sim.base_sim import DefaultEnv
    from gear_sonic.scripts.run_decoupled_wbc import DecoupledController, ControlLoopConfig

    launch = SimLoopConfig(hand='inspire', enable_onscreen=False)
    device = deployment_for_mode('inspire', 'sim', options={'waist_location': 'lower_body'})
    config, _ = device.body_integration().simulation(launch.load_wbc_yaml(), launch)
    config.update(SIMULATE_DT=.005, PRINT_SCENE_INFORMATION=False)
    env = DefaultEnv(config)
    wbc = ControlLoopConfig(with_hands=False).load_wbc_yaml()
    motors = [NS(q=0., dq=0., tau=0., kp=kp, kd=kd)
              for kp, kd in zip(wbc['MOTOR_KP'], wbc['MOTOR_KD'])]
    env.unitree_bridge = NS(
        PublishLowState=lambda obs: None, joystick=False, low_cmd_received=True,
        low_cmd=NS(motor_cmd=motors), num_body_motor=29, num_hand_motor=0, use_sensor=False,
    )
    now = time.monotonic()
    controller = DecoupledController(device.robot_model(), wbc, now)
    home = env.prepare_obs()['body_q'].copy()
    return env, motors, controller, now, home


def test_balance_free_standing_with_independent_arm_targets(physics):
    env, motors, controller, now, home = physics
    controller.start(home, now)
    positions, heights, tilts = [], [], []
    for frame in range(1000):  # 20 seconds of physics, 50 Hz policy / 200 Hz simulation.
        t = now + frame * .02
        if frame == 100:
            env.handle_keyboard_button('9')
        if frame in (350, 600, 800):
            controller.arm_test({350: 'left', 600: 'right', 800: 'home'}[frame], t)
        obs = env.prepare_obs()
        command = controller.action(obs['body_q'], obs['body_dq'],
                                    obs['floating_base_pose'][3:], obs['floating_base_vel'][3:], t)
        if frame == 0:
            np.testing.assert_allclose(command[15:], home[15:], atol=1e-6)
        for motor, target in zip(motors, command):
            motor.q = float(target)
        for _ in range(4):
            env.sim_step()
        positions.append(env.mj_data.qpos[env.body_qpos_index].copy())
        if frame > 250:
            heights.append(env.mj_data.qpos[2])
            quat = env.mj_data.qpos[3:7]
            tilts.append(np.arccos(np.clip(1 - 2 * (quat[1]**2 + quat[2]**2), -1, 1)))
    assert not env.elastic_band.enable
    assert min(heights) > .65
    assert max(tilts) < np.deg2rad(10)
    positions = np.array(positions)
    assert np.isfinite(positions).all()
    assert positions[550, 15] < positions[300, 15] - .6  # Left shoulder actually moved.
    assert positions[780, 22] < positions[300, 22] - .6  # Right shoulder actually moved.
    np.testing.assert_allclose(positions[-1, 15:], positions[300, 15:], atol=.08)


def test_original_keyboard_commands_pause_resume_and_arms(physics):
    _, _, controller, now, home = physics
    assert not controller.handle_key('w', home, now)
    controller.handle_key(']', home, now)
    for key, axis, value in [('w',0,.2),('s',0,-.2),('a',1,.2),('d',1,-.2),('q',2,.2),('e',2,-.2)]:
        controller.handle_key(key, home, now)
        assert controller.status()['policy'] == 'Walk'
        assert controller.status()['velocity'][axis] == pytest.approx(value)
        controller.handle_key('z', home, now)
        assert controller.status()['policy'] == 'Balance'
    controller.handle_key('w', home, now)
    controller.handle_key('w', home, now)
    assert controller.status()['velocity'][0] == pytest.approx(.4)
    controller.handle_key('b', home, now)
    assert controller.status()['velocity'][0] == pytest.approx(.4)  # Arm goals preserve walking.
    controller.handle_key('o', home, now)
    assert not controller.status()['enabled']
    measured = home.copy();measured[15] += .1
    controller.handle_key(']', measured, now)
    assert controller.status()['enabled']
    np.testing.assert_allclose(controller.robot.get_body_actuated_joints(controller.home), home)
    controller.handle_key('h', home, now)
    for key, expected in [('1',.84),('2',.64)]:
        controller.handle_key(key, home, now)
        assert controller.status()['height'] == pytest.approx(expected)
        controller.handle_key('h', home, now)
    for key, axis, degrees in [('3',0,-10),('4',0,10),('5',1,-10),('6',1,10),('7',2,-10),('8',2,10)]:
        controller.handle_key(key, home, now)
        assert controller.status()['rpy_deg'][axis] == pytest.approx(degrees)
        controller.handle_key('h', home, now)
    for key, expected in [('n',1.),('m',.85)]:  # Original N has a 1.0 floor.
        controller.handle_key(key, home, now)
        assert controller.status()['frequency'] == pytest.approx(expected)
        controller.handle_key('h', home, now)


def test_walk_turn_stop_and_both_arms_in_physics(physics):
    env, motors, controller, now, home = physics
    controller.handle_key(']', home, now)
    events = {250:'w',450:'b',600:'z',700:'s',1000:'z',1100:'a',1400:'z',1500:'d',
              1800:'z',1900:'q',2200:'z',2300:'e',2600:'z',2700:'0'}
    states = []
    for frame in range(3000):
        t = now + frame*.02
        if frame == 100: env.handle_keyboard_button('9')
        if frame in events: controller.handle_key(events[frame], home, t)
        obs = env.prepare_obs()
        command = controller.action(obs['body_q'], obs['body_dq'], obs['floating_base_pose'][3:], obs['floating_base_vel'][3:], t)
        for motor, target in zip(motors, command): motor.q = float(target)
        for _ in range(4): env.sim_step()
        states.append(env.mj_data.qpos[:7].copy())
        if frame > 250:
            assert not env.elastic_band.enable  # A fall/reset must not be mistaken for recovery.
    states = np.array(states)
    assert np.isfinite(states).all()
    assert states[250:,2].min() > .60
    assert states[590,0] - states[250,0] > .3  # Forward actually moved.
    assert states[990,0] - states[700,0] < -.3
    assert states[1390,1] - states[1100,1] > .3
    assert states[1790,1] - states[1500,1] < -.3
    yaw = np.unwrap(2*np.arctan2(states[:,6],states[:,3]))
    assert yaw[2190] - yaw[1900] > .5
    assert yaw[2590] - yaw[2300] < -.5
    assert controller.status()['policy'] == 'Balance'
    assert np.linalg.norm(states[-1,:2]-states[-100,:2]) < .08


def test_console_retains_decoupled_state_across_pty_chunks(tmp_path):
    from gear_sonic.utils.console.runner import Job
    job = Job('test','plan',{'id':'decoupled'},tmp_path/'log',NS(pid=0),-1)
    message = 'DECOUPLED_STATE '+json.dumps({'started':True,'enabled':False,'policy':'Walk','velocity':[.2,0,0]})+'\r\n'
    for cut in (message[:8],message[8:33],message[33:]): job.read_sonic(cut)
    assert job.decoupled['policy'] == 'Walk'
    assert not job.decoupled['enabled']
    job.read_sonic('DECOUPLED_STATE invalid\n')
    assert job.decoupled['velocity'] == [.2,0,0]
