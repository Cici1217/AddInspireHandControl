"""DDS adapter for the original decoupled WBC and independent hands.

Simulation is the default. Real mode runs on G1, like the SONIC body launcher.
This process owns only body rt/lowcmd, never a simulator or a hand controller.
"""

import argparse
from contextlib import contextmanager
import json
import os
import select
import signal
import sys
import termios
import time
import tty

import numpy as np

from decoupled_wbc.control.main.teleop.configs.configs import ControlLoopConfig
from decoupled_wbc.control.policy.interpolation_policy import InterpolationPolicy
from decoupled_wbc.control.policy.wbc_policy_factory import get_wbc_policy
from gear_sonic.utils.hand_control.registry import DEFAULT_REGISTRY, deployment_for_mode
from decoupled_wbc.control.utils.network_utils import resolve_interface

# All keys implemented by the original G1GearWbcPolicy keyboard handler.
NATIVE_BODY_KEYS = frozenset(']owsadqez12345678nm')


def runtime_config(mode, interface=None):
    # Use the original YAML gains. Its legacy real override subtracts 10 from
    # waist-pitch Kd=5, yielding negative damping; that override is not applicable.
    config = ControlLoopConfig(interface='sim', with_hands=False,
                               upper_body_joint_speed=1.).load_wbc_yaml()
    resolved, kind = resolve_interface(interface or mode)
    if kind != mode or (mode == 'real' and resolved in ('real', 'sim', 'lo', 'lo0', '127.0.0.1')):
        raise ValueError('No matching DDS interface; real mode needs the G1 internal 192.168.123.x interface')
    config.update(INTERFACE=resolved, ENV_TYPE=mode)
    for name in ('MOTOR_KP', 'MOTOR_KD'):
        gains = np.asarray(config[name], dtype=float)
        if gains.shape != (29,) or not np.isfinite(gains).all() or (gains < 0).any():
            raise ValueError(f'Invalid nonnegative G1 gains: {name}')
    return config


def release_motion_service(client, sleep=time.sleep, on_release=lambda: None):
    """Same MotionSwitcher handover as 01; called only on the operator's first ]."""
    client.SetTimeout(5.)
    client.Init()
    for _ in range(6):
        code, state = client.CheckMode()
        if code != 0 or not isinstance(state, dict) or 'name' not in state:
            raise RuntimeError(f'Cannot read G1 motion service: {code}, {state}')
        if not state['name']:
            on_release()
            return
        code, _ = client.ReleaseMode()
        if code != 0:
            raise RuntimeError('G1 motion service refused ReleaseMode')
        on_release()
        sleep(1.)
    raise RuntimeError('G1 motion service did not release control')


def feedback_values(msg):
    body_q = np.array([m.q for m in msg.motor_state[:29]])
    body_dq = np.array([m.dq for m in msg.motor_state[:29]])
    quat = np.asarray(msg.imu_state.quaternion)
    gyro = np.asarray(msg.imu_state.gyroscope)
    if (body_q.shape != (29,) or body_dq.shape != (29,) or quat.shape != (4,)
            or gyro.shape != (3,) or not np.isfinite(np.r_[body_q, body_dq, quat, gyro]).all()
            or not .9 < np.linalg.norm(quat) < 1.1):
        raise RuntimeError('Invalid G1 joint / IMU feedback')
    return body_q, body_dq, quat, gyro


def configure_sender(sender, msg):
    # 01 uses the measured robot variant, never the YAML's fixed variant code.
    sender.low_cmd.mode_machine = msg.mode_machine
    for motor in sender.low_cmd.motor_cmd[:29]:
        motor.mode = 1


def send_damping(sender, *, real=False, sleep=time.sleep):
    sender.robot_kp[:] = 0
    sender.robot_kd[:] = 8 if real else 2  # Match 01's real shutdown damping.
    zeros = np.zeros(29)
    for _ in range(10 if real else 1):
        sender.send_command(zeros, zeros, zeros)
        if real: sleep(.01)


class DecoupledController:
    """Map body feedback into the original policy; publish only its 29 body joints."""

    def __init__(self, robot, config, now):
        self.robot = robot
        if len(robot.get_joint_group_indices('lower_body')) != 15:
            raise ValueError('WBC requires legs + waist (15 joints) in lower_body')
        self.policy = get_wbc_policy('g1', robot, config, init_time=now)
        self.home = None
        self.arm_pose = 'home'
        self.mode = config.get('ENV_TYPE', 'sim')
        self.starting = False

    def start(self, body_q, now):
        # Hold the scene's arm pose, avoiding a jump to the original Dex3 pose.
        self.home = self.robot.get_configuration_from_actuated_joints(body_q)
        self.policy.upper_body_policy = InterpolationPolicy(
            init_time=now, max_change_rate=1.,
            init_values={'target_upper_body_pose': self.home[
                self.robot.get_joint_group_indices('upper_body')]},
        )
        self.policy.activate_policy()

    def set_target(self, q, now, duration=2.):
        self.policy.set_goal({
            'target_upper_body_pose': q[self.robot.get_joint_group_indices('upper_body')],
            'target_time': now + duration,
            'interpolation_garbage_collection_time': now - .04,
        })

    def arm_test(self, side, now):
        if self.home is None:
            return
        q = self.home.copy()
        for arm in (('left', 'right') if side == 'both' else (side,)):
            if arm in ('left', 'right'):
                for joint, offset in (('_shoulder_pitch_joint', -.8), ('_elbow_joint', .6)):
                    index = self.robot.dof_index(arm + joint)
                    q[index] = np.clip(q[index] + offset, self.robot.lower_joint_limits[index],
                                       self.robot.upper_joint_limits[index])
        # Preserve the measured home pose for joints outside this test.
        self.set_target(q, now)
        self.arm_pose = side

    def handle_key(self, key, body_q, now):
        if key == ']' and self.home is None:
            self.start(body_q, now)
        elif self.home is None:
            return False
        elif key in NATIVE_BODY_KEYS:
            self.policy.handle_keyboard_button(key)
        elif key in ('l', 'r', 'b', '0'):
            self.arm_test({'l': 'left', 'r': 'right', 'b': 'both', '0': 'home'}[key], now)
        elif key == 'h':
            # Convenience reset of keyboard commands; preserve arms and policy enable state.
            lower = self.policy.lower_body_policy
            lower.cmd[:] = lower.config['cmd_init']
            lower.height_cmd = lower.config['height_cmd']
            lower.roll_cmd, lower.pitch_cmd, lower.yaw_cmd = lower.config['rpy_cmd']
            lower.freq_cmd = lower.config['freq_cmd']
        else:
            return False
        return True

    def status(self):
        lower = self.policy.lower_body_policy
        return {
            'mode': self.mode,
            'starting': self.starting,
            'started': self.home is not None,
            'enabled': lower.use_policy_action,
            'policy': 'Balance' if np.linalg.norm(lower.cmd) < .05 else 'Walk',
            'velocity': lower.cmd.tolist(),
            'height': float(lower.height_cmd),
            'rpy_deg': np.rad2deg([lower.roll_cmd, lower.pitch_cmd, lower.yaw_cmd]).tolist(),
            'frequency': float(lower.freq_cmd),
            'arms': self.arm_pose,
        }

    def publish_status(self):
        print('DECOUPLED_STATE ' + json.dumps(self.status()), flush=True)

    def action(self, body_q, body_dq, quaternion, gyro, now):
        # Same observation conventions as G1Env: body actuator order, wxyz IMU.
        obs = {
            'q': self.robot.get_configuration_from_actuated_joints(body_q),
            'dq': self.robot.get_configuration_from_actuated_joints(body_dq),
            'floating_base_pose': np.r_[np.zeros(3), quaternion],
            'floating_base_vel': np.r_[np.zeros(3), gyro],
        }
        self.policy.set_observation(obs)
        q = self.robot.get_body_actuated_joints(self.policy.get_action(now)['q'])
        if q.shape != (29,) or not np.isfinite(q).all():
            raise RuntimeError('Invalid body command from decoupled WBC')
        return q


@contextmanager
def keyboard():
    settings = termios.tcgetattr(sys.stdin) if sys.stdin.isatty() else None
    try:
        if settings is not None:
            tty.setcbreak(sys.stdin.fileno())
        yield
    finally:
        if settings is not None:
            termios.tcsetattr(sys.stdin, termios.TCSADRAIN, settings)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--mode', choices=['sim', 'real'], default='sim')
    parser.add_argument('--interface', help='Defaults to loopback in sim, or the G1 internal interface in real mode')
    parser.add_argument('--hand', default='inspire')
    parser.add_argument('--hand-config')
    parser.add_argument('--device-registry', default=str(DEFAULT_REGISTRY))
    parser.add_argument('--effector-deployment')
    parser.add_argument('--check', action='store_true', help='Load model and policies, without DDS')
    parser.add_argument('--read-state', action='store_true', help='Read DDS feedback only; never release motion service or publish commands')
    args = parser.parse_args()
    device = deployment_for_mode(
        args.hand, args.mode, config_path=args.effector_deployment,
        registry_dir=args.device_registry,
        options={'waist_location': 'lower_body',
                 **({'hand_config': args.hand_config} if args.hand_config else {})},
    )
    config = runtime_config(args.mode, args.interface)
    controller = DecoupledController(device.robot_model(), config, time.monotonic())
    if args.check:
        from unitree_sdk2py.utils.crc import CRC
        CRC()  # Also verify the SDK's Git LFS shared library, without opening DDS.
        print(f"DECOUPLED_CHECK_OK: mode={args.mode} interface={config['INTERFACE']}; "
              'body 29 = Balance/Walk 15 + arms 14; hands independent; no control sent', flush=True)
        return

    from unitree_sdk2py.core.channel import ChannelFactoryInitialize, ChannelSubscriber
    from unitree_sdk2py.idl.unitree_hg.msg.dds_ import LowState_
    from decoupled_wbc.control.envs.g1.utils.command_sender import BodyCommandSender

    ChannelFactoryInitialize(config['DOMAIN_ID'], config['INTERFACE'])
    latest = None

    def feedback(msg):
        nonlocal latest
        latest = (time.monotonic(), msg)

    subscriber = ChannelSubscriber('rt/lowstate', LowState_)
    subscriber.Init(feedback, 1)
    sender = None
    active = False
    owns_control = False
    ramp_start = None
    zero = np.zeros(29)

    def stop(*_):
        raise KeyboardInterrupt

    def acquired():
        nonlocal owns_control
        owns_control = True

    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGHUP, stop)  # SSH / PTY disconnect must stop this owned controller.
    try:
        deadline = time.monotonic() + 15
        print(f"Waiting for {args.mode} rt/lowstate on {config['INTERFACE']}...", flush=True)
        while latest is None:
            if time.monotonic() > deadline:
                raise TimeoutError('No G1 feedback; check the simulator or G1 internal DDS interface')
            time.sleep(.02)
        feedback_values(latest[1])
        if args.read_state:
            print(f'DECOUPLED_CONNECTION_OK: mode={args.mode} mode_machine={latest[1].mode_machine}; '
                  '29 joints and IMU received; no control sent', flush=True)
            return
        sender = BodyCommandSender(config)
        configure_sender(sender, latest[1])
        print('DECOUPLED_READY: ] enable; o pause policy; WASD/QE velocity; z stop; '
              '1/2 height; 3..8 torso RPY; n/m frequency parameter; h reset body; '
              'l/r/b arms; 0 return arms; O or ` exit', flush=True)
        print('Velocity keys accumulate by 0.2; release does not stop. Use z to stop. '
              'The original ONNX does not consume the n/m frequency parameter.', flush=True)
        if args.mode == 'real':
            print('Real G1: keep the support harness attached. ] releases the motion service '
                  'and blends into control over 3 seconds. O stops with damping.', flush=True)
        controller.publish_status()
        with keyboard():
            next_tick = time.monotonic()
            while True:
                now = time.monotonic()
                received, msg = latest
                if now - received > .5:
                    raise TimeoutError('G1 feedback stopped')
                body_q, body_dq, quaternion, gyro = feedback_values(msg)
                configure_sender(sender, msg)
                if select.select([sys.stdin], [], [], 0)[0]:
                    keys = os.read(sys.stdin.fileno(), 128).decode()
                    if not keys:
                        return  # Closed SSH input, not a command to keep walking.
                    for key in keys:
                        if key in ('O', '`', '\x03'):
                            return
                        key = key.lower()
                        if controller.starting and key not in (']', 'o', 'z'):
                            continue
                        if args.mode == 'real' and key == ']' and not controller.policy.lower_body_policy.use_policy_action:
                            if not active:
                                from unitree_sdk2py.comm.motion_switcher.motion_switcher_client import MotionSwitcherClient
                                release_motion_service(MotionSwitcherClient(), on_release=acquired)
                            now = time.monotonic()
                            received, msg = latest
                            if now - received > .5:
                                raise TimeoutError('G1 feedback stopped during handover')
                            body_q, body_dq, quaternion, gyro = feedback_values(msg)
                            ramp_start = now
                            controller.starting = True
                        if controller.handle_key(key.lower(), body_q, now):
                            active = True
                            if key == ']':
                                print('DECOUPLED_ACTIVE: policy enabled; ' +
                                      ('real G1 takeover blending for 3 seconds' if args.mode == 'real'
                                       else 'release support with 9 in MuJoCo'), flush=True)
                            controller.publish_status()
                if active:
                    q = controller.action(body_q, body_dq, quaternion, gyro, now)
                    if controller.starting:
                        ratio = np.clip((now - ramp_start) / 3., 0., 1.)
                        q = body_q * (1. - ratio) + q * ratio
                        if ratio >= 1.:
                            controller.starting = False
                            controller.publish_status()
                    sender.send_command(q, zero, zero)
                next_tick += .02
                time.sleep(max(0., next_tick - time.monotonic()))
                next_tick = max(next_tick, time.monotonic() - .02)
    except KeyboardInterrupt:
        pass
    finally:
        try:
            if sender and (active or owns_control):
                send_damping(sender, real=args.mode == 'real')
        finally:
            if sender: sender.lowcmd_publisher_.Close()
            subscriber.Close()
        print('DECOUPLED_STOPPED', flush=True)


if __name__ == '__main__':
    main()
