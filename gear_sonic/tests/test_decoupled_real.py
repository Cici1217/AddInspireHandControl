"""Real-mode contracts with fake DDS / motion service; never contact a robot."""
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import Mock
import signal
import sys

import numpy as np
import pytest

from gear_sonic.scripts import run_decoupled_wbc as runtime
from gear_sonic.scripts import prepare_decoupled_wbc as deploy


def state():
    return NS(mode_machine=7, motor_state=[NS(q=.2, dq=0.) for _ in range(29)],
              imu_state=NS(quaternion=[1.,0.,0.,0.], gyroscope=[0.,0.,0.]))


def test_real_config_preserves_positive_original_gains(monkeypatch):
    monkeypatch.setattr(runtime, 'resolve_interface', lambda _: ('eth0','real'))
    c = runtime.runtime_config('real')
    assert c['ENV_TYPE'] == 'real' and c['INTERFACE'] == 'eth0'
    assert c['MOTOR_KD'][14] == 5  # Legacy real override would incorrectly produce -5.
    assert min(c['MOTOR_KD']) >= 0
    monkeypatch.setattr(runtime, 'resolve_interface', lambda _: ('lo','real'))
    with pytest.raises(ValueError): runtime.runtime_config('real')


@pytest.mark.parametrize('bad', [float('nan'), -1.])
def test_bad_gains_rejected(monkeypatch, bad):
    monkeypatch.setattr(runtime, 'resolve_interface', lambda _: ('eth0','real'))
    monkeypatch.setattr(runtime.ControlLoopConfig, 'load_wbc_yaml',
                        lambda _: {'MOTOR_KP':[1.]*29,'MOTOR_KD':[bad]*29})
    with pytest.raises(ValueError, match='gains'): runtime.runtime_config('real')


def test_motion_switcher_tuple_protocol_and_failure():
    client = Mock()
    client.CheckMode.side_effect = [(0, {'name':'normal'}), (0, {'name':''})]
    client.ReleaseMode.return_value = (0, None)
    released = Mock()
    runtime.release_motion_service(client, sleep=lambda _:None, on_release=released)
    client.ReleaseMode.assert_called_once()
    assert released.called
    client.CheckMode.side_effect = [(0, {'name':'normal'})]
    client.ReleaseMode.return_value = (42, None)
    with pytest.raises(RuntimeError, match='refused'):
        runtime.release_motion_service(client, sleep=lambda _:None)
    client.CheckMode.side_effect = None
    client.CheckMode.return_value = (0, {'name':'normal'})
    client.ReleaseMode.return_value = (0, None)
    with pytest.raises(RuntimeError, match='did not release'):
        runtime.release_motion_service(client, sleep=lambda _:None)


@pytest.mark.parametrize('damage', ['joints','nan','quaternion'])
def test_invalid_feedback_rejected(damage):
    msg = state()
    if damage == 'joints': msg.motor_state.pop()
    if damage == 'nan': msg.motor_state[0].q = np.nan
    if damage == 'quaternion': msg.imu_state.quaternion = [0.]*4
    with pytest.raises(RuntimeError, match='feedback'): runtime.feedback_values(msg)


@pytest.fixture
def fake_robot(monkeypatch):
    import unitree_sdk2py.core.channel as channel
    import decoupled_wbc.control.envs.g1.utils.command_sender as commands
    import unitree_sdk2py.comm.motion_switcher.motion_switcher_client as motion
    clock = [0.]
    effects = NS(channel=[], publisher=[], writes=[], release=[], closed=[], signals={}, keys=[])
    msg = state()
    subscriber = NS(Init=lambda callback, _:callback(msg), Close=lambda:effects.closed.append('subscriber'))
    sender = NS(low_cmd=NS(mode_machine=5,motor_cmd=[NS(mode=0) for _ in range(35)]),
                robot_kp=np.full(29,150.), robot_kd=np.full(29,5.),
                lowcmd_publisher_=NS(Close=lambda:effects.closed.append('publisher')))
    sender.send_command = lambda q,dq,tau: effects.writes.append(
        (q.copy(),sender.robot_kp.copy(),sender.robot_kd.copy()))
    def make_sender(_):
        effects.publisher.append(True)
        return sender
    def release(client, *, on_release):
        effects.release.append(True)
        on_release()
    class Controller:
        def __init__(self,*_):
            self.starting = False
            self.policy = NS(lower_body_policy=NS(use_policy_action=False))
        def handle_key(self,key,q,now):
            effects.keys.append(key)
            if key == ']': self.policy.lower_body_policy.use_policy_action = True
            return key == ']'
        def publish_status(self): pass
        def action(self,*_): return np.ones(29)
    monkeypatch.setattr(channel,'ChannelFactoryInitialize',lambda *args:effects.channel.append(args))
    monkeypatch.setattr(channel,'ChannelSubscriber',lambda *args:subscriber)
    monkeypatch.setattr(commands,'BodyCommandSender',make_sender)
    monkeypatch.setattr(runtime,'runtime_config',lambda *args:{'DOMAIN_ID':97,'INTERFACE':'fake-g1'})
    monkeypatch.setattr(runtime,'deployment_for_mode',lambda *args,**kw:NS(robot_model=lambda:None))
    monkeypatch.setattr(runtime,'DecoupledController',Controller)
    monkeypatch.setattr(runtime,'release_motion_service',release)
    monkeypatch.setattr(motion,'MotionSwitcherClient',lambda:None)
    monkeypatch.setattr(runtime.signal,'signal',lambda sig,fn:effects.signals.update({sig:fn}))
    monkeypatch.setattr(runtime.time,'monotonic',lambda:clock[0])
    monkeypatch.setattr(runtime.time,'sleep',lambda seconds:clock.__setitem__(0,clock[0]+seconds))
    monkeypatch.setattr(runtime,'keyboard',nullcontext)
    monkeypatch.setattr(runtime.sys,'stdin',NS(fileno=lambda:0))
    monkeypatch.setattr(runtime.select,'select',lambda *args:([0],[],[]))
    effects.clock, effects.sender, effects.msg = clock, sender, msg
    return effects


@pytest.mark.parametrize('flag', ['--check','--read-state'])
def test_check_never_creates_publisher_or_releases_service(monkeypatch, fake_robot, flag, capsys):
    monkeypatch.setattr(sys,'argv',['wbc','--mode','real',flag])
    runtime.main()
    assert not fake_robot.publisher and not fake_robot.release and not fake_robot.writes
    assert bool(fake_robot.channel) == (flag == '--read-state')
    assert 'no control sent' in capsys.readouterr().out


def test_ready_without_operator_key_does_not_send_or_release(monkeypatch, fake_robot):
    monkeypatch.setattr(sys,'argv',['wbc','--mode','real'])
    monkeypatch.setattr(runtime.os,'read',lambda *args:b'')
    runtime.main()
    assert not fake_robot.writes and not fake_robot.release
    assert fake_robot.sender.low_cmd.mode_machine == 7
    assert all(m.mode == 1 for m in fake_robot.sender.low_cmd.motor_cmd[:29])
    assert all(m.mode == 0 for m in fake_robot.sender.low_cmd.motor_cmd[29:])


@pytest.mark.parametrize('termination', ['eof','hangup','stale','release_failure'])
def test_real_takeover_and_shutdown(monkeypatch, fake_robot, termination):
    monkeypatch.setattr(sys,'argv',['wbc','--mode','real'])
    inputs = iter([b']',b'w'])
    def read(*args):
        key = next(inputs,None)
        if key is not None: return key
        if termination == 'hangup': fake_robot.signals[signal.SIGHUP](signal.SIGHUP,None)
        if termination == 'stale':
            fake_robot.clock[0] += 1.
            return b'z'
        return b''
    monkeypatch.setattr(runtime.os,'read',read)
    if termination == 'release_failure':
        def fail(client, *, on_release):
            on_release()
            raise RuntimeError('RPC failed after release')
        monkeypatch.setattr(runtime,'release_motion_service',fail)
    expected = (pytest.raises(TimeoutError) if termination == 'stale' else
                pytest.raises(RuntimeError) if termination == 'release_failure' else nullcontext())
    with expected: runtime.main()
    writes = fake_robot.writes
    assert len(writes) >= 10
    for q,kp,kd in writes[-10:]:
        np.testing.assert_array_equal(kp,0)
        np.testing.assert_array_equal(kd,8)
    if termination != 'release_failure':
        np.testing.assert_allclose(writes[0][0],.2)  # Start from measured pose, not policy's 1 rad.
        assert 'w' not in fake_robot.keys  # No motion commands during takeover ramp.
        assert fake_robot.release == [True]
    assert fake_robot.closed == ['publisher','subscriber']


def test_bundle_allowlist_includes_only_independent_runtime():
    files = deploy.runtime_files()
    assert files and all(name.startswith('decoupled/') or name == 'run_decoupled_body.sh' for name in files)
    assert 'decoupled/decoupled_wbc/version.py' in files
    for name,path in files.items():
        assert path.is_file(), name
        assert '/.venv/' not in name and not name.endswith('.usd')
        with path.open('rb') as f: assert not f.read(80).startswith(b'version https://git-lfs'), name


def test_bundle_lfs_failure_preserves_previous_archive(monkeypatch,tmp_path):
    source = tmp_path/'model';source.write_text('version https://git-lfs.github.com/spec/v1\n')
    monkeypatch.setattr(deploy,'runtime_files',lambda root:{'decoupled/model':source})
    output=tmp_path/'runtime.tar.gz';output.write_bytes(b'previous working archive')
    with pytest.raises(ValueError,match='Git LFS'): deploy.build_bundle(output)
    assert output.read_bytes() == b'previous working archive'


def test_deploy_quotes_01_paths_and_runs_setup_only(monkeypatch,tmp_path):
    archive=tmp_path/'runtime.tar.gz';archive.write_bytes(b'archive')
    run=Mock();monkeypatch.setattr(deploy.subprocess,'run',run)
    deploy.deploy_bundle(archive,host='g1.example',user='unitree',port=2222,
                         body_root='/home/unitree/body with spaces')
    assert run.call_count == 2
    extract,setup=[call.args[0] for call in run.call_args_list]
    assert extract[:-1] == setup[:-1]
    assert 'BatchMode=yes' in extract and '2222' in extract
    assert "'/home/unitree/body with spaces'" in extract[-1]
    assert setup[-1] == "bash '/home/unitree/body with spaces/run_decoupled_body.sh' --setup"
