"""Reproducible, loopback-only G1 grape benchmark with complete attempt evidence.

Prepare a frozen manifest first, then run each trial in a fresh subprocess.
The existing GR00T server is borrowed, never stopped. No training is launched.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import multiprocessing as mp
import os
from pathlib import Path
import signal
import shutil
import socket
import subprocess
import sys
import time
import traceback

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
SCENE = ROOT/'scenes/inspire/grape_grasp/scene.xml'
PROMPT = 'Reach for the grape, grasp and lift it once, put it down, then return the hand to its starting position'
VERSION = 'grape-eval-v1'
CRITERIA = {
    'touch': 'At least one right-hand/grape contact with normal force >= 0.02 N.',
    'lift': 'Bottom of grape collision geometry >= settled bottom + 0.05 m for >= 1 continuous second; thumb and another finger both contact >=0.02 N with opposing outward normals (dot < -0.1); no table/other-body contact; root support is off.',
    'replace': 'After valid lift, contact table and remain within 0.02 m of settled height, object linear speed < 0.05 m/s for >= 1 second, without hand contact.',
    'return': 'After valid replacement, right palm within 0.05 m of inference-start world position and right hand native6 max error <= 0.15 rad for >= 1 second.',
    'full': 'All four stages occur in order within 30 s, with no fall or active support.',
    'failure_domains': 'Task stages and runtime completeness are reported separately; infrastructure errors are retained as invalid attempts, not silently removed.',
}


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, ensure_ascii=False)+'\n')


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def source_version():
    files = [Path(__file__), ROOT/'gear_sonic/devices/inspire/inference.py',
             ROOT/'gear_sonic/devices/inspire/grape_metrics.py',
             ROOT/'gear_sonic/devices/inspire/adapter.py',
             ROOT/'gear_sonic/utils/mujoco_sim/base_sim.py',
             ROOT/'gear_sonic/utils/mujoco_sim/unitree_sdk2py_bridge.py',
             SCENE, SCENE.with_name('robot_camera.xml'), SCENE.with_name('parameters.json')]
    return {'git_head':subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),
            'files':{str(p.relative_to(ROOT)):digest(p) for p in files}}


def object_layout(m):
    bid = m.body('grape_bunch').id
    return bid, int(m.jnt_qposadr[m.joint('grape_free').id]), np.where(m.geom_bodyid == bid)[0]


def grape_bottom(m, d, geoms):
    # Grapes are collision ellipsoids. Stems/leaves are visual meshes and must
    # not influence the support/lift height definition.
    import mujoco
    ids = [g for g in geoms if m.geom_type[g] == mujoco.mjtGeom.mjGEOM_ELLIPSOID and m.geom_contype[g]]
    return min(float(d.geom_xpos[g,2]-np.linalg.norm(d.geom_xmat[g].reshape(3,3)[2]*m.geom_size[g])) for g in ids)


def set_object(m, d, trial):
    _, qa, _ = object_layout(m)
    yaw = np.deg2rad(trial['yaw_deg'])/2
    d.qpos[qa:qa+7] = [*trial['xy_m'], .722, np.cos(yaw), 0, 0, np.sin(yaw)]


def prepare(directory):
    import mujoco
    from gear_sonic.devices.inspire.policy import check_checkpoint
    directory.mkdir(parents=True, exist_ok=False)
    checkpoint = ROOT/'outputs/checkpoints/finetuned/checkpoint-11200-grape'
    audit = check_checkpoint(checkpoint)
    audit.update(prompt=PROMPT, source_version=source_version(), camera={'name':'head_camera','size':[640,480],
                 'source':'MuJoCo RGB uint8; existing JPEG string round trip preserves channel order', 'fps':30},
                 body={'mode':'low_latency', 'controller_hz':50, 'physics_hz':200},
                 rtc={'horizon':40, 'overlap':20, 'frozen':5, 'ramp_rate':1.0},
                 model_seed='Borrowed stateless server reset() does not reseed RNG; seed is uncontrolled and disclosed.',
                 checkpoint_files={p.name:{'bytes':p.stat().st_size,'mtime_ns':p.stat().st_mtime_ns,
                                    **({'sha256':digest(p)} if p.suffix=='.json' else {})}
                                   for p in checkpoint.iterdir() if p.suffix in ('.json','.safetensors')})
    write_json(directory/'audit.json',audit)
    for name in audit['source_version']['files']:
        target=directory/'source_snapshot'/name;target.parent.mkdir(parents=True,exist_ok=True)
        shutil.copy2(ROOT/name,target)
    (directory/'working-tree.patch').write_text(subprocess.check_output(['git','diff','--binary'],cwd=ROOT,text=True))
    m = mujoco.MjModel.from_xml_path(str(SCENE)); d = mujoco.MjData(m)
    m.opt.timestep = .005
    mujoco.mj_saveModel(m,str(directory/'scene.mjb'),None)
    _, qa, geoms = object_layout(m)
    renderer = mujoco.Renderer(m,480,640); renderer.enable_segmentation_rendering()
    trials = []
    try:
        for x in (.38,.41,.44):
            for y in (-.14,-.08,-.02):
                for yaw in (15,75,135):
                    trial = {'id':f't{len(trials)+1:02d}', 'xy_m':[x,y], 'yaw_deg':yaw,
                             'seed':16000+len(trials), 'duration_s':30,
                             'baseline':x==.41 and y==-.08 and yaw==15}
                    mujoco.mj_resetDataKeyframe(m,d,m.key('scene_start').id)
                    set_object(m,d,trial); initial = d.qpos.copy()
                    for _ in range(600):
                        d.qpos[:qa]=initial[:qa]; d.qvel[:m.jnt_dofadr[m.joint('grape_free').id]]=0
                        mujoco.mj_step(m,d)
                    mujoco.mj_forward(m,d)
                    renderer.update_scene(d,camera='head_camera'); seg=renderer.render()
                    visible = np.isin(seg[:,:,0],geoms)&(seg[:,:,1]==int(mujoco.mjtObj.mjOBJ_GEOM))
                    trial['preflight'] = {'settled_pose':d.qpos[qa:qa+7].tolist(),
                                          'bottom_z':grape_bottom(m,d,geoms), 'ego_pixels':int(visible.sum()),
                                          'xy_drift_m':float(np.linalg.norm(d.qpos[qa:qa+2]-initial[qa:qa+2])),
                                          'object_speed_m_s':float(np.linalg.norm(d.qvel[-6:-3]))}
                    trial['preflight']['stable_visible'] = (trial['preflight']['ego_pixels']>50 and
                        abs(trial['preflight']['bottom_z']-.72)<.005 and trial['preflight']['xy_drift_m']<.02 and
                        trial['preflight']['object_speed_m_s']<.01)
                    trials.append(trial)
    finally:
        renderer.close()
    manifest = {'version':VERSION, 'created':time.strftime('%Y-%m-%d %H:%M:%S %z'),
                'scene':str(SCENE), 'prompt':PROMPT, 'criteria':CRITERIA, 'trials':trials,
                'position_basis':'Three-by-three grid around demo FK grip proxy median (0.407,-0.077); proxies are approximate, not measured object positions.',
                'physical_grasp_positive_control':'Required before interpreting policy success; stored separately from benchmark.',
                'order':[t['id'] for t in trials]}
    write_json(directory/'manifest.json',manifest)
    print(json.dumps({'manifest':str(directory/'manifest.json'), 'preflight_ok':sum(t['preflight']['stable_visible'] for t in trials),'trials':len(trials)}),flush=True)


def render_worker(shared, stop, ready, output, camera_port):
    """Separate process keeps rendering/video encoding off the 200 Hz loop."""
    import cv2
    import mujoco
    from gear_sonic.utils.mujoco_sim.sensor_server import SensorServer, ImageMessageSchema
    cv2.setNumThreads(1)
    out = Path(output); m=mujoco.MjModel.from_xml_path(str(SCENE)); d=mujoco.MjData(m)
    renderer=mujoco.Renderer(m,480,640)
    server=SensorServer(); server.start_server(camera_port)
    writers={name:cv2.VideoWriter(str(out/(name+'.mp4')),cv2.VideoWriter_fourcc(*'mp4v'),30,(640,480))
             for name in ('ego','external')}
    if not all(w.isOpened() for w in writers.values()):
        raise RuntimeError('video writer failed')
    timing=(out/'video_frames.jsonl').open('w'); frame=0; deadline=time.monotonic()
    try:
        while not stop.is_set():
            with shared.get_lock(): values=np.array(shared[:])
            d.qpos[:]=values[:m.nq]; d.time=values[m.nq]; mujoco.mj_forward(m,d)
            images={}
            for name,camera in [('ego','head_camera'),('external','grape_side')]:
                renderer.update_scene(d,camera=camera); rgb=renderer.render().copy(); images[name]=rgb
                writers[name].write(cv2.cvtColor(rgb,cv2.COLOR_RGB2BGR))
            stamp=time.time()
            server.send_message(ImageMessageSchema({'ego_view':stamp},{'ego_view':images['ego']}).serialize())
            timing.write(json.dumps({'frame':frame,'state_monotonic_ns':int(values[m.nq+1]),'sim_time':d.time,
                                     'publish_time':stamp,'render_monotonic_ns':time.monotonic_ns()})+'\n')
            if frame==0:
                for name,rgb in images.items():cv2.imwrite(str(out/(name+'_initial.png')),rgb[:,:,::-1])
                ready.set()
            frame+=1; deadline+=1/30
            time.sleep(max(0,deadline-time.monotonic()))
            if time.monotonic()-deadline>.2:deadline=time.monotonic()
    finally:
        for w in writers.values():w.release()
        timing.close(); renderer.close(); server.stop_server()


def stop_process(p):
    if p and p.poll() is None:
        os.killpg(p.pid,signal.SIGINT)
        try:p.wait(timeout=5)
        except subprocess.TimeoutExpired:os.killpg(p.pid,signal.SIGKILL);p.wait()


def check_available():
    # Own lock prevents two evaluators. Also refuse existing GUI/G1 controllers
    # (DDS does not isolate by the ZMQ port). Never terminate another process.
    for pid in Path('/proc').iterdir():
        if not pid.name.isdigit() or int(pid.name)==os.getpid():continue
        try: argv=(pid/'cmdline').read_bytes().split(b'\0')
        except (OSError,PermissionError):continue
        if (any(a.endswith(b'/g1_deploy_onnx_ref') for a in argv[:1]) or
            b'gear_sonic.scripts.run_sim_loop' in argv or b'gear_sonic.scripts.run_device_vla' in argv):
            raise RuntimeError(f'G1 controller/simulation already running: pid={pid.name}; left untouched')
    for port in (15555,15556,15557,5561,5562):
        with socket.socket() as s:
            # Like ZMQ itself, permit a closed connection in TCP TIME_WAIT.
            # A live listener still prevents this bind (no SO_REUSEPORT).
            s.setsockopt(socket.SOL_SOCKET,socket.SO_REUSEADDR,1)
            try:s.bind(('127.0.0.1',port))
            except OSError as exc:raise RuntimeError(f'Port {port} already owned; left untouched') from exc


def reset_policy(port):
    import zmq
    from gear_sonic.utils.inference.policy_client import _pack, _unpack
    with zmq.Context() as ctx:
        with ctx.socket(zmq.REQ) as sock:
            sock.setsockopt(zmq.LINGER,0);sock.setsockopt(zmq.RCVTIMEO,5000)
            sock.connect(f'tcp://127.0.0.1:{port}')
            sock.send(_pack({'endpoint':'reset','data':{'options':{}}})); response=_unpack(sock.recv())
            if not isinstance(response,dict) or 'error' in response:raise RuntimeError(f'policy reset failed: {response}')
            return response


def run_trial(directory, trial_id, output, policy_port, *, control_reference=None,
              recorded_actions=None, disable_robot_table_contact=False):
    import fcntl
    import mujoco
    from gear_sonic.utils.hand_control.registry import deployment_for_mode
    from gear_sonic.utils.hand_control.management import DeviceLease
    from gear_sonic.utils.mujoco_sim.configs import SimLoopConfig
    from gear_sonic.utils.mujoco_sim.base_sim import DefaultEnv
    from gear_sonic.utils.mujoco_sim.unitree_sdk2py_bridge import UnitreeSdk2Bridge
    from unitree_sdk2py.core.channel import ChannelFactoryInitialize
    lock=open('/tmp/grape_vla_evaluation.lock','w');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    check_available()
    manifest=json.loads((directory/'manifest.json').read_text())
    trial=next(t for t in manifest['trials'] if t['id']==trial_id)
    if not trial['preflight']['stable_visible']:raise RuntimeError('Trial did not pass placement preflight')
    output.mkdir(parents=True,exist_ok=False)
    control = control_reference is not None or recorded_actions is not None
    if disable_robot_table_contact and not control:
        raise ValueError('Collision intervention is restricted to separate diagnostic controls')
    report={'version':VERSION,'manifest_sha256':digest(directory/'manifest.json'),'trial':trial,
            'source_version':source_version(),'complete':False,'marks':{},'policy_reset':None if control else reset_policy(policy_port),
            'rng':{'numpy_seed':trial['seed'],'policy_rng':'uncontrolled; server reset is stateless no-op'}}
    report['control_type'] = ('recorded_token_replay' if recorded_actions else 'privileged_IK') if control else 'VLA'
    report['robot_table_contact_disabled'] = disable_robot_table_contact
    if control:
        report['control_client_sha256'] = digest(ROOT/'gear_sonic/scripts/grape_sonic_control.py')
    np.random.seed(trial['seed'])
    launch=SimLoopConfig(hand='inspire',enable_onscreen=False)
    device=deployment_for_mode('inspire','sim')
    config,options=device.body_integration().simulation(launch.load_wbc_yaml(),launch)
    config['ROBOT_SCENE']=str(SCENE);config['INTERFACE']='lo'
    ChannelFactoryInitialize(0,'lo')
    e=DefaultEnv(config);m,d=e.mj_model,e.mj_data
    if disable_robot_table_contact:
        table = m.body('grape_table').id
        ids = np.flatnonzero((m.geom_bodyid == table) & (m.geom_contype != 0))
        # Robot collision geoms use bit 2; grapes use bit 1. Keep object/table
        # contact, disable robot/table contact only for this unphysical probe.
        report['table_collision_masks_before'] = [[int(g),int(m.geom_contype[g]),int(m.geom_conaffinity[g])] for g in ids]
        m.geom_conaffinity[ids] &= ~2
    set_object(m,d,trial);mujoco.mj_forward(m,d)
    e.check_fall=lambda:None  # Preserve failure trajectories; never silently reset.
    e.hand_controller=options['hand_controller_factory'](m,d);e.unitree_bridge=UnitreeSdk2Bridge(config)
    bid,qa,geoms=object_layout(m);palm=m.body('right_inspire_base').id
    body_names=[m.body(i).name for i in range(m.nbody)]
    write_json(output/'model_layout.json',{'body_names':body_names,'geom_names':[m.geom(i).name for i in range(m.ngeom)],
               'geom_body_ids':m.geom_bodyid.tolist(),'right_hand_qpos':e.right_hand_qpos_index.tolist(),
               'body_qpos':e.body_qpos_index.tolist(),'grape_qpos':qa, 'grape_body':bid})
    ctx=mp.get_context('spawn');shared=ctx.Array('d',m.nq+2);stop=ctx.Event();ready=ctx.Event()
    with shared.get_lock():shared[:]=np.r_[d.qpos,d.time,time.monotonic_ns()]
    renderer=ctx.Process(target=render_worker,args=(shared,stop,ready,str(output),15555));renderer.start()
    controller=vla=None; handles=[];rows=[];contact_rows=[];hand_targets=[]
    stage='loading';ticks=0;start=time.monotonic();report['start_monotonic_ns']=time.monotonic_ns()
    deploy=ROOT/'gear_sonic_deploy';policy=deploy/'policy/low_latency'
    controller_args=[str(deploy/'target/release/g1_deploy_onnx_ref'),'lo',str(policy/'model_decoder.onnx'),str(deploy/'reference/example'),
        '--obs-config',str(policy/'observation_config.yaml'),'--encoder-file',str(policy/'model_encoder.onnx'),
        '--planner-file',str(deploy/'planner/target_vel/V2/planner_sonic.onnx'),'--input-type','zmq_manager',
        '--zmq-host','127.0.0.1','--zmq-port','15556','--output-type','zmq','--zmq-out-port','15557',
        '--disable-crc-check','--hand','external','--logs-dir',str(output/'sonic_logs')]
    env=os.environ.copy();env['LD_LIBRARY_PATH']='/home/cici/TensorRT/lib:'+env.get('LD_LIBRARY_PATH','')
    env['OPENBLAS_NUM_THREADS']='1';env['OMP_NUM_THREADS']='1'
    deadline=start
    try:
        with DeviceLease(device,'grape_vla_evaluation') as lease:
            log=(output/'controller.log').open('w');handles.append(log)
            controller=subprocess.Popen(controller_args,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,cwd=deploy,env=env,start_new_session=True)
            lease.add_process(controller.pid);report['controller_args']=controller_args
            while time.monotonic()-start<130:
                now=time.monotonic();elapsed=now-start
                if controller.poll() is not None:raise RuntimeError(f'SONIC exited {controller.returncode}')
                if not renderer.is_alive():raise RuntimeError('render process exited')
                if ticks%20==0:
                    if control:
                        state_path=output/'current_state.json'
                        write_json(state_path.with_suffix('.tmp'),{'monotonic_ns':time.monotonic_ns(),
                                   'qpos':d.qpos.tolist(),'support_enabled':bool(e.elastic_band.enable)})
                        state_path.with_suffix('.tmp').replace(state_path)
                    controller_text=(output/'controller.log').read_text(errors='replace')
                    vla_text=(output/'vla.log').read_text(errors='replace') if vla else ''
                    if stage=='loading' and 'Init Done' in controller_text and ready.is_set():
                        args=[str(ROOT/'.venv_data_collection/bin/python'),'-u','-m','gear_sonic.scripts.run_device_vla',
                              '--target','sim','--device','inspire','--prompt',manifest['prompt'],'--execute',
                              '--policy-port',str(policy_port),'--camera-port','15555','--body-endpoint','tcp://127.0.0.1:15556',
                              '--state-endpoint','tcp://127.0.0.1:15557','--duration',str(trial['duration_s']),
                              '--trace-dir',str(output/'policy_trace')]
                        if control:
                            args=[str(ROOT/'.venv_sim/bin/python'),'-u','-m','gear_sonic.scripts.grape_sonic_control',
                                  str(output),'--state-path',str(output/'current_state.json'),'--duration',str(trial['duration_s'])]
                            args += ['--recorded-actions',str(recorded_actions)] if recorded_actions else ['--reference',str(control_reference)]
                        log=(output/'vla.log').open('w');handles.append(log)
                        vla=subprocess.Popen(args,stdin=subprocess.PIPE,stdout=log,stderr=subprocess.STDOUT,cwd=ROOT,env=env,start_new_session=True)
                        lease.add_process(vla.pid);report['vla_args']=args;stage='vla_startup'
                    elif stage=='vla_startup' and 'VLA_READY' in vla_text:
                        vla.stdin.write(b'\n');vla.stdin.flush();stage='standing'
                    elif stage=='standing' and 'VLA_STANDING' in vla_text:
                        e.handle_keyboard_button('9');stage='release';report['marks']['release_monotonic_ns']=time.monotonic_ns()
                    elif stage=='release' and (time.monotonic_ns()-report['marks']['release_monotonic_ns'])/1e9>=8:
                        if e.elastic_band.enable:raise RuntimeError('Support did not fully release')
                        if d.qpos[2]<.65:raise RuntimeError('Standing did not settle before inference')
                        report['initial_qpos']=d.qpos.tolist();report['initial_qvel']=d.qvel.tolist()
                        report['initial_object_bottom']=grape_bottom(m,d,geoms)
                        vla.stdin.write(b'\n');vla.stdin.flush();stage='inference_starting'
                    elif stage=='inference_starting' and 'VLA_STARTED' in vla_text:
                        stage='inference';report['marks']['inference_seen_monotonic_ns']=time.monotonic_ns()
                    if vla and vla.poll() is not None:
                        report['vla_returncode']=vla.returncode
                        report['complete']=vla.returncode==0 and 'VLA_COMPLETE' in vla_text
                        break
                    if ticks%200==0:print(f'{trial_id} {stage} elapsed={elapsed:.1f}s sim={d.time:.1f}s',flush=True)
                e.sim_step();ticks+=1
                with shared.get_lock():shared[:]=np.r_[d.qpos,d.time,time.monotonic_ns()]
                if ticks%4==0:
                    sample=len(rows);stamp=time.monotonic_ns()
                    rows.append(np.r_[stamp,d.time,int(e.elastic_band.enable),grape_bottom(m,d,geoms),
                                      d.xpos[palm],d.qpos,d.qvel,d.ctrl])
                    command=e.hand_controller.controller.guard.last_command
                    hand_targets.append(np.r_[command.left_q,command.right_q] if command else np.full(12,np.nan))
                    for contact_id,c in enumerate(d.contact):
                        force=np.zeros(6);mujoco.mj_contactForce(m,d,contact_id,force)
                        contact_rows.append(np.r_[sample,c.geom1,c.geom2,c.dist,c.pos,force,c.frame[:3]])
                if stage=='inference' and d.qpos[2]<.4:
                    report['task_abort']='body_fall';break
                deadline+=e.sim_dt
                time.sleep(max(0,deadline-time.monotonic()))
                # Never step physics faster to catch up a large scheduling stall.
                if time.monotonic()-deadline>.05:deadline=time.monotonic()
            else:raise TimeoutError(f'Trial startup/execution exceeded 130s in {stage}')
    except BaseException as exc:
        report['error']=f'{type(exc).__name__}: {exc}';report['traceback']=traceback.format_exc()
        print(report['traceback'],flush=True)
    finally:
        # Keep physics/gateway ticking while VLA acknowledges DISARM.
        if vla and vla.poll() is None:
            os.killpg(vla.pid,signal.SIGINT)
            until=time.monotonic()+3
            while vla.poll() is None and time.monotonic()<until:
                e.sim_step();time.sleep(e.sim_dt)
        stop_process(vla);stop_process(controller)
        stop.set();renderer.join(5)
        if renderer.is_alive():renderer.terminate();renderer.join()
        e.hand_controller.close()
        for h in handles:h.close()
        report['end_stage']=stage;report['elapsed_s']=time.monotonic()-start
        report['warnings']=[int(w.number) for w in d.warning]
        report['state_columns']={'monotonic_ns':0,'sim_time':1,'support_enabled':2,'grape_bottom':3,
            'palm_xyz':[4,7],'qpos':[7,7+m.nq],'qvel':[7+m.nq,7+m.nq+m.nv],
            'ctrl':[7+m.nq+m.nv,7+m.nq+m.nv+m.nu]}
        report['contact_columns']=['sample_index','geom1','geom2','dist','px','py','pz','normal','tangent1','tangent2','torque1','torque2','torque3','nx','ny','nz']
        np.savez_compressed(output/'physics.npz',states=np.array(rows),contacts=np.array(contact_rows),hand_targets=np.array(hand_targets))
        if (output/'vla.log').exists():
            lines=(output/'vla.log').read_text(errors='replace').splitlines()
            paths=[Path(line.removeprefix('VLA_REPORT ')) for line in lines if line.startswith('VLA_REPORT ')]
            if paths and paths[-1].exists():
                vla_report=json.loads(paths[-1].read_text());write_json(output/'vla_report.json',vla_report)
                report['vla_report']=vla_report
        write_json(output/'attempt.json',report)
        print(json.dumps({'trial':trial_id,'complete':report['complete'],'error':report.get('error'),
                          'vla_error':report.get('vla_report',{}).get('error'),'output':str(output)}),flush=True)
        lock.close()
    return report


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory',type=Path)
    parser.add_argument('--prepare',action='store_true')
    parser.add_argument('--trial')
    parser.add_argument('--all',action='store_true',help='Run the frozen 27 trials in fresh sequential processes')
    parser.add_argument('--resume',action='store_true',help='With --all, retain completed attempts and continue missing trials')
    parser.add_argument('--analyze',action='store_true')
    parser.add_argument('--attempt',default='attempt_01')
    parser.add_argument('--policy-port',type=int,default=5550)
    controls=parser.add_mutually_exclusive_group()
    controls.add_argument('--control-reference',type=Path)
    controls.add_argument('--recorded-actions',type=Path)
    parser.add_argument('--disable-robot-table-contact',action='store_true')
    args=parser.parse_args();directory=args.directory.resolve()
    if (args.control_reference or args.recorded_actions or args.disable_robot_table_contact) and not args.trial:
        parser.error('Diagnostic controls require one explicit --trial and separate output directory/attempt')
    if args.prepare:prepare(directory)
    elif args.analyze:
        from gear_sonic.devices.inspire.grape_metrics import assess_attempt
        results=[assess_attempt(p.parent) for p in sorted((directory/'trials').glob('*/*/attempt.json'))]
        write_json(directory/'results.json',results)
        print(json.dumps([{'trial':r['trial'],'status':r['status'],'touch':r['touch'],'lift':r['lift'],'full':r['full']} for r in results]),flush=True)
    elif args.all:
        from gear_sonic.devices.inspire.grape_metrics import assess_attempt
        manifest=json.loads((directory/'manifest.json').read_text());results=[]
        for trial in manifest['trials']:
            out=directory/'trials'/trial['id']/args.attempt
            if out.exists():
                if args.resume and (out/'attempt.json').exists():
                    results.append(assess_attempt(out));continue
                raise RuntimeError(f'Attempt already exists: {out}; use a new --attempt label')
            log_path=directory/(trial['id']+'_'+args.attempt+'.log')
            if log_path.exists():log_path=log_path.with_name(log_path.stem+f'_retry_{time.time_ns()}.log')
            log=log_path.open('x')
            completed=subprocess.run([sys.executable,'-u','-m',__spec__.name,str(directory),'--trial',trial['id'],
                                      '--attempt',args.attempt,'--policy-port',str(args.policy_port)],
                                     cwd=ROOT,stdout=log,stderr=subprocess.STDOUT)
            log.close()
            if not (out/'attempt.json').exists():raise RuntimeError(f'Trial process failed without report: {trial["id"]} ({completed.returncode})')
            result=assess_attempt(out);results.append(result);write_json(directory/'results.json',results)
            print(json.dumps({'trial':trial['id'],'complete':result['complete'],'touch':result['touch'],
                              'lift':result['lift'],'full':result['full'],'runtime_error':result['runtime_error']}),flush=True)
            if len(results)>=3 and all(not r['complete'] for r in results[-3:]):
                raise RuntimeError('Three consecutive interrupted attempts: inspect and fix before continuing')
            if (directory/'STOP_AFTER_CURRENT').exists():
                print('Stopped between trials by local stop marker; all completed evidence retained.',flush=True)
                break
    elif args.trial:run_trial(directory,args.trial,directory/'trials'/args.trial/args.attempt,args.policy_port,
        control_reference=args.control_reference.resolve() if args.control_reference else None,
        recorded_actions=args.recorded_actions.resolve() if args.recorded_actions else None,
        disable_robot_table_contact=args.disable_robot_table_contact)
    else:parser.error('choose --prepare, --trial tNN, --all or --analyze')


if __name__=='__main__':main()
