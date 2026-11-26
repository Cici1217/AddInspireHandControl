"""Matched-state offline image/prompt probes, separate from closed-loop rates.

Run --prepare with .venv_data_collection; --render/--query with .venv_sim.
Never query the borrowed policy server while the benchmark is running.
"""
import argparse
import json
from pathlib import Path
import time
import numpy as np

from gear_sonic.scripts.evaluate_grape_vla import ROOT, PROMPT, write_json

DATASET=Path('/home/cici/projects/GrootReproucing/GR00T-WholeBodyControl/outputs/pico_grape_grasp_train_050')


def prepare(out):
    import cv2
    import pyarrow.parquet as pq
    out.mkdir(parents=True,exist_ok=False)
    modality=json.loads((DATASET/'meta/modality.json').read_text())
    names=json.loads((DATASET/'meta/info.json').read_text())['features']['observation.state']['names']
    if isinstance(names,dict):names=next(iter(names.values()))
    rows=[]
    for ep in (0,11,30):
        table=pq.read_table(DATASET/f'data/chunk-000/episode_{ep:06d}.parquet').to_pydict()
        cap=cv2.VideoCapture(str(DATASET/f'videos/chunk-000/observation.images.ego_view/episode_{ep:06d}.mp4'))
        for sec in (4,8,12):
            frame=sec*50;cap.set(cv2.CAP_PROP_POS_FRAMES,frame);ok,bgr=cap.read()
            if not ok:raise RuntimeError('source video frame unavailable')
            arrays={'real_rgb':bgr[:,:,::-1].copy(),'q':np.array(table['observation.state'][frame]),'joint_names':np.array(names)}
            for key,desc in modality['state'].items():
                arrays['state_'+key]=np.array(table[desc['original_key']][frame][desc['start']:desc['end']],dtype=np.float32)[None,None]
            for key in ('motion_token','left_hand_joints','right_hand_joints'):
                arrays['truth_'+key]=np.array(table['action.'+key][frame:frame+40],dtype=np.float32)
                arrays['history_'+key]=np.array(table['action.'+key][frame-20:frame+20],dtype=np.float32)[None]
            name=f'ep{ep:02d}_t{sec:02d}';np.savez_compressed(out/(name+'.npz'),**arrays)
            rows.append({'name':name,'episode':ep,'frame':frame,'timestamp_s':sec})
        cap.release()
    write_json(out/'manifest.json',{'dataset':str(DATASET),'cases':rows,'conditions':['real_correct','real_wrong_prompt','sim_correct'],
        'repeats':3,'limitation':'Training-set teacher-forced diagnostic, not held-out success. Synthetic grape/root pose is estimated; real-vs-sim comparison mixes visual domain and pose differences. Policy sampling RNG is uncontrolled.'})


def render(out, scene_binary):
    import mujoco
    m=mujoco.MjModel.from_binary_path(str(scene_binary));d=mujoco.MjData(m);r=mujoco.Renderer(m,480,640)
    actuated=set(m.actuator_trnid[:,0])
    try:
        for case in json.loads((out/'manifest.json').read_text())['cases']:
            path=out/(case['name']+'.npz');a=dict(np.load(path));mujoco.mj_resetDataKeyframe(m,d,m.key('scene_start').id)
            for name,q in zip(a['joint_names'],a['q']):d.qpos[m.joint(str(name)).qposadr[0]]=q
            for i in range(m.neq):
                if m.eq_type[i]!=mujoco.mjtEq.mjEQ_JOINT:continue
                ja,jb=m.eq_obj1id[i],m.eq_obj2id[i];c=m.eq_data[i,:5]
                if ja in actuated:
                    if np.any(c[2:]!=0) or c[1]==0:raise ValueError('unsupported passive coupling')
                    d.qpos[m.jnt_qposadr[jb]]=(d.qpos[m.jnt_qposadr[ja]]-c[0])/c[1]
                else:d.qpos[m.jnt_qposadr[ja]]=np.polynomial.polynomial.polyval(d.qpos[m.jnt_qposadr[jb]],c)
            mujoco.mj_forward(m,d);r.update_scene(d,camera='head_camera');a['sim_rgb']=r.render().copy()
            np.savez_compressed(path,**a)
    finally:r.close()


def query(out,port):
    from gear_sonic.utils.inference.policy_client import PolicyClient
    # Read-only process guard prevents latency interference with the benchmark.
    for p in Path('/proc').iterdir():
        if not p.name.isdigit():continue
        try:argv=(p/'cmdline').read_bytes().split(b'\0')
        except OSError:continue
        if b'gear_sonic.scripts.evaluate_grape_vla' in argv or b'gear_sonic.scripts.run_device_vla' in argv:
            raise RuntimeError('Benchmark/VLA is active; offline probe must wait')
    manifest=json.loads((out/'manifest.json').read_text());results=[];client=PolicyClient('127.0.0.1',port,timeout_ms=5000)
    actions_dir=out/'actions';actions_dir.mkdir(exist_ok=False)
    try:
        for case in manifest['cases']:
            a=np.load(out/(case['name']+'.npz'))
            history={k.removeprefix('history_'):a[k] for k in a.files if k.startswith('history_')}
            state={k.removeprefix('state_'):a[k] for k in a.files if k.startswith('state_')}
            options={'rtc_previous_actions':history,'action_horizon':40,'rtc_overlap_steps':20,'rtc_frozen_steps':5,'rtc_ramp_rate':1.}
            for repeat in range(manifest['repeats']):
                for condition in manifest['conditions']:
                    rgb=a['sim_rgb' if condition=='sim_correct' else 'real_rgb'];prompt='test data' if condition=='real_wrong_prompt' else PROMPT
                    obs={'video':{'ego_view':rgb[None,None]},'state':state,'language':{'annotation.human.task_description':[[prompt]]}}
                    start=time.monotonic();action,info=client.get_action(obs,options);elapsed=time.monotonic()-start
                    if info.get('rtc_applied') is not True:raise RuntimeError('RTC not applied in matched probe')
                    record={'case':case['name'],'condition':condition,'repeat':repeat,'latency_s':elapsed,'error_metrics':{}}
                    for key in history:
                        value=np.asarray(action.get(key,action.get('action.'+key)))[0]
                        record['error_metrics'][key+'_rmse_after_frozen']=float(np.sqrt(np.mean((value[5:]-a['truth_'+key][5:])**2)))
                    results.append(record);np.savez_compressed(actions_dir/f'{case["name"]}_{condition}_{repeat}.npz',**action)
                    write_json(out/'results.json',results)
        summary={}
        for condition in manifest['conditions']:
            subset=[r for r in results if r['condition']==condition]
            summary[condition]={key:float(np.mean([r['error_metrics'][key] for r in subset])) for key in subset[0]['error_metrics']}
        write_json(out/'summary.json',summary);print(json.dumps(summary,indent=2))
    finally:client.close()


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('directory',type=Path)
    p.add_argument('--prepare',action='store_true');p.add_argument('--render',type=Path);p.add_argument('--query',action='store_true');p.add_argument('--policy-port',type=int,default=5550)
    args=p.parse_args()
    if args.prepare:prepare(args.directory.resolve())
    elif args.render:render(args.directory.resolve(),args.render.resolve())
    elif args.query:query(args.directory.resolve(),args.policy_port)
    else:p.error('choose --prepare, --render scene.mjb, or --query')
