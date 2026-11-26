"""Simulation-only positive control: recorded physical grasp -> IK -> SONIC.

Uses privileged simulator qpos to correct arm tracking. It never changes the
object state or applies external forces. This is NOT a VLA evaluation result.
The VLA_* markers are the shared evaluator's startup/recording wire protocol.
"""
import argparse
from contextlib import ExitStack
import json
from pathlib import Path
import time

import mujoco
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

from gear_sonic.devices.inspire.inference import enter_ready, record_failure, limit_for_tick
from gear_sonic.devices.inspire.training.basket import ISAAC_ORDER
from gear_sonic.utils.hand_control.interface import EffectorAction
from gear_sonic.utils.hand_control.registry import deployment_for_mode
from gear_sonic.utils.inference.sonic_session import SonicSession
from gear_sonic.scripts.evaluate_grape_vla import SCENE, write_json


class GraspReference:
    def __init__(self, source):
        a=np.load(source/'best_physics.npz');raw=a['qpos'];times=a['trace'][:,0]
        # Smoothly join the high release pose to the safe raising path, then
        # traverse that path backwards. Never jump from the last pose to t=3.
        tail=[];at_three=raw[int(np.argmin(abs(times-3)))]
        for stamp in np.arange(21,30.02,.02):
            if stamp<24:
                u=(stamp-21)/3;u=u*u*(3-2*u);q=raw[-1]+(at_three-raw[-1])*u
            else:q=raw[int(np.argmin(abs(times-max(0,3-(stamp-24)*.6))))].copy()
            q[3:7]/=np.linalg.norm(q[3:7]);tail.append(q)
        self.raw=np.vstack([raw,tail]);self.times=np.arange(len(self.raw))*.02
        self.model=m=mujoco.MjModel.from_xml_path(str(SCENE));self.ref=mujoco.MjData(m);self.live=mujoco.MjData(m)
        motors=[i for i in range(m.nu) if '_inspire_' not in m.actuator(i).name]
        joints=m.actuator_trnid[motors,0];self.qa=m.jnt_qposadr[joints];self.bounds=m.jnt_range[joints]
        self.arm=self.qa[22:29];self.palm=m.body('right_inspire_base').id
        self.body=self.raw[:,self.qa].copy();self.xyz=[];self.rot=[]
        for q in self.raw:
            self.ref.qpos[:]=q;mujoco.mj_kinematics(m,self.ref)
            self.xyz.append(self.ref.xpos[self.palm].copy());self.rot.append(self.ref.xmat[self.palm].reshape(3,3).copy())
        self.xyz=np.array(self.xyz);self.rot=np.array(self.rot);self.integral=np.zeros(29);self.correction=np.zeros(29)
        self.last_error=0.;self.tracking_error=0.

    def source_time(self,t):
        return min(t,self.times[-1])

    def target(self,t,actual,measured,frame):
        f=int(np.argmin(abs(self.times-self.source_time(t))))
        desired=self.body[f].copy()
        if frame%5==0:
            m,d=self.model,self.live;d.qpos[:]=actual;mujoco.mj_kinematics(m,d)
            self.tracking_error=float(np.linalg.norm(d.xpos[self.palm]-self.xyz[f]))
            d.qpos[self.qa[12:15]]=desired[12:15]
            seed=desired[22:29].copy();pos=self.xyz[f];R=self.rot[f]
            def residual(q):
                d.qpos[self.arm]=q;mujoco.mj_kinematics(m,d)
                return np.r_[5*(d.xpos[self.palm]-pos),Rotation.from_matrix(R@d.xmat[self.palm].reshape(3,3).T).as_rotvec(),.02*(q-seed)]
            lo,hi=self.bounds[22:29,0]+.01,self.bounds[22:29,1]-.01
            solved=least_squares(residual,np.clip(seed,lo,hi),bounds=(lo,hi),max_nfev=25)
            desired[22:29]=solved.x;self.correction=desired-self.body[f]
            self.last_error=float(np.linalg.norm(residual(solved.x)[:3])/5)
        else:desired+=self.correction
        self.integral[12:]+=np.clip((desired-measured)[12:],-.2,.2)*.02*.8
        np.clip(self.integral,-.3,.3,out=self.integral)
        target=np.clip(desired+self.integral,self.bounds[:,0]+.01,self.bounds[:,1]-.01)
        indices=np.clip(np.arange(f,f+15),0,len(self.body)-1)
        q=(self.body[indices]+target-self.body[f])[:,ISAAC_ORDER].astype(np.float32)
        return q,self.last_error

    def hand(self,t):
        opened=np.array([.01,.02,.03,.05,.03,.08]);closed=np.array([1.1]*4+[.4,.85])
        if t<7:return opened
        if t<9:u=(t-7)/2
        elif t<17:u=1.
        elif t<19:u=1-(t-17)/2
        else:u=0.
        return opened+(closed-opened)*u


def run(out,source,state_path,body_endpoint,state_endpoint,duration,recorded=None):
    cfg=deployment_for_mode('inspire','sim');expert=GraspReference(source) if source else None
    replay=None
    if recorded:
        if recorded.suffix=='.npz':
            a=np.load(recorded);replay=[{'token':token,'limited':{'left':left,'right':right}} for token,left,right in zip(a['token'],a['left'],a['right'])]
        else:replay=[json.loads(line) for line in recorded.read_text().splitlines() if json.loads(line).get('event')=='action']
        if not replay:raise ValueError('No recorded token actions')
    report={'policy_type':'controlled_token_replay_NOT_VLA' if replay else 'scripted_privileged_IK_positive_control_NOT_VLA','completed':False,'frames_sent':0,
            'control_hz':50,'duration_s':duration,'hand_limited_frames':0,'maximum_hand_target_error_rad':0.,
            'reference':str(recorded or source),'object_pose_assigned_after_reset':False,'object_external_forces':False,
            'support_during_control':False,'privileged_qpos_for_tracking_correction':not bool(replay)}
    trace_dir=out/'policy_trace';trace_dir.mkdir(exist_ok=False);trace=(trace_dir/'events.jsonl').open('w')
    hand=body=None;finished=False;start=time.monotonic()
    try:
        with ExitStack() as owned:
            hand=cfg.create();owned.callback(hand.close);hand.connect()
            body=SonicSession(body_endpoint,state_endpoint,state_timeout=.25);owned.callback(body.close)
            owned.callback(lambda:body.stop() if not finished else None)
            hold=hand.seed_action(hand.get_state())
            print('VLA_READY EXPERT_ONLY 保留支撑，等待启动站立。',flush=True)
            while not enter_ready():time.sleep(.02)
            until=time.monotonic()+20
            while True:
                body.idle();body.command(planner=True);hand.send_action(hold)
                if body.feedback(required=False):break
                if time.monotonic()>until:raise TimeoutError('Expert waiting for SONIC feedback')
                time.sleep(.02)
            until=time.monotonic()+3
            while time.monotonic()<until:
                body.idle();body.feedback();hand.send_action(hold);time.sleep(.02)
            print('VLA_STANDING EXPERT_ONLY 等待仿真支撑完全释放。',flush=True)
            while not enter_ready():
                body.idle();body.feedback();hand.send_action(hold);time.sleep(.02)
            print('VLA_STARTED EXPERT_ONLY 通过 SONIC 执行 IK 参考，不调用 VLA。',flush=True)
            report['stream_start_monotonic_ns']=time.monotonic_ns();stream_start=time.monotonic();deadline=stream_start
            previous=hold;last_sent=time.monotonic_ns()
            while time.monotonic()-stream_start<duration:
                body.feedback();state=hand.get_state();state.require_fresh(time.monotonic_ns(),hand.description)
                raw=json.loads(state_path.read_text());now=time.monotonic_ns()
                if (now-raw['monotonic_ns'])/1e9>.3:raise RuntimeError('Expert privileged state stale')
                if raw['support_enabled']:raise RuntimeError('Expert must run without body support')
                frame=report['frames_sent'];elapsed=time.monotonic()-stream_start
                if replay:
                    action=replay[min(frame,len(replay)-1)];q=None;error=0.
                    # Older trace writers serialized NumPy hand scalars as
                    # numeric strings. Normalize before arithmetic/logging.
                    desired=EffectorAction({k:tuple(map(float,v)) for k,v in action['limited'].items()})
                else:
                    q,error=expert.target(elapsed,np.array(raw['qpos']),np.asarray(body.state['body_q']),frame)
                    desired=EffectorAction({'left':hold.values['left'],'right':expert.hand(elapsed)})
                limited=limit_for_tick(hand,previous,desired,last_sent,time.monotonic_ns())
                last_sent=hand.send_action(limited).submitted_monotonic_ns;previous=limited
                if replay:body.token(np.asarray(action['token'],dtype=np.float32),frame)
                else:
                    body.pose({'joint_pos':q,'joint_vel':np.gradient(q,.02,axis=0),
                               'body_quat_w':np.tile([1.,0,0,0],(15,1)).astype(np.float32),
                               'frame_index':np.arange(frame,frame+15,dtype=np.int64)},version=1)
                if frame<3:body.command(planner=False);body.pose_selected=True
                delta=max(abs(a-b) for side in ('left','right') for a,b in zip(limited.values[side],desired.values[side]))
                report['hand_limited_frames']+=int(delta>.005);report['maximum_hand_target_error_rad']=max(report['maximum_hand_target_error_rad'],float(delta))
                trace.write(json.dumps({'event':'action','monotonic_ns':now,'frame':frame,
                    'desired':{k:list(map(float,v)) for k,v in desired.values.items()},
                    'limited':{k:list(map(float,v)) for k,v in limited.values.items()},
                    'body_reference_isaac':q[0].tolist() if q is not None else None,'ik_error_m':error,
                    'token':list(map(float,action['token'])) if replay else None,
                    'actual_palm_tracking_error_m':expert.tracking_error if expert else None})+'\n')
                report['frames_sent']+=1
                if frame%50==0:print(f'EXPERT_PROGRESS frame={frame} time={elapsed:.2f} ik_error={error:.4f} tracking_error={expert.tracking_error if expert else None}',flush=True)
                deadline+=.02;time.sleep(max(0,deadline-time.monotonic()))
                if time.monotonic()-deadline>.1:raise RuntimeError('Expert control schedule stalled')
            report['stream_end_monotonic_ns']=time.monotonic_ns()
            report['command_hz']=report['frames_sent']/(time.monotonic()-stream_start)
            for frame in range(40):
                body.idle();body.feedback();hand.send_action(previous)
                if frame<3:body.command(planner=True)
                time.sleep(.02)
            body.pose_selected=False;hand.close();finished=True;report['completed']=True
            print('VLA_COMPLETE EXPERT_ONLY 物理对照执行结束。',flush=True)
    except BaseException as exc:
        record_failure(report,exc);raise
    finally:
        trace.close();report['elapsed_s']=time.monotonic()-start
        write_json(out/'expert_report.json',report);print(f'VLA_REPORT {out/"expert_report.json"}',flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('output',type=Path)
    group=p.add_mutually_exclusive_group(required=True);group.add_argument('--reference',type=Path);group.add_argument('--recorded-actions',type=Path)
    p.add_argument('--state-path',type=Path,required=True);p.add_argument('--body-endpoint',default='tcp://127.0.0.1:15556')
    p.add_argument('--state-endpoint',default='tcp://127.0.0.1:15557');p.add_argument('--duration',type=float,default=30)
    args=p.parse_args();run(args.output.resolve(),args.reference.resolve() if args.reference else None,args.state_path.resolve(),args.body_endpoint,args.state_endpoint,args.duration,
                           args.recorded_actions.resolve() if args.recorded_actions else None)
