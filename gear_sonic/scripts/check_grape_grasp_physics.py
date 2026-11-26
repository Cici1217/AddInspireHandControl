"""Supported-base IK/PD positive control, independent of VLA and SONIC.

The grape is freely dynamic throughout. No object forces, welds, grasp helper,
or pose assignment after reset are permitted. This checks hand/object physics,
not whole-body policy success. Hand gains/effort are the deployed sim values.
"""
import argparse
import json
from pathlib import Path
import numpy as np
import mujoco
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

from gear_sonic.scripts.evaluate_grape_vla import SCENE, grape_bottom, object_layout, write_json


def run(pilot, output):
    output.mkdir(parents=True,exist_ok=False)
    a=json.loads((pilot/'attempt.json').read_text());s=np.load(pilot/'physics.npz')['states']
    t=(s[:,0]-a['vla_report']['stream_start_monotonic_ns'])/1e9
    m=mujoco.MjModel.from_xml_path(str(SCENE));m.opt.timestep=.005
    d=mujoco.MjData(m);ref=mujoco.MjData(m);_,gqa,geoms=object_layout(m)
    motors=np.array([i for i in range(m.nu) if '_inspire_' not in m.actuator(i).name])
    hand_motors=np.array([i for i in range(m.nu) if '_inspire_' in m.actuator(i).name])
    js=m.actuator_trnid[motors,0];qa=m.jnt_qposadr[js];va=m.jnt_dofadr[js]
    hjs=m.actuator_trnid[hand_motors,0];hqa=m.jnt_qposadr[hjs];hva=m.jnt_dofadr[hjs]
    arm=qa[22:29];armjs=js[22:29];palm=m.body('right_inspire_base').id
    thumb=m.body('right_inspire_thumb_distal').id;index=m.body('right_inspire_index_intermediate').id
    initial=s[np.argmin(abs(t)),7:7+m.nq].copy()
    reference=s[np.argmin(abs(t-6)),7:7+m.nq].copy()
    ref.qpos[:]=reference;mujoco.mj_forward(m,ref)
    orientation=ref.xmat[palm].reshape(3,3).copy()
    grip=(ref.xpos[thumb]+ref.xpos[index])/2
    base_target=ref.xpos[palm]+np.array([.41,-.08,.755])-grip
    seed=reference[arm].copy();bounds=m.jnt_range[armjs]
    kp=np.array([100]*12+[250]*3+[100,100,40,40,20,20,20]*2)
    kd=np.array([5]*12+[5]*3+[2,2,1,1,.5,.5,.5]*2)
    results=[];best=None
    for number,(dz,dx,closure,thumb_close) in enumerate([
        (z,x,c,th) for z in (0.,.015,-.015) for x in (0.,.02,-.02)
        for c,th in [(1.1,.4),(.85,.3)]]):
        mujoco.mj_resetDataKeyframe(m,d,m.key('scene_start').id)
        d.qpos[:gqa]=initial[:gqa];d.qvel[:]=0;mujoco.mj_forward(m,d)
        ref.qpos[:]=d.qpos
        def solve(pos):
            def residual(q):
                ref.qpos[arm]=q;mujoco.mj_kinematics(m,ref)
                return np.r_[5*(ref.xpos[palm]-pos),Rotation.from_matrix(orientation@ref.xmat[palm].reshape(3,3).T).as_rotvec(),.01*(q-seed)]
            r=least_squares(residual,seed,bounds=(bounds[:,0]+.001,bounds[:,1]-.001),max_nfev=100)
            return r.x,float(np.linalg.norm(residual(r.x)[:3])/5)
        low,error=solve(base_target+[dx,0,dz]);high,error2=solve(base_target+[dx,0,dz+.15])
        open_hand=np.array([.01,.02,.03,.05,.03,.08]);closed=np.array([closure]*4+[thumb_close,.85])
        body_start=initial[qa].copy();body_low=body_start.copy();body_high=body_start.copy()
        body_low[22:29]=low;body_high[22:29]=high
        # Replay the already collision-free initial raising path before IK.
        # A straight interpolation from the low ready hand to the pregrasp pose
        # crosses the tabletop underside and invalidates a graspability test.
        raising=[(float(stamp),s[np.argmin(abs(t-stamp)),7:7+m.nq][qa].copy(),open_hand)
                 for stamp in np.arange(0,3.01,.1)]
        waypoints=raising+[(5,body_high,open_hand),(7,body_low,open_hand),(9,body_low,closed),
                   (12,body_high,closed),(14,body_high,closed),(17,body_low,closed),
                   (19,body_low,open_hand),(21,body_high,open_hand)]
        poses=[];trace=[];contact_trace=[]
        for tick in range(4200):
            stamp=tick*m.opt.timestep;k=next((i for i,w in enumerate(waypoints[1:]) if stamp<=w[0]),len(waypoints)-2)
            t0,q0,h0=waypoints[k];t1,q1,h1=waypoints[k+1];u=np.clip((stamp-t0)/(t1-t0),0,1);u=u*u*(3-2*u)
            target=q0+(q1-q0)*u;hand=np.r_[initial[hqa[:6]],h0+(h1-h0)*u]
            d.ctrl[motors]=np.clip(kp*(target-d.qpos[qa])-kd*d.qvel[va]+d.qfrc_bias[va],m.actuator_ctrlrange[motors,0],m.actuator_ctrlrange[motors,1])
            d.ctrl[hand_motors]=np.clip(2*(hand-d.qpos[hqa])-.08*d.qvel[hva],-1.4,1.4)
            rot=Rotation.from_quat(initial[[4,5,6,3]])*Rotation.from_quat(d.qpos[[4,5,6,3]]).inv()
            d.xfrc_applied[m.body('pelvis').id,:3]=10000*(initial[:3]-d.qpos[:3])-1000*d.qvel[:3]
            d.xfrc_applied[m.body('pelvis').id,3:]=1000*rot.as_rotvec()-10*d.qvel[3:6]
            mujoco.mj_step(m,d)
            if tick%4:continue
            fingers=set();table=False;force=np.zeros(6);contacts=[]
            for ci,c in enumerate(d.contact):
                names=[m.body(m.geom_bodyid[g]).name for g in (c.geom1,c.geom2)]
                if 'grape_bunch' not in names:continue
                mujoco.mj_contactForce(m,d,ci,force)
                if force[0]<.02:continue
                other=next(n for n in names if n!='grape_bunch')
                if 'right_inspire_' in other:fingers.add(other)
                if other=='grape_table':table=True
                contacts.append([stamp,*names,float(force[0])])
            pinch=any('thumb' in n for n in fingers) and any(any(f in n for f in ('index','middle','ring','pinky')) for n in fingers)
            poses.append(d.qpos.copy());trace.append([stamp,grape_bottom(m,d,geoms),pinch,table]);contact_trace.extend(contacts)
        tr=np.array(trace);mask=(tr[:,0]>=12)&(tr[:,0]<=14)
        ok=bool(np.all(tr[mask,1]>.77)&np.all(tr[mask,2]>0)&np.all(tr[mask,3]==0))
        result={'index':number,'dz':dz,'dx':dx,'closure':closure,'thumb':thumb_close,'ik_error_m':max(error,error2),
                'lift':ok,'max_bottom_z':float(tr[:,1].max()),'min_hold_bottom_z':float(tr[mask,1].min()),
                'pinch_samples':int(tr[:,2].sum())}
        results.append(result);print(json.dumps(result),flush=True)
        write_json(output/'search.json',results)
        if best is None or result['min_hold_bottom_z']>best[0]:
            best=(result['min_hold_bottom_z'],number)
            np.savez_compressed(output/'best_physics.npz',qpos=np.array(poses),trace=tr)
            write_json(output/'best_contacts.json',contact_trace);write_json(output/'best.json',result)
        if ok:break
    write_json(output/'protocol.json',{'description':__doc__,'pilot':str(pilot),'support':'pelvis Cartesian spring; not counted as benchmark success',
                'object_mass_kg':float(m.body_mass[m.body('grape_bunch').id]),'hand_kp':2.,'hand_kd':.08,'hand_effort_Nm':1.4,
                'object_pose_assigned_after_reset':False,'success':any(r['lift'] for r in results)})


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('pilot',type=Path);parser.add_argument('output',type=Path)
    args=parser.parse_args();run(args.pilot.resolve(),args.output.resolve())
