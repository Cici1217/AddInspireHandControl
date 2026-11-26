"""Strict ordered task stages, separate from transport/run completeness."""
from __future__ import annotations
import json
from pathlib import Path
import numpy as np


def window_is_complete(report):
    vr=report.get('vla_report',{})
    begin,end=vr.get('stream_start_monotonic_ns'),vr.get('stream_end_monotonic_ns')
    duration=report['trial']['duration_s']
    return bool(begin is not None and end is not None and (end-begin)/1e9>=duration-.02
                and vr.get('frames_sent',0)>=duration*50-1)


def sustained(t, mask, seconds, *, after=-np.inf):
    """First continuous run (sample gaps > 60 ms invalidate continuity)."""
    start=None
    for i, (stamp,valid) in enumerate(zip(t,mask)):
        if not valid or stamp<after:
            start=None
            continue
        if start is None or (i and stamp-t[i-1]>.06):start=i
        if stamp-t[start]>=seconds-1e-8:return [float(t[start]),float(stamp)]
    return None


def stages(t, *, touch, pinch, supported, table, bottom, baseline, speed, hand_contact,
           palm_distance, hand_error, fall):
    touch_event=next((float(t[i]) for i in np.flatnonzero(touch)),None)
    lift_mask=(bottom>=baseline+.05)&pinch&~supported&~fall
    lift=sustained(t,lift_mask,1.)
    replacement=sustained(t,table&(np.abs(bottom-baseline)<.02)&(speed<.05)&~hand_contact,1.,
                          after=lift[1] if lift else np.inf)
    returned=sustained(t,(palm_distance<.05)&(hand_error<=.15)&~fall,1.,
                       after=replacement[1] if replacement else np.inf)
    return {'touch':touch_event is not None, 'lift':lift is not None,'replace':replacement is not None,
            'return':returned is not None,'full':returned is not None and not np.any(fall),
            'events_s':{'touch':touch_event,'lift':lift,'replace':replacement,'return':returned},
            'maximum_lift_m':float(np.max(bottom-baseline)) if len(t) else 0.,
            'maximum_pinch_lift_m':float(np.max((bottom-baseline)[pinch])) if np.any(pinch) else None}


def assess_attempt(path):
    path=Path(path);report=json.loads((path/'attempt.json').read_text());layout=json.loads((path/'model_layout.json').read_text())
    arrays=np.load(path/'physics.npz');s=arrays['states'];contacts=arrays['contacts'];c=report['state_columns']
    vr=report.get('vla_report',{});begin=vr.get('stream_start_monotonic_ns')
    window_complete=window_is_complete(report)
    result={'trial':report['trial']['id'],'complete':report['complete'], 'task_window_complete':window_complete,
            'runtime_error':report.get('error') or vr.get('error'),
            'attempt':str(path),'source_version':report['source_version'],'frames_sent':vr.get('frames_sent',0)}
    if begin is None:
        result.update(status='invalid_before_inference',touch=False,lift=False,replace=False,**{'return':False,'full':False})
        (path/'metrics.json').write_text(json.dumps(result,indent=2)+'\n');return result
    t=(s[:,0]-begin)/1e9
    end=vr.get('stream_end_monotonic_ns',s[-1,0]);active=(t>=0)&(s[:,0]<=end)&(t<=30.)
    if not np.any(active):
        result.update(status='invalid_no_physics_in_task_window',touch=False,lift=False,replace=False,**{'return':False,'full':False})
        (path/'metrics.json').write_text(json.dumps(result,indent=2)+'\n');return result
    # On interruption the samples end at the fault; never infer a 30 s outcome.
    q=s[:,slice(*c['qpos'])];v=s[:,slice(*c['qvel'])];n=len(s);qa=layout['grape_qpos'];bid=layout['grape_body']
    body=layout['body_names'];gb=np.array(layout['geom_body_ids']);touch=np.zeros(n,bool);pinch=touch.copy();table=touch.copy()
    hand_contact=touch.copy();other_contact=touch.copy();hand_table=touch.copy();normal_force=np.zeros(n)
    opposing={};thumb=np.zeros(n,bool);finger=thumb.copy()
    for row in contacts:
        i,g1,g2=map(int,row[:3]);b1,b2=int(gb[g1]),int(gb[g2]);names=[body[b1],body[b2]];force=row[7]
        if force<.02:continue
        if bid in (b1,b2):
            other=b2 if b1==bid else b1;name=body[other]
            if name=='grape_table':table[i]=True
            if 'inspire' in name or 'wrist' in name:
                hand_contact[i]=True
                if name.startswith('right_'):
                    touch[i]=True;normal_force[i]+=force
                    digit='thumb' if 'thumb' in name else 'finger' if any(x in name for x in ('index','middle','ring','pinky')) else 'palm'
                    if digit=='thumb':thumb[i]=True
                    if digit=='finger':finger[i]=True
                    if digit in ('thumb','finger') and len(row)>=16:
                        opposing.setdefault(i,{'thumb':[],'finger':[]})[digit].append(row[13:16]*(1 if b1==bid else -1))
            else:other_contact[i]=True
        if 'grape_table' in names and any('inspire' in name or 'wrist' in name for name in names):hand_table[i]=True
    for i,ns in opposing.items():
        pinch[i]=any(float(a@b)<-.1 for a in ns['thumb'] for b in ns['finger'])
    normal_audit=contacts.ndim==2 and contacts.shape[1]>=16
    # Pilot files predating contact normals can show candidate lifts, but are
    # deliberately insufficient to certify a physical grasp.
    supported=(s[:,2]>0)|other_contact
    baseline=float(report['initial_object_bottom'])
    palm=s[:,slice(*c['palm_xyz'])];initial=int(np.flatnonzero(active)[0])
    pdist=np.linalg.norm(palm-palm[initial],axis=1)
    hidx=layout['right_hand_qpos'];herr=np.max(abs(q[:,hidx]-q[initial,hidx]),axis=1)
    speed=np.linalg.norm(v[:,-6:-3],axis=1);fall=q[:,2]<.5
    result.update(stages(t[active],touch=touch[active],pinch=pinch[active],supported=supported[active],table=table[active],
        bottom=s[active,3],baseline=baseline,speed=speed[active],hand_contact=hand_contact[active],
        palm_distance=pdist[active],hand_error=herr[active],fall=fall[active]))
    result['stages_completed_before_fault']=result['full']
    result['full']=result['full'] and window_complete
    result.update(status=('valid' if report['complete'] else 'valid_window_cleanup_fault') if window_complete else 'interrupted', contact_normals_recorded=normal_audit,
        measured_duration_s=float(t[active][-1]-t[active][0]),
        root_drift_m=float(np.max(np.linalg.norm(q[active,:2]-q[initial,:2],axis=1))),
        min_root_height_m=float(q[active,2].min()),
        hand_table_samples=int(hand_table[active].sum()),
        thumb_contact_samples=int(thumb[active].sum()), finger_contact_samples=int(finger[active].sum()),
        max_hand_grape_normal_force_N=float(normal_force[active].max()),
        actual_hz=vr.get('command_hz'),sim_feedback_projection_count=vr.get('sim_feedback_projection_count'),
        hand_limited_frames=vr.get('hand_limited_frames'),
        maximum_hand_target_error_rad=vr.get('maximum_hand_target_error_rad'))
    result['candidate_failures']=[]
    if not result['complete']:result['candidate_failures'].append(('runtime_cleanup_fault' if window_complete else 'runtime_interruption') if not report.get('task_abort') else report['task_abort'])
    if not result['touch']:result['candidate_failures'].append('no_grape_contact')
    elif not result['lift']:result['candidate_failures'].append('contact_without_valid_lift')
    elif not result['replace']:result['candidate_failures'].append('no_stable_replacement_after_lift')
    elif not result['return']:result['candidate_failures'].append('no_hand_return_after_replacement')
    if result['hand_table_samples']>10:result['candidate_failures'].append('hand_table_contact_requires_video_review')
    np.savez_compressed(path/'stage_signals.npz',t=t,active=active,touch=touch,pinch=pinch,table=table,
                        hand_table=hand_table,bottom=s[:,3],palm_distance=pdist,hand_error=herr,root_xy=q[:,:2])
    (path/'metrics.json').write_text(json.dumps(result,indent=2)+'\n')
    return result
