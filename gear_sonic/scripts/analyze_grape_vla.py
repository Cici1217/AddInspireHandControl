"""Offline event-level failure evidence; never connects to a controller/server."""
import argparse
import csv
import json
from pathlib import Path

import cv2
import mujoco
import numpy as np

from gear_sonic.devices.inspire.grape_metrics import assess_attempt
from gear_sonic.scripts.evaluate_grape_vla import SCENE, write_json


def analyze(path, model):
    metrics=assess_attempt(path);report=json.loads((path/'attempt.json').read_text())
    layout=json.loads((path/'model_layout.json').read_text());vr=report.get('vla_report',{})
    if not vr.get('stream_start_monotonic_ns'):return metrics
    begin=vr['stream_start_monotonic_ns'];arrays=np.load(path/'physics.npz');s=arrays['states'];contacts=arrays['contacts']
    t=(s[:,0]-begin)/1e9;active=(t>=0)&(t<30);q=s[:,slice(*report['state_columns']['qpos'])]
    hidx=layout['right_hand_qpos'];mean=q[:,hidx[2:4]].mean(axis=1)
    data=mujoco.MjData(model);gb=model.geom_bodyid;grapes=model.body('grape_bunch').id
    hand_geoms=[i for i in range(model.ngeom) if model.geom_contype[i] and
                model.body(gb[i]).name.startswith('right_inspire') and 'palm' not in model.geom(i).name]
    berry_geoms=[i for i in range(model.ngeom) if gb[i]==grapes and model.geom_contype[i]]
    frames=[json.loads(line) for line in (path/'video_frames.jsonl').read_text().splitlines()]
    frame_times=np.array([(f['state_monotonic_ns']-begin)/1e9 for f in frames])
    def evidence_time(seconds):
        j=int(np.argmin(abs(frame_times-seconds)))
        return {'task_s':float(seconds),'video_frame':int(frames[j]['frame']),
                'video_s':float(frames[j]['frame']/30),'physics_monotonic_ns':int(begin+seconds*1e9)}
    closures=[];was_open=True
    for i in np.flatnonzero(active):
        if mean[i]<.2:was_open=True
        if was_open and mean[i]>.45:
            was_open=False;data.qpos[:]=q[i];mujoco.mj_forward(model,data)
            nearest=min(mujoco.mj_geomDistance(model,data,h,g,1.,None) for h in hand_geoms for g in berry_geoms)
            event=evidence_time(t[i]);event.update(mean_index_middle_rad=float(mean[i]),nearest_finger_grape_distance_m=float(nearest))
            a=model.body('right_inspire_thumb_distal').id;b=model.body('right_inspire_index_intermediate').id
            event['grip_proxy_xyz']=((data.xpos[a]+data.xpos[b])/2).tolist()
            event['grape_com_xyz']=data.xipos[grapes].tolist()
            event['proxy_offset_from_grape_com_m']=(np.array(event['grip_proxy_xyz'])-data.xipos[grapes]).tolist()
            closures.append(event)
    actions=[]
    for line in (path/'policy_trace/events.jsonl').read_text().splitlines():
        event=json.loads(line)
        if event['event']=='action':actions.append(event)
    desired=np.array([e['desired']['right'] for e in actions],dtype=float)
    limited=np.array([e['limited']['right'] for e in actions],dtype=float)
    hand_gap=np.max(abs(desired-limited),axis=1) if len(actions) else np.array([])
    chunks=[]
    for line in (path/'vla.log').read_text(errors='replace').splitlines():
        if line.startswith('VLA_CHUNK'):
            chunks.append(float(next(field.split('=')[1] for field in line.split() if field.startswith('latency_ms='))))
    details={'trial':metrics['trial'],'status':metrics['status'],'closures':closures,
             'max_measured_index_middle_rad':float(mean[active].max()),
             'max_desired_index_middle_rad':float(desired[:,2:4].mean(axis=1).max()) if len(actions) else None,
             'hand_limiter_fraction':float(np.mean(hand_gap>.005)) if len(hand_gap) else None,
             'hand_limiter_max_rad':float(hand_gap.max()) if len(hand_gap) else None,
             'inference_latency_ms_p50_p95':np.percentile(chunks,[50,95]).tolist() if chunks else None,
             'confirmed':[],'requires_validation':[]}
    signals=np.load(path/'stage_signals.npz')
    held=signals['active'] & signals['pinch'] & ~signals['table'] & (s[:,2]==0) & (s[:,3]>=report['initial_object_bottom']+.05)
    indices=np.flatnonzero(held)
    spans=[g for g in np.split(indices,np.flatnonzero((np.diff(indices)>1) | (np.diff(t[indices])>.06))+1) if len(g)]
    details['held_above_5cm_intervals']=[{'start':evidence_time(t[g[0]]),'end':evidence_time(t[g[-1]]),
                                      'duration_s':float(t[g[-1]]-t[g[0]])} for g in spans]
    if spans and not metrics['lift']:
        longest=max(spans,key=len)
        if t[longest[-1]]-t[longest[0]]>.1:
            details['confirmed'].append({'type':'brief_grasp_lift_below_one_second',
                                        'evidence':details['held_above_5cm_intervals']})
    aq=q[active];at=t[active];qa=layout['grape_qpos'];obj=aq[:,qa:qa+7]
    displacement=np.linalg.norm(obj[:,:2]-obj[0,:2],axis=1)
    rotation=2*np.arccos(np.clip(abs(obj[:,3:7]@obj[0,3:7]),0,1))
    details['object_motion']={'maximum_xy_displacement_m':float(displacement.max()),
        'max_body_origin_rise_m':float((obj[:,2]-obj[0,2]).max()),
        'maximum_collision_bottom_rise_m':metrics['maximum_lift_m'],
        'minimum_collision_bottom_z':float(s[active,3].min()),
        'maximum_orientation_change_deg':float(np.rad2deg(rotation).max()),
        'final_body_origin_xyz':obj[-1,:3].tolist(),
        'maximum_displacement_event':evidence_time(at[int(np.argmax(displacement))])}
    if displacement.max()>.03 and not metrics['lift']:
        details['confirmed'].append({'type':'object_displaced_without_qualifying_lift',
            'evidence':details['object_motion']})
    if s[active,3].min()<report['initial_object_bottom']-.05:
        details['confirmed'].append({'type':'object_left_table_height',
            'first':evidence_time(at[int(np.flatnonzero(s[active,3]<report['initial_object_bottom']-.05)[0])])})
    if metrics['runtime_error']:
        details['confirmed'].append({'type':'runtime_cleanup_fault' if metrics['task_window_complete'] else 'runtime_interruption',
             'evidence':metrics['runtime_error'],'frames_sent':metrics['frames_sent']})
    misses=[e for e in closures if e['nearest_finger_grape_distance_m']>.015]
    if misses:details['confirmed'].append({'type':'fingers_close_away_from_grape','events':misses})
    if len(closures)>=2 and not metrics['lift']:
        details['confirmed'].append({'type':'repeated_closure_without_valid_lift','cycles':len(closures)})
    if len(actions) and desired[:,2:4].mean(axis=1).max()<.45:
        details['confirmed'].append({'type':'no_finger_closing_target_above_0.45_rad'})
    if metrics.get('hand_table_samples',0)>0:
        indices=[];max_force=0
        for row in contacts:
            sample,g1,g2=map(int,row[:3])
            if not active[sample] or row[7]<.02:continue
            names=[model.body(gb[g]).name for g in (g1,g2)]
            if 'grape_table' in names and any('inspire' in n or 'wrist' in n for n in names):
                indices.append(sample);max_force=max(max_force,float(row[7]))
        if indices:
            details['confirmed'].append({'type':'hand_table_contact','first':evidence_time(t[min(indices)]),
                'last':evidence_time(t[max(indices)]),'sample_count':len(set(indices)),
                'sampled_duration_s':len(set(indices))*.02,'maximum_single_contact_normal_force_N':max_force})
            details['requires_validation'].append('Contact alone does not prove a snag; compare intended arm targets and video before attributing failure to table blockage.')
    if not metrics['lift']:
        details['requires_validation'].append('Camera/extrinsic/appearance shift and insufficient spatial conditioning remain causal hypotheses; use controlled rollouts before claiming a model cause.')
    write_json(path/'diagnosis.json',details)
    last_time=float(t[active][-1])
    key_times=[0.,*(e['task_s'] for e in closures[:3]),last_time]
    if spans:key_times.extend(float(t[g[len(g)//2]]) for g in spans if len(g)>5)
    if len(closures)==0:key_times=[0.,5.,10.,20.,last_time]
    key_times=sorted(set(v for v in key_times if v<=last_time))
    images=[]
    for seconds in key_times:
        j=int(np.argmin(abs(frame_times-seconds)));pair=[]
        for view in ('ego','external'):
            cap=cv2.VideoCapture(str(path/(view+'.mp4')));cap.set(cv2.CAP_PROP_POS_FRAMES,frames[j]['frame']);ok,im=cap.read();cap.release()
            if not ok:continue
            im=cv2.resize(im,(480,360));cv2.putText(im,f'{view} task={seconds:.2f}s video={frames[j]["frame"]/30:.2f}s',
                (8,24),cv2.FONT_HERSHEY_SIMPLEX,.5,(0,0,255),1);pair.append(im)
        if len(pair)==2:images.append(np.hstack(pair))
    if images:cv2.imwrite(str(path/'review.jpg'),np.vstack(images))
    return metrics|{'closure_count':len(closures),'missed_closures':len(misses),
                    'latency_p95_ms':details['inference_latency_ms_p50_p95'][1] if chunks else None}


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('directory',type=Path);args=parser.parse_args()
    directory=args.directory.resolve();cv2.setNumThreads(1)
    binary=directory/'scene.mjb';model=mujoco.MjModel.from_binary_path(str(binary)) if binary.exists() else mujoco.MjModel.from_xml_path(str(SCENE))
    rows=[]
    for p in sorted((directory/'trials').glob('*/*/attempt.json')):
        rows.append(analyze(p.parent,model))
    write_json(directory/'analysis.json',rows)
    keys=['trial','status','task_window_complete','complete','touch','lift','replace','return','full',
          'closure_count','missed_closures','hand_table_samples','root_drift_m','frames_sent','latency_p95_ms','runtime_error','attempt']
    with (directory/'results.csv').open('w') as f:
        writer=csv.DictWriter(f,fieldnames=keys,extrasaction='ignore');writer.writeheader();writer.writerows(rows)
    print(json.dumps({'attempts':len(rows),'complete_task_windows':sum(r.get('task_window_complete',False) for r in rows),
                      'touch':sum(r['touch'] for r in rows),'lift':sum(r['lift'] for r in rows),'full':sum(r['full'] for r in rows)}))


if __name__=='__main__':main()
