"""Rebuild the editable grape scene: .venv_sim/bin/python scenes/inspire/grape_grasp/build_scene.py."""
import json
import math
from pathlib import Path
import re
import shutil
import xml.etree.ElementTree as ET

import cv2
import mujoco
import numpy as np


HERE = Path(__file__).resolve().parent
ASSETS = HERE / 'assets'
MESH_PREFIX = '../../../../../scenes/inspire/grape_grasp/assets/'


def numbers(values):
    return ' '.join(f'{float(v):.8g}' for v in values)


def element(parent, tag, **attrs):
    return ET.SubElement(parent, tag, {k: numbers(v) if isinstance(v, (list, tuple, np.ndarray)) else str(v)
                                      for k, v in attrs.items()})


def write_obj(name, vertices, faces, uv=None):
    lines = ['# Procedural geometry for the grape demo reconstruction.']
    lines += ['v ' + numbers(v) for v in vertices]
    if uv is not None:
        lines += ['vt ' + numbers(v) for v in uv]
    for face in faces:
        lines.append('f ' + ' '.join(f'{i+1}/{i+1}' if uv is not None else str(i+1) for i in face))
    (ASSETS / name).write_text('\n'.join(lines) + '\n')


def tabletop(asset, body, cfg):
    """Use convex strips for contact so MuJoCo does not fill the concave front edge."""
    width, depth, thick = cfg['width_m'], cfg['depth_m'], cfg['thickness_m']
    radius, cutout = cfg['corner_radius_m'], cfg['front_cutout_m']
    ys = np.linspace(-width / 2, width / 2, 49)
    def edges(y):
        corner = radius - math.sqrt(max(0, radius**2 - max(0, abs(y) - (width/2-radius))**2))
        return -depth/2 + corner + cutout * (1-(2*y/width)**2)**2, depth/2-corner
    vertices, uv, faces, rim_v, rim_f = [], [], [], [], []
    for y in ys:
        front, back = edges(y)
        vertices.extend([(front, y, 0), (back, y, 0)])
        uv.extend([(front/depth+.5, y/width+.5), (back/depth+.5, y/width+.5)])
    for i in range(len(ys)-1):
        a, b, c, d = 2*i, 2*i+1, 2*i+2, 2*i+3
        faces.extend([(a, b, d), (a, d, c)])
        # All eight vertices define a single convex, thin contact prism.
        points = [vertices[j] for j in [a,b,d,c]]
        prism = [(*v[:2], z) for z in [-thick, 0] for v in points]
        element(asset, 'mesh', name=f'table_contact_{i:02}', vertex=np.ravel(prism))
        element(body, 'geom', name=f'table_surface_{i:02}', type='mesh', mesh=f'table_contact_{i:02}',
                **{'class':'support'}, group='3', rgba=[0,0,0,0])
    # Close the perimeter with a dark, thin edge band and bottom face.
    outline = [vertices[i] for i in range(0,len(vertices),2)] + [vertices[i] for i in range(len(vertices)-1,0,-2)]
    for p in outline:
        rim_v.extend([(*p[:2], -.001), (*p[:2], -thick)])
    for i in range(len(outline)):
        a, b = 2*i, 2*((i+1)%len(outline))
        rim_f.extend([(a,b,a+1),(b,b+1,a+1)])
    write_obj('table_top.obj', vertices, faces, uv)
    write_obj('table_edge.obj', rim_v, rim_f)
    for name, file, mat in [('table_top','table_top.obj','light_wood'),('table_edge','table_edge.obj','dark_edge')]:
        element(asset,'mesh',name=name,file=MESH_PREFIX+file,inertia='shell')
        element(body,'geom',name=name,type='mesh',mesh=name,material=mat,contype='0',conaffinity='0',group='1')
    # Copy the concave top triangles to the underside; visual only.
    write_obj('table_bottom.obj', [(x,y,-thick) for x,y,_ in vertices], [tuple(reversed(f)) for f in faces], uv)
    element(asset,'mesh',name='table_bottom',file=MESH_PREFIX+'table_bottom.obj',inertia='shell')
    element(body,'geom',type='mesh',mesh='table_bottom',material='light_wood',contype='0',conaffinity='0',group='1')


def textures():
    # Reuse existing project procedural textures; do not depend on external files at runtime.
    for name in ['fabric.png', 'carpet.png']:
        shutil.copyfile(HERE.parent/'basket_chair/assets'/name, ASSETS/name)
    fabric=cv2.imread(str(ASSETS/'fabric.png')).astype(np.float32)
    yy,xx=np.mgrid[:fabric.shape[0],:fabric.shape[1]]
    weave=((xx//28+yy//28)%2)*2-1
    fabric=np.clip(fabric*1.22+weave[...,None]*3,0,255).astype(np.uint8)
    cv2.imwrite(str(ASSETS/'fabric.png'),fabric)
    rng = np.random.default_rng(41)
    h, w = 512, 1024
    yy, xx = np.mgrid[:h,:w]
    grain = cv2.GaussianBlur(rng.normal(0,1,(h,w)).astype(np.float32),(151,3),0)
    grain = grain / max(float(grain.std()),1e-6)
    wave = np.sin(yy*.36 + .5*np.sin(xx/140)) + .3*np.sin(yy*1.7+xx/350)
    rgb = np.array([180,146,109])[None,None,:] + (.8*grain+.5*wave)[...,None]
    cv2.imwrite(str(ASSETS/'wood.png'), cv2.cvtColor(np.uint8(np.clip(rgb,0,255)),cv2.COLOR_RGB2BGR))


def grapes(asset, world, cfg, table_height):
    rng = np.random.default_rng(6)
    points = []
    # Horizontal tapered bunch, about 17 x 10 x 7 cm; individual contact berries.
    for x, count, spread in [(-.052,3,.027),(-.026,4,.034),(0,4,.033),(.026,3,.025),(.050,2,.015),(.072,1,0)]:
        for y in np.linspace(-spread,spread,count):
            r = rng.uniform(.0135,.0155)
            points.append((x+rng.uniform(-.002,.002), y, r, r))
    for x,count,spread in [(-.046,2,.014),(-.020,3,.025),(.006,3,.023),(.032,2,.012),(.057,1,0)]:
        for y in np.linspace(-spread,spread,count):
            r=rng.uniform(.013,.0155)
            points.append((x,y,.037+rng.uniform(-.002,.002),r))
    for x,y in [(-.03,0),(-.004,-.009),(.02,0)]:
        points.append((x,y,.055,.014))
    body=element(world,'body',name='grape_bunch',pos=[*cfg['center_xy_m'],table_height+cfg['spawn_clearance_m']],
                 euler=[0,0,math.radians(cfg['yaw_deg'])])
    element(body,'freejoint',name='grape_free')
    # Mass is a configurable assumption, distributed only over berries.
    for i,(x,y,z,r) in enumerate(points):
        color=np.array([.55,.61,.29])+rng.uniform(-.04,.04,3)
        element(body,'geom',name=f'grape_berry_{i:02}',type='ellipsoid',pos=[x,y,z],size=[r,r*.95,r],
                rgba=[*color,1],material='grape_skin',mass=cfg['mass_kg']/len(points),
                **{'class':'fruit'},friction=[cfg['sliding_friction'],.006,.0004])
    # Thin stem and two dark leaves, visible in the reference photos.
    for i,(p,q) in enumerate([((-.086,0,.025),(.055,0,.034)),((-.06,0,.025),(-.073,.035,.018)),
                             ((-.066,0,.028),(-.09,-.028,.016))]):
        element(body,'geom',name=f'grape_stem_{i}',type='capsule',fromto=[*p,*q],size='.002',
                material='stem',mass='0',contype='0',conaffinity='0',group='1')
    for i,(cx,cy,angle) in enumerate([(-.071,.037,.5),(-.087,-.026,-.6)]):
        vertices=[(cx,cy,.019)]
        for j in range(30):
            t=2*math.pi*j/30;rad=1+.15*math.cos(5*t)
            x,y=.028*math.cos(t)*rad,.019*math.sin(t)*rad
            vertices.append((cx+x*math.cos(angle)-y*math.sin(angle),cy+x*math.sin(angle)+y*math.cos(angle),.012+.003*math.cos(2*t)))
        faces=[(0,j+1,(j+1)%30+1) for j in range(30)]
        # Double sided with slight thickness, so leaves are visible from both sides.
        vertices += [(x,y,z-.0005) for x,y,z in vertices]
        faces += [(a+31,c+31,b+31) for a,b,c in faces[:]]
        file=f'grape_leaf_{i}.obj';write_obj(file,vertices,faces)
        element(asset,'mesh',name=f'grape_leaf_{i}',file=MESH_PREFIX+file)
        element(body,'geom',name=f'grape_leaf_{i}',type='mesh',mesh=f'grape_leaf_{i}',material='leaf',mass='0',
                contype='0',conaffinity='0',group='1')
    return body


def camera(world,name,pos,target,fovy):
    z=np.array(pos)-target;z=z/np.linalg.norm(z)
    x=np.cross([0,0,1],z);x=x/np.linalg.norm(x);y=np.cross(z,x)
    element(world,'camera',name=name,pos=pos,xyaxes=[*x,*y],fovy=fovy)


def main():
    cfg=json.loads((HERE/'parameters.json').read_text());ASSETS.mkdir(exist_ok=True);textures()
    # MJCF includes cannot override an included camera. Regenerate a scene-local
    # copy, preserving source notices and changing only this one camera element.
    source=HERE.parents[2]/'gear_sonic/devices/inspire/assets/g1_29dof_rh56dfx.xml'
    cam=cfg['head_camera']
    camera_xml=f'<camera name="head_camera" pos="{numbers(cam["torso_position_m"])}" euler="{numbers(cam["euler_rad"])}" fovy="{cam["fovy_deg"]}" />'
    robot,count=re.subn(r'<camera name="head_camera"[^>]*/>',lambda _:camera_xml,source.read_text())
    if count!=1:
        raise ValueError('Expected exactly one head_camera in the registered robot model')
    (HERE/'robot_camera.xml').write_text('<!-- Generated by build_scene.py; only head_camera differs from the device model. -->\n'+robot)
    root=ET.Element('mujoco',model='G1 Inspire grape grasp from 50 real demos')
    root.append(ET.Comment('Generated by build_scene.py from parameters.json; all metric scene dimensions are estimates.'))
    element(root,'include',file='robot_camera.xml')
    element(root,'compiler',meshdir='../../../gear_sonic/devices/inspire/assets/meshes')
    element(root,'option',timestep='.001',integrator='implicitfast',cone='elliptic',impratio='5')
    element(root,'statistic',center=[.35,0,.8],extent='1.7')
    visual=element(root,'visual');element(visual,'global',offwidth='1280',offheight='960',azimuth='145',elevation='-22')
    element(visual,'quality',shadowsize='4096',offsamples='4')
    element(visual,'headlight',diffuse=[.40,.40,.40],ambient=[.35,.35,.35],specular=[.08,.08,.08])
    default=element(root,'default')
    for name,condim in [('support',3),('fruit',6)]:
        cls=element(default,'default',**{'class':name})
        element(cls,'geom',contype='1',conaffinity='3',condim=str(condim),friction=[.8,.006,.0004],solref=[.008,1],solimp=[.95,.99,.001])
    asset=element(root,'asset')
    element(asset,'texture',type='skybox',builtin='gradient',rgb1=[.22,.23,.25],rgb2=[.12,.13,.15],width='512',height='3072')
    for name,file,repeat in [('screen_fabric','fabric.png',[1,3]),('carpet','carpet.png',[8,8]),('light_wood','wood.png',[1,1])]:
        element(asset,'texture',name=name,type='2d',file='assets/'+file)
        element(asset,'material',name=name,texture=name,texrepeat=repeat,specular='.08',shininess='.12')
    for name,color,spec in [('dark_edge',[.06,.065,.06,1],.15),('steel',[.43,.46,.48,1],.55),
                             ('screen_frame',[.58,.55,.43,1],.12),('wheel',[.035,.038,.035,1],.12),
                             ('grape_skin',[1,1,1,1],.4),('stem',[.30,.35,.08,1],.1),('leaf',[.15,.25,.17,1],.08)]:
        element(asset,'material',name=name,rgba=color,specular=spec,shininess='.25')
    world=element(root,'worldbody')
    element(world,'light',pos=[-.4,-.2,2.8],dir=[.25,.1,-1],diffuse=[.65,.64,.60],castshadow='false')
    element(world,'light',pos=[.3,1.5,2.3],dir=[0,-1,-1],diffuse=[.30,.32,.35],castshadow='false')
    element(world,'geom',name='floor',type='plane',size=[3,3,.02],material='carpet',**{'class':'support'})
    table=cfg['table'];height=table['top_height_m']
    body=element(world,'body',name='grape_table',pos=[*table['center_xy_m'],height]);tabletop(asset,body,table)
    for side in [-1,1]:
        y=side*(table['width_m']/2-.065)
        for x in [-.13,.14]:
            base_x=x+math.copysign(.055,x)
            element(body,'geom',name=f'table_leg_{side}_{x}',type='capsule',fromto=[x,y,-.027,base_x,y,-height+.065],size='.013',material='steel',**{'class':'support'})
            element(body,'geom',type='cylinder',pos=[base_x,y,-height+.026],size=[.026,.012],euler=[math.pi/2,0,0],material='wheel',**{'class':'support'})
        element(body,'geom',type='capsule',fromto=[-.18,y,-height+.12,.19,y,-height+.12],size='.011',material='steel',**{'class':'support'})
    element(body,'geom',type='capsule',fromto=[.13,-.33,-.06,.13,.33,-.06],size='.012',material='steel',**{'class':'support'})
    screen=cfg['screen'];h=screen['height_m'];gap=screen['bottom_gap_m']
    for i,(p,q) in enumerate(zip(screen['hinges_xy_m'],screen['hinges_xy_m'][1:])):
        p,q=np.array(p),np.array(q);center=(p+q)/2;length=float(np.linalg.norm(q-p));theta=math.atan2(*(q-p)[::-1])
        b=element(world,'body',name=f'folding_screen_{i}',pos=[*center,gap+h/2],euler=[0,0,theta])
        element(b,'geom',type='box',size=[length/2,screen['thickness_m']/2,h/2],material='screen_fabric',**{'class':'support'})
        for x in [-length/2,length/2]:
            element(b,'geom',type='capsule',fromto=[x,0,-h/2,x,0,h/2],size='.007',material='screen_frame',**{'class':'support'})
        for z in [-h/2,h/2]:
            element(b,'geom',type='capsule',fromto=[-length/2,0,z,length/2,0,z],size='.006',material='screen_frame',**{'class':'support'})
    grapes(asset,world,cfg['grapes'],height)
    camera(world,'grape_overview',[-1.55,2.1,1.65],[.42,0,.80],48)
    camera(world,'grape_side',[-.1,2.3,1.18],[.40,0,.73],47)
    camera(world,'grape_detail',[-.02,-.65,1.05],[.41,-.08,.75],40)
    path=HERE/'scene.xml';ET.indent(root,space='  ');ET.ElementTree(root).write(path,encoding='unicode')
    # A real starting joint pose for previews/--initial-keyframe; controllers remain unchanged.
    model=mujoco.MjModel.from_xml_path(str(path));data=mujoco.MjData(model)
    ready=json.loads((HERE/'reference_fit.json').read_text())['ready_pose']
    for name,value in zip(ready['joint_names'],ready['joint_positions']):
        data.qpos[model.joint(name).qposadr[0]]=value
    actuated=set(int(j) for j in model.actuator_trnid[:,0])
    for i in range(model.neq):
        if model.eq_type[i]==mujoco.mjtEq.mjEQ_JOINT:
            a,b=model.eq_obj1id[i],model.eq_obj2id[i]
            coeff=model.eq_data[i,:5]
            if a in actuated:
                # Inspire places the driven joint on the left of several
                # equalities. Initialize its passive partner from the measured
                # angle, rather than replacing the measured angle with zero.
                if b in actuated or coeff[1]==0 or np.any(coeff[2:]!=0):
                    raise ValueError('Cannot initialize this active joint coupling')
                data.qpos[model.jnt_qposadr[b]]=(data.qpos[model.jnt_qposadr[a]]-coeff[0])/coeff[1]
            else:
                q=data.qpos[model.jnt_qposadr[b]]
                data.qpos[model.jnt_qposadr[a]]=sum(coeff[k]*q**k for k in range(5))
    mujoco.mj_forward(model,data)
    bottoms=[]
    for side in ['left','right']:
        b=model.body(side+'_ankle_roll_link').id
        for g in range(model.body_geomadr[b],model.body_geomadr[b]+model.body_geomnum[b]):
            if model.geom_type[g]==mujoco.mjtGeom.mjGEOM_BOX:
                bottoms.append(data.geom_xpos[g,2]-np.abs(data.geom_xmat[g].reshape(3,3)[2])@model.geom_size[g])
    data.qpos[2]-=min(bottoms)
    keyframe=element(root,'keyframe')
    # The simulator opts into this startup key by name. Starting from all-zero
    # arm joints sweeps the open hands through the nearby table during INIT.
    element(keyframe,'key',name='scene_start',qpos=data.qpos)
    element(keyframe,'key',name='grape_ready',qpos=data.qpos)
    ET.indent(root,space='  ');ET.ElementTree(root).write(path,encoding='unicode')
    with path.open('a') as f:f.write('\n')
    print(path)


if __name__=='__main__':
    main()
