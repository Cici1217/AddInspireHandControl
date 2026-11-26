"""RialTo USD -> official MuJoCo USD decoder -> explicit convex collisions -> MJCF.

Conversion runs offline with mujoco-usd 4.0. The resulting MJCF is compiled by
G1's selected simulation Python before it is published to the scene library.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import xml.etree.ElementTree as ET
import zipfile

from .configuration import scene_name


def _normalize_usd(source, output):
    from pxr import Usd, UsdGeom, UsdPhysics, UsdShade

    stage = Usd.Stage.Open(str(source))
    if not stage:
        raise ValueError("无法打开 USD 场景")
    axis = str(UsdGeom.GetStageUpAxis(stage))
    meters = UsdGeom.GetStageMetersPerUnit(stage)
    if not math.isclose(meters, 1.0):
        raise ValueError("请先在 RialTo 中将场景单位校正为米")
    # RialTo tags the whole World as one articulation. Its static background must
    # not become the floating root of that articulation in the USD decoder.
    root = stage.GetPrimAtPath("/World")
    if root:
        root.RemoveAPI(UsdPhysics.ArticulationRootAPI)
    masses, rigid_paths = {}, []
    for prim in stage.Traverse():
        if prim.IsA(UsdPhysics.Joint):
            raise ValueError("当前桌面导出仅支持固定背景与独立刚体；带关节物体请保留 USDZ 使用 Isaac Sim")
        if prim.GetRelationship("material:binding"):
            UsdShade.MaterialBindingAPI.Apply(prim)
        if prim.HasAPI(UsdPhysics.RigidBodyAPI):
            body = UsdPhysics.RigidBodyAPI(prim)
            if body.GetKinematicEnabledAttr().Get():
                raise ValueError("当前桌面导出不支持运动学驱动物体，请使用固定背景或动态刚体")
            if body.GetRigidBodyEnabledAttr().Get():
                rigid_paths.append(str(prim.GetPath()))
                mass = UsdPhysics.MassAPI(prim).GetMassAttr().Get()
                if mass is None or not math.isfinite(mass) or mass <= 0:
                    raise ValueError(f"动态物体必须设置正质量：{prim.GetPath()}")
                masses[str(prim.GetPath())] = float(mass)
        if prim.GetAttribute("physics:approximation").Get() == "sdf":
            raise ValueError(
                "PhysX SDF 不能直接映射为 MuJoCo 碰撞；请在编辑器中选择 convexDecomposition 后重新导出"
            )
        restitution = prim.GetAttribute("physics:restitution")
        if restitution and restitution.HasAuthoredValueOpinion():
            if restitution.Get() != 0:
                raise ValueError("非零恢复系数需要单独标定 MuJoCo 接触参数")
            prim.RemoveProperty("physics:restitution")
    if not rigid_paths:
        raise ValueError("场景没有可抓取的动态物体，请先添加独立物体")
    stage.Flatten().Export(str(output))
    return axis, masses


def _collisions(spec):
    import coacd
    import mujoco
    import numpy as np
    import trimesh

    coacd.set_log_level("warn")
    cache, total = {}, 0
    for geom in list(spec.geoms):
        if geom.type != mujoco.mjtGeom.mjGEOM_MESH or not (geom.contype or geom.conaffinity):
            continue
        source = spec.mesh(geom.meshname)
        if geom.meshname not in cache:
            vertices = np.asarray(source.uservert, dtype=float).reshape(-1, 3)
            faces = np.asarray(source.userface, dtype=np.int32).reshape(-1, 3)
            if not len(faces) or not np.isfinite(vertices).all():
                raise ValueError("碰撞网格为空或包含无效坐标")
            mesh = trimesh.Trimesh(vertices=vertices, faces=faces, process=True)
            if mesh.is_convex and len(mesh.vertices) <= 64:
                parts = [(mesh.vertices, mesh.faces)]
            else:
                parts = coacd.run_coacd(
                    coacd.Mesh(vertices, faces),
                    threshold=0.02,
                    max_convex_hull=32,
                    max_ch_vertex=64,
                    decimate=True,
                    preprocess_mode="auto",
                    resolution=2000,
                    mcts_iterations=50,
                    seed=0,
                )
            if not parts:
                raise ValueError("凸分解没有产生碰撞网格")
            if len(parts) > 32 or any(len(v) > 64 for v, _ in parts):
                raise ValueError("凸分解超过 32 个凸包 / 每包 64 顶点，请在编辑器先切分复杂背景")
            names = []
            for i, (v, f) in enumerate(parts):
                name = source.name + f"_collision_{i}"
                spec.add_mesh(
                    name=name,
                    uservert=np.asarray(v).ravel().tolist(),
                    userface=np.asarray(f).ravel().tolist(),
                    scale=source.scale,
                    refpos=source.refpos,
                    refquat=source.refquat,
                )
                names.append(name)
            cache[geom.meshname] = names
        for i, name in enumerate(cache[geom.meshname]):
            collision = geom.parent.add_geom(
                name=geom.name + f"_collision_{i}",
                type=mujoco.mjtGeom.mjGEOM_MESH,
                meshname=name,
                pos=geom.pos,
                quat=geom.quat,
                contype=geom.contype,
                # Inspire collision geoms use contype=2, conaffinity=0 to
                # suppress self-contact. Scene geoms must accept that bit.
                conaffinity=geom.conaffinity | 2,
                group=3,
                friction=geom.friction,
                condim=geom.condim,
                rgba=[0.3, 0.6, 0.8, 0.25],
            )
            if geom.frame is not None:
                collision.set_frame(geom.frame)
            total += 1
        geom.contype = 0
        geom.conaffinity = 0
        geom.mass = 0
        geom.density = 0
        geom.group = 2
    # A mass alone, without an inertia tensor, is ignored by the native compiler
    # when it infers inertia from geometry. Preserve the USD mass and scale the
    # geometry-derived inertia tensor consistently.
    desired = {b.name: float(b.mass) for b in spec.bodies if b.mass > 0}
    model = spec.compile()
    for name, mass in desired.items():
        body = spec.body(name)
        i = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, name)
        if model.body_mass[i] <= 0:
            raise ValueError(f"无法计算物体惯量：{name}")
        body.mass = mass
        body.inertia = model.body_inertia[i] * (mass / model.body_mass[i])
        body.ipos = model.body_ipos[i]
        body.iquat = model.body_iquat[i]
        body.explicitinertial = True
    return total


def _write_bundle(spec, target):
    """Use the official serializer to carry embedded textures alongside MJCF."""
    archive = target.with_suffix(".zip")
    spec.modelname = target.stem
    spec.compile()
    spec.to_zip(str(archive))
    with zipfile.ZipFile(archive) as z:
        for entry in z.infolist():
            path = Path(entry.filename)
            if path.is_absolute() or ".." in path.parts:
                raise ValueError("MuJoCo 输出归档包含非法路径")
        z.extractall(target.parent)
    archive.unlink()


def convert(source, destination, *, robot=None, position=(0, 0, 0), yaw=0):
    import mujoco
    import numpy as np

    source, destination = Path(source).resolve(), Path(destination).resolve()
    if destination.exists():
        raise ValueError("输出目录已存在，请使用新名称")
    if len(position) != 3 or not np.isfinite([*position, yaw]).all():
        raise ValueError("场景位置和角度必须是有限数值")
    destination.mkdir(parents=True)
    shutil.copy2(source, destination / "source.usdz")
    # The official USD decoder reads textures from real files, not USDZ package
    # paths (archive.usdz[textures/...]). Unpack before resolving the USD stage.
    unpacked = destination / "usd"
    with zipfile.ZipFile(source) as archive:
        for entry in archive.infolist():
            path = Path(entry.filename)
            if path.is_absolute() or ".." in path.parts:
                raise ValueError("USDZ 包含非法路径")
        if "model.usda" not in archive.namelist():
            raise ValueError("需要 RialTo 导出的 USDZ（model.usda）")
        archive.extractall(unpacked)
    normalized = destination / "normalized.usda"
    axis, masses = _normalize_usd(unpacked / "model.usda", normalized)
    child = mujoco.MjSpec.from_file(str(normalized))
    for i, texture in enumerate(child.textures):
        path = Path(texture.file).resolve()
        if not path.is_relative_to(unpacked) or not path.is_file():
            raise ValueError("贴图必须随 USDZ 一同打包")
        key = f"textures/texture_{i}{path.suffix}"
        child.assets[key] = path.read_bytes()
        texture.file = key
    child.compiler.fusestatic = False
    for name, mass in masses.items():
        body = child.body(name)
        if body is None:
            raise ValueError(f"USD 导入丢失动态物体：{name}")
        body.mass = mass
    collision_count = _collisions(child)
    env = mujoco.MjSpec()
    env.compiler.fusestatic = False
    env.option.timestep = 0.001
    env.option.gravity = [0, 0, -9.81]
    # Apply the stage-axis conversion once, to a frame, including joint frames.
    q_axis = [1, 0, 0, 0] if axis == "Z" else [math.sqrt(0.5), math.sqrt(0.5), 0, 0]
    if axis not in ("Y", "Z"):
        raise ValueError(f"不支持的竖直轴：{axis}")
    q = np.empty(4)
    a = math.radians(yaw) / 2
    mujoco.mju_mulQuat(q, np.array([math.cos(a), 0, 0, math.sin(a)]), np.array(q_axis))
    frame = env.worldbody.add_frame(pos=position, quat=q)
    child.option.gravity = env.option.gravity
    env.attach(child, prefix="scene_", frame=frame)
    environment = destination / "environment.xml"
    _write_bundle(env, environment)
    # Resolved staging paths in the temporary USD must not escape into outputs.
    normalized.unlink()
    shutil.rmtree(unpacked)
    if robot:
        robot = Path(robot).resolve()
        # Standard MJCF includes keep the robot's original definitions and order.
        combined = ET.Element("mujoco", model="G1 RialTo tabletop")
        ET.SubElement(combined, "include", file=os.path.relpath(robot, destination))
        ET.SubElement(combined, "include", file="environment.xml")
        ET.SubElement(combined, "compiler", meshdir=os.path.relpath(robot.parent / "meshes", destination))
        ET.indent(combined)
        ET.ElementTree(combined).write(destination / "scene.xml", encoding="unicode")
    else:
        shutil.copy2(environment, destination / "scene.xml")
    report = {
        "schema": "rialto.mujoco.v1",
        "source_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
        "source_up_axis": axis,
        "up_axis": "Z",
        "units": "meter",
        "position": list(position),
        "yaw_degrees": yaw,
        "decoder": "mujoco-usd 4.0.0",
        "collision_method": "CoACD convex decomposition",
        "collision_parts": collision_count,
        "dynamic_masses": masses,
        "robot_contact_bit": 2,
        "robot": str(robot) if robot else None,
        "validation_status": "pending",
    }
    (destination / "manifest.json").write_text(json.dumps(report, indent=2) + "\n")
    return report


def build(root, project, name, revision, *, sim_python=None, alignment=(0, 0, 0, 0)):
    from . import projects

    root = Path(root).resolve()
    name = scene_name(name)
    current = projects.read(root, project)["project"]
    if current["revision"] != revision:
        raise ValueError("场景版本已变化，请重新准备 USDZ 后导出")
    source = projects.folder(root, project) / f"exports/revision_{revision:06d}/scene.usdz"
    if not source.is_file():
        raise ValueError("请先在 RialTo 编辑器中点击「准备 MuJoCo 导出」")
    target = root / "scenes/inspire" / name
    if target.exists():
        raise ValueError("场景名称已存在，请使用新名称")
    target.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=".rialto-", dir=target.parent))
    # Same depth as the final scene so relative robot includes survive rename.
    staging.rmdir()
    work = staging
    robot = root / "gear_sonic/devices/inspire/assets/scene_41dof_rh56dfx.xml"
    try:
        report = convert(source, work, robot=robot, position=alignment[:3], yaw=alignment[3])
        python = str(sim_python or root / ".venv_sim/bin/python")
        subprocess.run(
            [python, "-m", "gear_sonic.scene_modeling.validate", str(work), "--robot", str(robot)],
            cwd=root,
            check=True,
        )
        report = json.loads((work / "manifest.json").read_text())
        report.update(project=project, revision=revision, name=name)
        (work / "manifest.json").write_text(json.dumps(report, indent=2) + "\n")
        if target.exists():
            raise ValueError("场景名称已存在，请使用新名称")
        work.rename(target)
    finally:
        shutil.rmtree(staging, ignore_errors=True)
    print(target / "scene.xml", flush=True)
    return target
