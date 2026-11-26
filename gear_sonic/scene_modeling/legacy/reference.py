"""Dimension-constrained starter scene, not a completed sensor reconstruction.

Keeps the existing table/screen as an explicitly estimated baseline. The cup
has measured outer dimensions and separate convex collision pieces so its
handle aperture is not filled by a single convex hull.
"""

from copy import deepcopy
import hashlib
import json
import math
from pathlib import Path
import xml.etree.ElementTree as ET

import mujoco
import numpy as np

HERE = Path(__file__).resolve().parents[3] / "scenes/inspire/rigid_tabletop"
SOURCE = HERE.parent / "grape_grasp"


def elem(parent, tag, **attributes):
    return ET.SubElement(
        parent,
        tag,
        {
            k: " ".join(f"{float(x):.9g}" for x in v) if isinstance(v, (list, tuple, np.ndarray)) else str(v)
            for k, v in attributes.items()
        },
    )


def write(root, path):
    ET.indent(root, space="  ")
    ET.ElementTree(root).write(path, encoding="unicode")
    with path.open("a") as f:
        f.write("\n")


def camera(world, name, pos, target, fovy):
    z = np.array(pos) - target
    z /= np.linalg.norm(z)
    x = np.cross([0.0, 0, 1], z)
    x /= np.linalg.norm(x)
    y = np.cross(z, x)
    elem(world, "camera", name=name, pos=pos, xyaxes=np.r_[x, y], fovy=fovy)


def cup_asset(cfg):
    root = ET.Element("mujoco", model="measured metal cup; uncalibrated mass/contact")
    asset = elem(root, "asset")
    elem(asset, "material", name="cup_steel", rgba=[0.65, 0.67, 0.69, 1], specular=0.85, shininess=0.75)
    world = elem(root, "worldbody")
    body = elem(
        world,
        "body",
        name="rigid_cup",
        pos=[*cfg["center_xy_m"], 0.72 + cfg["spawn_clearance_m"]],
        euler=[0, 0, math.radians(cfg["handle_yaw_deg"])],
    )
    elem(body, "freejoint", name="rigid_cup_free")
    mass = cfg["mass_kg"] if cfg["mass_kg"] is not None else cfg["simulation_placeholder_mass_kg"]
    h = cfg["height_m"]
    rt = cfg["diameter_m"] / 2
    rb = cfg["bottom_diameter_m"] / 2
    wall = cfg["wall_thickness_m"]
    common = dict(
        material="cup_steel",
        contype=1,
        conaffinity=3,
        condim=6,
        friction=[cfg["sliding_friction"], 0.005, 0.0001],
        solref=[0.008, 1],
        solimp=[0.95, 0.99, 0.001],
    )
    n = 48
    for i in range(n):
        angles = [2 * math.pi * i / n, 2 * math.pi * (i + 1) / n]
        vertices = []
        for z, r in [(wall, rb), (h, rt)]:
            for radius in (r - wall, r):
                for angle in angles:
                    vertices.append([radius * math.cos(angle), radius * math.sin(angle), z])
        name = f"cup_wall_{i:02}"
        elem(asset, "mesh", name=name, vertex=np.array(vertices).ravel())
        elem(body, "geom", name=name, type="mesh", mesh=name, mass=mass * 0.8 / n, **common)
    elem(
        body,
        "geom",
        name="cup_base",
        type="cylinder",
        pos=[0, 0, wall / 2],
        size=[rb, wall / 2],
        mass=mass * 0.05,
        **common,
    )
    # The closed lid is fixed to the same rigid body; no liquid or moving hinge.
    elem(
        body,
        "geom",
        name="cup_fixed_lid",
        type="cylinder",
        pos=[0, 0, h - wall * 1.5],
        size=[rt - wall, wall / 2],
        mass=mass * 0.05,
        **common,
    )
    elem(
        body,
        "geom",
        name="cup_lid_tab_visual",
        type="box",
        pos=[rt - 0.006, 0, h - 0.003],
        size=[0.01, 0.012, 0.002],
        mass=0,
        material="cup_steel",
        contype=0,
        conaffinity=0,
    )
    # Folded sheet handle: outer inclined rail and curved inner profile.
    # Only upper/lower outward projection is measured. Anchor heights, band
    # width/thickness and scallop shape are estimates exposed in parameters.
    top, bottom = cfg["handle_upper_z_m"], cfg["handle_lower_z_m"]
    upper, lower = cfg["handle_upper_projection_m"], cfg["handle_lower_projection_m"]

    def radius(z):
        return rb + (rt - rb) * z / h

    t = cfg["handle_sheet_thickness_m"]
    half = cfg["handle_band_width_m"] / 2
    path = [
        (radius(top) - 0.001, top - 0.007),
        (radius(top) + 0.004, top + 0.006),
        (radius(top) + upper - 0.004, top + 0.004),
        (radius(top) + upper - t / 2, top),
        (radius((top + bottom) / 2) + (upper + lower) / 2 - 0.002, (top + bottom) / 2),
        (radius(bottom) + lower - t / 2, bottom),
        (radius(bottom) + lower - 0.005, bottom - 0.007),
        (radius(bottom) - 0.001, bottom - 0.015),
        (radius(bottom + 0.015) + 0.015, bottom + 0.015),
        (radius(bottom + 0.027) + 0.011, bottom + 0.027),
        (radius(bottom + 0.044) + 0.019, bottom + 0.044),
        (radius(bottom + 0.057) + 0.012, bottom + 0.057),
        (radius(bottom + 0.073) + 0.019, bottom + 0.073),
        (radius(top - 0.022) + 0.011, top - 0.022),
        (radius(top) - 0.001, top - 0.007),
    ]
    for i, (p, q) in enumerate(zip(path, path[1:])):
        p, q = np.array(p), np.array(q)
        tangent = (q - p) / np.linalg.norm(q - p)
        normal = np.array([-tangent[1], tangent[0]]) * t / 2
        vertices = []
        for y in (-half, half):
            for center in (p, q):
                for sign in (-1, 1):
                    x, z = center + sign * normal
                    vertices.append([x, y, z])
        name = f"cup_handle_{i:02}"
        elem(asset, "mesh", name=name, vertex=np.array(vertices).ravel())
        elem(body, "geom", name=name, type="mesh", mesh=name, mass=mass * 0.1 / (len(path) - 1), **common)
    return root


def main():
    cfg = json.loads((HERE / "parameters.json").read_text())
    source_cfg = json.loads((SOURCE / "parameters.json").read_text())
    # This first version inherits the previous estimated environment. Scanned
    # geometry can replace environment.xml independently of the cup asset.
    for part in ("table", "screen", "head_camera"):
        if cfg[part] != source_cfg[part]:
            raise ValueError(
                f"{part} differs from the source baseline; regenerate/import calibrated environment geometry first"
            )
    source_model = mujoco.MjModel.from_xml_path(str(SOURCE / "scene.xml"))
    source_data = mujoco.MjData(source_model)
    mujoco.mj_resetDataKeyframe(source_model, source_data, source_model.key("scene_start").id)
    env = ET.parse(SOURCE / "scene.xml").getroot()
    env.set("model", "Rigid tabletop static environment: 0.72m table confirmed, other dimensions estimated")
    for tag in ("include", "keyframe"):
        for e in list(env.findall(tag)):
            env.remove(e)
    world = env.find("worldbody")
    world.remove(world.find("body[@name='grape_bunch']"))
    world.find("body[@name='grape_table']").set("name", "work_table")
    for c in list(world.findall("camera")):
        world.remove(c)
    camera(world, "environment_overview", [-1.55, 2.1, 1.65], [0.42, 0, 0.80], 48)
    camera(world, "environment_side", [-0.1, 2.3, 1.18], [0.40, 0, 0.78], 47)
    camera(world, "cup_detail", [0.49, -0.78, 1.00], [0.49, -0.08, 0.82], 32)
    camera(world, "cup_handle_side", [-0.15, -0.12, 0.91], [0.49, -0.10, 0.83], 31)
    asset = env.find("asset")
    for e in list(asset):
        if e.get("name", "").startswith("grape") or e.get("name") in ("stem", "leaf"):
            asset.remove(e)
        elif e.tag == "texture" and e.get("file"):
            e.set("file", "../grape_grasp/" + e.get("file"))
    fruit = env.find("default/default[@class='fruit']")
    if fruit is not None:
        env.find("default").remove(fruit)
    write(env, HERE / "environment.xml")
    cup = cup_asset(cfg["cup"])
    write(cup, HERE / "cup.xml")
    for filename, with_cup in [("scene.xml", True), ("empty_scene.xml", False)]:
        scene = ET.Element("mujoco", model="G1 rigid tabletop starter; pending real scan/calibration")
        elem(scene, "include", file="../grape_grasp/robot_camera.xml")
        elem(scene, "include", file="environment.xml")
        if with_cup:
            elem(scene, "include", file="cup.xml")
        path = HERE / filename
        write(scene, path)
        model = mujoco.MjModel.from_xml_path(str(path))
        data = mujoco.MjData(model)
        for j in range(model.njnt):
            sj = mujoco.mj_name2id(source_model, mujoco.mjtObj.mjOBJ_JOINT, model.joint(j).name)
            if sj < 0:
                continue
            width = (
                7
                if model.jnt_type[j] == mujoco.mjtJoint.mjJNT_FREE
                else 4
                if model.jnt_type[j] == mujoco.mjtJoint.mjJNT_BALL
                else 1
            )
            a, b = model.jnt_qposadr[j], source_model.jnt_qposadr[sj]
            data.qpos[a : a + width] = source_data.qpos[b : b + width]
        elem(elem(scene, "keyframe"), "key", name="scene_start", qpos=data.qpos)
        write(scene, path)
    # Small object-only inspection scene; no control interfaces are opened.
    inspection = deepcopy(cup)
    inspection.set("model", "Rigid metal cup shape inspection")
    inspect_world = inspection.find("worldbody")
    body = inspect_world.find("body")
    body.set("pos", "0 0 0.002")
    body.set("euler", "0 0 0")
    elem(inspection, "option", timestep=0.002, integrator="implicitfast")
    elem(
        elem(inspection, "visual"),
        "headlight",
        ambient=[0.5, 0.5, 0.5],
        diffuse=[0.8, 0.8, 0.8],
        specular=[0.3, 0.3, 0.3],
    )
    elem(
        inspect_world,
        "geom",
        type="plane",
        size=[0.5, 0.5, 0.01],
        rgba=[0.24, 0.25, 0.26, 1],
        contype=1,
        conaffinity=3,
    )
    elem(inspect_world, "light", pos=[-0.3, -0.5, 0.7], dir=[0.1, 0.2, -1], diffuse=[0.8, 0.8, 0.8])
    camera(inspect_world, "profile", [0.12, -0.55, 0.21], [0.025, 0, 0.11], 31)
    camera(inspect_world, "oblique", [0.35, -0.45, 0.3], [0.025, 0, 0.11], 31)
    write(inspection, HERE / "cup_inspection.xml")
    audit = {
        "status": "dimension-constrained starter, not a scan-derived calibrated twin",
        "measured": cfg["provenance"]["user_confirmed_2026_11_17"],
        "mass_measured": cfg["cup"]["mass_kg"] is not None,
        "mass_used_kg": cfg["cup"]["mass_kg"] or cfg["cup"]["simulation_placeholder_mass_kg"],
        "source_scene_sha256": hashlib.sha256((SOURCE / "scene.xml").read_bytes()).hexdigest(),
        "source_parameters_sha256": hashlib.sha256((SOURCE / "parameters.json").read_bytes()).hexdigest(),
        "lid": "fixed_closed; no fluid",
        "robot_control_started": False,
    }
    (HERE / "build_audit.json").write_text(json.dumps(audit, indent=2) + "\n")
    print(HERE / "scene.xml")


if __name__ == "__main__":
    main()
