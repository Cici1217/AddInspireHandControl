"""Convert a Nerfstudio textured mesh into a static G1/Inspire MuJoCo scene.

Geometry: official Nerfstudio Poisson export. Collision: CoACD (SIGGRAPH 2022).
The recipe supplies measured scale/alignment and experiment start configuration;
the converter does not infer metric accuracy from mesh resolution.
Run in .venv_nerfstudio (trimesh, Open3D, coacd==1.0.14).
"""

import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import xml.etree.ElementTree as ET

import numpy as np


def training_to_dataset(path):
    data = json.loads(Path(path).read_text())
    transform = np.eye(4)
    transform[:3] = data["transform"]
    scale = float(data["scale"])
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError("Invalid Nerfstudio dataparser scale")
    return np.linalg.inv(transform) @ np.diag([1 / scale] * 3 + [1])


def rigid_transform(value):
    matrix = np.asarray(value, dtype=float)
    if (
        matrix.shape != (4, 4)
        or not np.isfinite(matrix).all()
        or not np.allclose(matrix[3], [0, 0, 0, 1])
        or not np.allclose(matrix[:3, :3].T @ matrix[:3, :3], np.eye(3), atol=1e-6)
        or not np.isclose(np.linalg.det(matrix[:3, :3]), 1)
    ):
        raise ValueError("dataset_to_mujoco must be a rigid right-handed 4x4 transform")
    return matrix


def numbers(values):
    return " ".join(f"{float(x):.9g}" for x in np.asarray(values).ravel())


def write_xml(path, root):
    ET.indent(root)
    ET.ElementTree(root).write(path, encoding="unicode")


def collision_parts(root, recipe):
    # Open3D must initialize before CoACD's native library (OpenMP symbol conflict).
    import coacd
    import open3d as o3d
    import trimesh

    source = (root / recipe.get("collision_mesh", recipe["mesh"])).resolve()
    transform = rigid_transform(recipe["dataset_to_mujoco"]) @ training_to_dataset(
        root / recipe["dataparser_transforms"]
    )
    settings = {
        "threshold": 0.01,
        "real_metric": True,
        "preprocess_mode": "auto",
        "preprocess_resolution": 80,
        "resolution": 2000,
        "mcts_nodes": 12,
        "mcts_iterations": 80,
        "mcts_max_depth": 3,
        "max_convex_hull": -1,
        "merge": False,
        "decimate": True,
        "max_ch_vertex": 128,
        "seed": 0,
    }
    settings.update(recipe.get("coacd", {}))
    fingerprint = {
        "version": "coacd-1.0.14-scene-v1",
        "transform": transform.tolist(),
        "settings": settings,
        "floor_z": recipe.get("floor_z", 0),
        "collision_input_faces": recipe.get("collision_input_faces", 60000),
    }
    signature = hashlib.sha256(source.read_bytes() + json.dumps(fingerprint, sort_keys=True).encode()).hexdigest()
    cache = root / "outputs/scene_modeling/reconstruction/collision_cache" / signature
    if (cache / "done.json").exists():
        meta = json.loads((cache / "done.json").read_text())
        parts = []
        for i in range(meta["count"]):
            d = np.load(cache / f"{i:03d}.npz", allow_pickle=False)
            parts.append((d["vertices"], d["faces"]))
        return parts, meta["settings"], cache
    cache.mkdir(parents=True, exist_ok=True)
    mesh = trimesh.load(source, force="mesh", process=False)
    mesh.apply_transform(transform)
    # Simplify only the collision input. Preserve the textured visual and master PLY.
    collision = o3d.geometry.TriangleMesh(
        o3d.utility.Vector3dVector(mesh.vertices), o3d.utility.Vector3iVector(mesh.faces)
    )
    floor_z = float(recipe.get("floor_z", 0))
    # A fitted analytic floor replaces noisy floor triangles in contact geometry.
    vertices = np.asarray(collision.vertices)
    faces = np.asarray(collision.triangles)
    collision.remove_triangles_by_mask((vertices[faces, 2] < floor_z + 0.03).all(axis=1))
    collision.remove_unreferenced_vertices()
    collision = collision.simplify_quadric_decimation(int(recipe.get("collision_input_faces", 60000)))
    collision.remove_degenerate_triangles()
    collision.remove_duplicated_triangles()
    collision.remove_unreferenced_vertices()
    o3d.io.write_triangle_mesh(str(cache / "collision_input.ply"), collision)
    coacd.set_log_level("info")
    parts = coacd.run_coacd(
        coacd.Mesh(np.asarray(collision.vertices), np.asarray(collision.triangles)), **settings
    )
    if not parts:
        raise ValueError("CoACD produced no collision geometry")
    for i, (v, f) in enumerate(parts):
        np.savez(cache / f"{i:03d}.npz", vertices=v, faces=f)
    (cache / "done.json").write_text(
        json.dumps(
            {"count": len(parts), "settings": settings, "source": str(source), "signature": signature}, indent=2
        )
    )
    return parts, settings, cache


def build(root, recipe_path):
    import trimesh

    from gear_sonic.scene_modeling.legacy.rgbd import run_name

    root = Path(root).resolve()
    recipe_path = Path(recipe_path).resolve()
    recipe = json.loads(recipe_path.read_text())
    name = run_name(recipe["name"])
    target = root / "scenes/inspire" / name
    if target.exists():
        raise ValueError(f"Scene already exists; use a new name: {target}")

    def source(key):
        return (root / recipe[key]).resolve()

    frame = rigid_transform(recipe["dataset_to_mujoco"])
    transform = frame @ training_to_dataset(source("dataparser_transforms"))
    mesh = trimesh.load(source("mesh"), force="mesh", process=False)
    if not isinstance(mesh, trimesh.Trimesh) or not len(mesh.faces):
        raise ValueError("Expected a textured triangular OBJ")
    mesh.apply_transform(transform)
    target.mkdir(parents=True)
    assets = target / "assets"
    assets.mkdir()
    mesh.export(assets / "visual.obj")
    texture = getattr(getattr(mesh.visual, "material", None), "image", None)
    if texture is None:
        raise ValueError("Export the Poisson mesh with --texture-method nerf first")
    texture.convert("RGB").save(assets / "visual.png")

    parts, settings, cache = collision_parts(root, recipe)
    shutil.copy2(cache / "collision_input.ply", assets / "collision_input.ply")
    floor_z = float(recipe.get("floor_z", 0))
    for i, (v, f) in enumerate(parts):
        trimesh.Trimesh(v, f, process=False).export(assets / f"collision_{i:03d}.obj")

    # Robot meshdir is shared by all includes. Resolve scan paths relative to it.
    robot_assets = root / "gear_sonic/devices/inspire/assets/meshes"
    env = ET.Element("mujoco", model=f"{name} static neural reconstruction")
    ET.SubElement(env, "compiler", meshdir=os.path.relpath(robot_assets, target))
    ET.SubElement(env, "option", timestep=".001", integrator="implicitfast", cone="elliptic")
    center = (mesh.bounds[0] + mesh.bounds[1]) / 2
    ET.SubElement(env, "statistic", center=numbers(center), extent="3")
    visual = ET.SubElement(env, "visual")
    ET.SubElement(visual, "global", offwidth="1280", offheight="960", azimuth="150", elevation="-22")
    ET.SubElement(visual, "headlight", ambient=".55 .55 .55", diffuse=".45 .45 .45", specular=".05 .05 .05")
    asset = ET.SubElement(env, "asset")
    ET.SubElement(asset, "texture", name="scan_texture", type="2d", file="assets/visual.png")
    ET.SubElement(
        asset,
        "material",
        name="scan_material",
        texture="scan_texture",
        specular="0",
        shininess="0",
        reflectance="0",
    )
    ET.SubElement(
        asset,
        "mesh",
        name="scan_visual",
        smoothnormal="true",
        file=os.path.relpath(assets / "visual.obj", robot_assets),
    )
    world = ET.SubElement(env, "worldbody")
    ET.SubElement(world, "light", pos="0 -1 3", dir="0 0 -1", diffuse=".5 .5 .5")
    ET.SubElement(
        world,
        "geom",
        name="floor",
        type="plane",
        pos=f"0 0 {floor_z}",
        size="5 5 .1",
        rgba=".3 .32 .34 1",
        friction=".8 .005 .0001",
        contype="1",
        conaffinity="3",
        group="0",
    )
    body = ET.SubElement(world, "body", name="scan_environment")
    ET.SubElement(
        body,
        "geom",
        name="scan_visual",
        type="mesh",
        mesh="scan_visual",
        material="scan_material",
        contype="0",
        conaffinity="0",
        group="2",
        density="0",
    )
    for i in range(len(parts)):
        part = f"scan_collision_{i:03d}"
        ET.SubElement(
            asset, "mesh", name=part, file=os.path.relpath(assets / f"collision_{i:03d}.obj", robot_assets)
        )
        ET.SubElement(
            body,
            "geom",
            name=part,
            type="mesh",
            mesh=part,
            group="3",
            rgba=".18 .55 .75 .35",
            contype="1",
            conaffinity="3",
            friction=".8 .005 .0001",
            density="0",
        )
    write_xml(target / "environment.xml", env)
    scene = ET.Element("mujoco", model=f"G1 Inspire {name}")
    ET.SubElement(scene, "include", file="../grape_grasp/robot_camera.xml")
    ET.SubElement(scene, "include", file="environment.xml")
    key = ET.parse(root / "scenes/inspire/rigid_tabletop/empty_scene.xml").find("keyframe/key")
    qpos = np.fromstring(key.attrib["qpos"], sep=" ")
    qpos[:3] += np.asarray(recipe.get("robot_translation", [0, 0, 0]))
    keyframe = ET.SubElement(scene, "keyframe")
    ET.SubElement(keyframe, "key", name="scene_start", qpos=numbers(qpos))
    write_xml(target / "scene.xml", scene)
    inspection = ET.Element("mujoco", model=f"{name} contact validation")
    ET.SubElement(inspection, "include", file="environment.xml")
    inspection_world = ET.SubElement(inspection, "worldbody")
    probe = ET.SubElement(inspection_world, "body", name="test_cube", pos=numbers(recipe["probe_start"]))
    ET.SubElement(probe, "freejoint", name="test_cube_free")
    ET.SubElement(
        probe,
        "geom",
        name="test_cube",
        type="box",
        size=".025 .025 .025",
        mass=".1",
        rgba=".9 .25 .08 1",
        friction=".8 .005 .0001",
    )
    write_xml(target / "inspection.xml", inspection)
    manifest = {
        "name": name,
        "recipe": recipe,
        "training_to_mujoco": transform.tolist(),
        "units": "meter",
        "up_axis": "Z",
        "visual_vertices": len(mesh.vertices),
        "visual_faces": len(mesh.faces),
        "bounds_m": mesh.bounds.tolist(),
        "collision_method": "CoACD SIGGRAPH 2022",
        "coacd": settings,
        "collision_parts": len(parts),
        "floor_model": "fitted plane extended for robot startup",
        "source_neural_mesh": str(source("mesh")),
        "accuracy_measured": False,
        "validation_status": "pending",
        "purpose": "robot simulation workflow test",
    }
    (target / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    shutil.copy2(recipe_path, target / "recipe.json")
    print(target / "scene.xml", flush=True)
    return target


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[3])
    parser.add_argument("--recipe", type=Path, required=True)
    parser.add_argument("--collision-only", action="store_true")
    args = parser.parse_args()
    if args.collision_only:
        parts, _, cache = collision_parts(args.root.resolve(), json.loads(args.recipe.read_text()))
        print(f"{len(parts)} convex parts: {cache}", flush=True)
    else:
        build(args.root, args.recipe)


if __name__ == "__main__":
    main()
