"""Offline MuJoCo load, robot-interface, contact and render checks for scan scenes."""

import argparse
import json
import os
from pathlib import Path
import time

os.environ.setdefault("MUJOCO_GL", "egl")

import mujoco
import numpy as np

from gear_sonic.scene_modeling.legacy.rgbd import run_name
from gear_sonic.utils.mujoco_sim.scenes import check_scene


def validate(root, recipe_path):
    import cv2

    root = Path(root).resolve()
    recipe = json.loads(Path(recipe_path).read_text())
    target = root / "scenes/inspire" / run_name(recipe["name"])
    model = mujoco.MjModel.from_xml_path(str(target / "scene.xml"))
    check_scene(target / "scene.xml", root / "gear_sonic/devices/inspire/assets/g1_29dof_rh56dfx.xml")
    data = mujoco.MjData(model)
    mujoco.mj_resetDataKeyframe(model, data, model.key("scene_start").id)
    mujoco.mj_forward(model, data)
    env_id = model.body("scan_environment").id
    initial = []
    for contact in data.contact:
        ids = [int(contact.geom1), int(contact.geom2)]
        if env_id in model.geom_bodyid[ids] and contact.dist < -0.001:
            initial.append({"geoms": [model.geom(i).name for i in ids], "penetration_m": -float(contact.dist)})
    probe_model = mujoco.MjModel.from_xml_path(str(target / "inspection.xml"))
    ray_data = mujoco.MjData(probe_model)
    ray_data.qpos[:3] = [-4, -4, 1]
    mujoco.mj_forward(probe_model, ray_data)
    rays = []
    # Compare visible surfaces against collision hulls in the robot approach space.
    # This catches a room-sized convex hull that would block empty space.
    for y in [-0.3, 0, 0.3]:
        origin = np.array([0.1, y, 0.8])
        distances = []
        for groups in [[0, 0, 1, 0, 0, 0], [0, 0, 0, 1, 0, 0]]:
            hit = np.array([-1], dtype=np.int32)
            distances.append(
                float(
                    mujoco.mj_ray(
                        probe_model,
                        ray_data,
                        origin,
                        np.array([1.0, 0, 0]),
                        np.array(groups, dtype=np.uint8),
                        1,
                        -1,
                        hit,
                    )
                )
            )
        visual_distance, contact_distance = distances
        valid = (
            contact_distance < 0
            if visual_distance < 0
            else contact_distance >= 0 and abs(contact_distance - visual_distance) < 0.08
        )
        rays.append(
            {
                "origin": origin.tolist(),
                "visual_hit_m": visual_distance,
                "collision_hit_m": contact_distance,
                "hit_distance_consistent": valid,
            }
        )
    probes = []
    for label, start, expected_z in [
        ("floor", [-0.4, 0, 0.4], float(recipe.get("floor_z", 0))),
        ("table", recipe["probe_start"], recipe["probe_surface_z"]),
    ]:
        probe_data = mujoco.MjData(probe_model)
        probe_data.qpos[:3] = start
        mujoco.mj_forward(probe_model, probe_data)
        begin = time.perf_counter()
        for _ in range(3000):
            mujoco.mj_step(probe_model, probe_data)
        elapsed = time.perf_counter() - begin
        finite = bool(np.isfinite(probe_data.qpos).all() and np.isfinite(probe_data.qvel).all())
        rotation = np.empty(9)
        mujoco.mju_quat2Mat(rotation, probe_data.qpos[3:7])
        bottom = float(probe_data.qpos[2] - 0.025 * np.abs(rotation.reshape(3, 3)[2]).sum())
        error = abs(bottom - expected_z)
        velocity = float(np.linalg.norm(probe_data.qvel))
        probes.append(
            {
                "name": label,
                "start": start,
                "final_position": probe_data.qpos[:3].tolist(),
                "bottom_z": bottom,
                "expected_surface_z": expected_z,
                "height_difference_m": error,
                "velocity_norm": velocity,
                "finite": finite,
                "contacts": int(probe_data.ncon),
                "simulated_seconds": 3,
                "wall_seconds": elapsed,
                "passed": finite
                and error < (0.005 if label == "floor" else 0.04)
                and velocity < 0.05
                and probe_data.ncon > 0,
            }
        )
    preview = target / "preview"
    preview.mkdir(exist_ok=True)
    option = mujoco.MjvOption()
    option.geomgroup[3] = 0
    camera = mujoco.MjvCamera()
    camera.lookat[:] = [1.1, 0, 1]
    camera.distance = 3.8
    camera.azimuth = 25
    camera.elevation = -18
    with mujoco.Renderer(model, 960, 1280) as renderer:
        for name in ["overview", "robot_camera", "collisions"]:
            if name == "collisions":
                option.geomgroup[2] = 0
                option.geomgroup[3] = 1
            renderer.update_scene(
                data, camera="head_camera" if name == "robot_camera" else camera, scene_option=option
            )
            rgb = renderer.render()
            cv2.imwrite(str(preview / f"{name}.png"), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
    result = {
        "mujoco_version": mujoco.__version__,
        "robot_interface": "passed",
        "nq": model.nq,
        "nu": model.nu,
        "nmesh": model.nmesh,
        "initial_robot_environment_penetrations": initial,
        "drop_tests": probes,
        "approach_space_rays": rays,
        "renders": ["overview.png", "robot_camera.png", "collisions.png"],
        "controller_standing_test": "not performed",
        "hardware_control_sent": False,
        "geometric_accuracy": "not independently measured",
        "passed": not initial
        and all(p["passed"] for p in probes)
        and all(r["hit_distance_consistent"] for r in rays),
    }
    (target / "validation.json").write_text(json.dumps(result, indent=2) + "\n")
    manifest = json.loads((target / "manifest.json").read_text())
    manifest["validation_status"] = "passed" if result["passed"] else "failed"
    (target / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps(result, indent=2), flush=True)
    if not result["passed"]:
        raise RuntimeError(f"Scene validation failed; inspect {target / 'validation.json'}")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[3])
    parser.add_argument("--recipe", type=Path, required=True)
    args = parser.parse_args()
    validate(args.root, args.recipe)


if __name__ == "__main__":
    main()
