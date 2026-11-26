"""Validate generated MJCF in the actual G1 simulation environment, without control."""

import argparse
import json
from pathlib import Path


def validate(folder, robot=None):
    import mujoco
    import numpy as np

    from gear_sonic.utils.mujoco_sim.scenes import check_scene

    folder = Path(folder).resolve()
    report = json.loads((folder / "manifest.json").read_text())
    model = mujoco.MjModel.from_xml_path(str(folder / "environment.xml"))
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    dynamic = set()
    for path, mass in report["dynamic_masses"].items():
        body = model.body("scene_" + path)
        dynamic.add(body.id)
        if not np.isclose(body.mass[0], mass, rtol=1e-5):
            raise ValueError(f"物体质量在转换后改变：{path}")
        joint = int(model.body_jntadr[body.id])
        if model.body_jntnum[body.id] != 1 or model.jnt_type[joint] != mujoco.mjtJoint.mjJNT_FREE:
            raise ValueError(f"物体没有独立自由关节：{path}")
    if model.njnt != len(dynamic):
        raise ValueError("转换后出现额外关节，请检查固定背景和物体设置")
    for _ in range(round(2 / model.opt.timestep)):
        mujoco.mj_step(model, data)
    for warning in (
        mujoco.mjtWarning.mjWARN_BADQPOS,
        mujoco.mjtWarning.mjWARN_BADQVEL,
        mujoco.mjtWarning.mjWARN_BADQACC,
    ):
        if data.warning[warning].number:
            raise ValueError("物理求解出现不稳定状态，请检查碰撞几何和初始穿透")
    if not np.isfinite(data.qpos).all() or not np.isfinite(data.qvel).all():
        raise ValueError("场景物理仿真出现非有限值")
    if np.max(np.abs(data.qvel), initial=0) > 0.1:
        raise ValueError("物体在两秒后仍未稳定，请检查桌面位置、碰撞和初始穿透")
    if data.ncon == 0:
        raise ValueError("没有检测到物体接触，请检查物体是否放在桌面上方")
    touching = set()
    for contact in data.contact:
        if contact.dist <= 0:
            touching.update(int(model.geom_bodyid[g]) for g in contact.geom)
    if not dynamic.issubset(touching):
        raise ValueError("存在没有接触支撑的动态物体，请检查初始位置")
    # Checking the complete G1 model must not start SONIC, DDS or the robot.
    if robot:
        check_scene(folder / "scene.xml", robot)
    else:
        mujoco.MjModel.from_xml_path(str(folder / "scene.xml"))
    report.update(
        validation_status="passed",
        runtime_mujoco=mujoco.__version__,
        validation={
            "finite_state": True,
            "settled_contact": True,
            "contacts": data.ncon,
            "robot_contract": bool(robot),
        },
    )
    (folder / "manifest.json").write_text(json.dumps(report, indent=2) + "\n")
    print("MuJoCo 场景加载、质量、静置接触和 G1 接口检查通过。", flush=True)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--robot", type=Path)
    args = parser.parse_args()
    validate(args.folder, args.robot)


if __name__ == "__main__":
    main()
