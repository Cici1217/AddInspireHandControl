"""Render the actual MuJoCo scene without starting DDS or a robot controller."""
import argparse
import os
from pathlib import Path

os.environ.setdefault('MUJOCO_GL', 'egl')

import cv2
import mujoco


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=Path(__file__).resolve().parent / 'preview')
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    model = mujoco.MjModel.from_xml_path(str(Path(__file__).resolve().parent / 'scene.xml'))
    data = mujoco.MjData(model)
    mujoco.mj_resetDataKeyframe(model, data, model.key('grape_ready').id)
    mujoco.mj_forward(model, data)
    # Hold the robot at its reference pose while the free grape bunch settles.
    joint = model.joint('grape_free')
    qa, da = int(joint.qposadr[0]), int(joint.dofadr[0])
    ready = data.qpos[:qa].copy()
    for _ in range(500):
        data.qpos[:qa] = ready
        data.qvel[:da] = 0
        mujoco.mj_step(model, data)
    data.qpos[:qa] = ready
    data.qvel[:da] = 0
    mujoco.mj_forward(model, data)
    with mujoco.Renderer(model, height=480, width=640) as renderer:
        for camera in ['grape_overview', 'grape_side', 'grape_detail', 'head_camera']:
            renderer.update_scene(data, camera=camera)
            path = args.output / f'{camera}.png'
            cv2.imwrite(str(path), cv2.cvtColor(renderer.render(), cv2.COLOR_RGB2BGR))
            print(path)


if __name__ == '__main__':
    main()
