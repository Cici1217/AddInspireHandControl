"""Local Scene modeling: measured MuJoCo asset + pinned Open3D RGB-D pipeline.

No robot interfaces are imported or started. Raw scans stay untouched; each
import owns a new output directory. Scan coordinates are camera coordinates,
not the robot/world frame. A mesh is not automatically a collision model.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys

OPEN3D_COMMIT = "1e7b17438687a0b0c1e5a7187321ac7044afe275"
OPEN3D_REL = "outputs/scene_modeling/legacy_rgbd/tools/Open3D"
REFERENCE_REL = "scenes/inspire/rigid_tabletop"
RUNS_REL = "outputs/scene_modeling"


def write_json(path, value):
    path = Path(path)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")
    tmp.replace(path)


def run_name(value):
    if value == "reference" or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,63}", value):
        raise ValueError("扫描名称只允许英文、数字、下划线和连字符（1–64 字符）；reference 为保留名称")
    return value


def run_dir(root, name):
    base = (Path(root) / RUNS_REL).resolve()
    path = base / run_name(name)
    if path.resolve().parent != base:
        raise ValueError("扫描目录不能指向外部链接")
    return path


def engine(root):
    return Path(root) / "outputs/scene_modeling/tools/rgbd_env/bin/python"


def official(root):
    return Path(root) / OPEN3D_REL


def check_checkout(root):
    source = official(root)
    commit = subprocess.check_output(["git", "-C", str(source), "rev-parse", "HEAD"], text=True).strip()
    if commit != OPEN3D_COMMIT:
        raise ValueError("Open3D 示例版本不匹配；请保留原目录后重新安装")
    if subprocess.check_output(["git", "-C", str(source), "status", "--porcelain"], text=True).strip():
        raise ValueError("Open3D 官方示例有本地改动，请先检查；不会覆盖")
    return source / "examples/python/reconstruction_system/run_system.py"


def setup(root):
    uv = shutil.which("uv") or str(Path.home() / ".local/bin/uv")
    python = engine(root)
    if not python.exists():
        subprocess.run([uv, "venv", str(python.parent.parent), "--python", sys.executable], check=True)
    subprocess.run(
        [
            uv,
            "pip",
            "install",
            "--python",
            str(python),
            "open3d==0.19.0",
            "numpy==1.26.4",
            "opencv-python-headless==4.10.0.84",
            "scipy",
            "joblib",
        ],
        check=True,
    )
    source = official(root)
    if not source.exists():
        source.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(
            [
                "git",
                "clone",
                "--depth",
                "1",
                "--branch",
                "v0.19.0",
                "--filter=blob:none",
                "--sparse",
                "https://github.com/isl-org/Open3D.git",
                str(source),
            ],
            check=True,
        )
        subprocess.run(
            [
                "git",
                "-C",
                str(source),
                "sparse-checkout",
                "set",
                "examples/python/reconstruction_system",
                "examples/python/utility",
            ],
            check=True,
        )
    check_checkout(root)
    subprocess.run(
        [
            str(python),
            "-c",
            "import open3d as o, cv2, joblib; "
            "assert o.__version__ == '0.19.0'; assert o._build_config['BUILD_LIBREALSENSE']; "
            "print('Open3D 0.19.0 + RealSense bag reader ready')",
        ],
        check=True,
    )
    print("重建工具已就绪；保存在独立的 .venv_reconstruction 环境。", flush=True)


def reference(root):
    os.environ.setdefault("MUJOCO_GL", "egl")
    import cv2
    import mujoco
    import numpy as np

    folder = Path(root) / REFERENCE_REL
    subprocess.run([sys.executable, "-m", "gear_sonic.scene_modeling.legacy.reference"], check=True, cwd=root)
    output = folder / "preview"
    output.mkdir(exist_ok=True)
    for filename, cameras in [
        ("scene", ["environment_overview", "head_camera", "cup_detail", "cup_handle_side"]),
        ("empty_scene", ["environment_overview"]),
        ("cup_inspection", ["profile", "oblique"]),
    ]:
        model = mujoco.MjModel.from_xml_path(str(folder / (filename + ".xml")))
        data = mujoco.MjData(model)
        if model.nkey:
            mujoco.mj_resetDataKeyframe(model, data, model.key("scene_start").id)
        mujoco.mj_forward(model, data)
        model.vis.global_.offwidth = 720
        model.vis.global_.offheight = 540
        with mujoco.Renderer(model, height=540, width=720) as renderer:
            for camera in cameras:
                renderer.update_scene(data, camera=camera)
                rgb = renderer.render()
                cv2.imwrite(str(output / f"{filename}_{camera}.png"), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
    # Test object-only resting dynamics. This does not validate grasp friction.
    m = mujoco.MjModel.from_xml_path(str(folder / "cup_inspection.xml"))
    d = mujoco.MjData(m)
    for _ in range(1000):
        mujoco.mj_step(m, d)
    if not np.isfinite(d.qpos).all() or np.linalg.norm(d.qvel) > 0.02 or not -0.003 < d.qpos[2] < 0.005:
        raise ValueError("水壶静置检查失败，请查看模型接触参数")
    write_json(
        output / "validation.json",
        {
            "model_compiled": True,
            "rest_test_seconds": 2,
            "rest_qpos": d.qpos.tolist(),
            "grasp_dynamics_calibrated": False,
        },
    )
    print(f"场景和预览已更新：{folder / 'scene.xml'}\n质量待测、摩擦待测；当前仅为尺寸参考模型。", flush=True)


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def audit_rgbd(folder):
    """Validate aligned RGB/uint16 depth and report coverage, not accuracy."""
    import cv2
    import numpy as np

    folder = Path(folder)
    intrinsic = json.loads((folder / "intrinsic.json").read_text())
    scale = float(intrinsic["depth_scale"])
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError("缺少有效 depth_scale，不能恢复米制尺寸")
    colors = sorted((folder / "color").glob("*.jpg")) + sorted((folder / "color").glob("*.png"))
    colors = sorted(colors)
    depths = sorted((folder / "depth").glob("*.png"))
    if len(colors) != len(depths) or len(colors) < 3 or any(c.stem != d.stem for c, d in zip(colors, depths)):
        raise ValueError("需要至少 3 对同名、对齐的 RGB/深度帧")
    coverage, center_coverage = [], []
    for i, (color_file, depth_file) in enumerate(zip(colors, depths)):
        depth = cv2.imread(str(depth_file), cv2.IMREAD_UNCHANGED)
        color = cv2.imread(str(color_file))
        if (
            depth is None
            or color is None
            or depth.dtype != np.uint16
            or depth.ndim != 2
            or color.shape[:2] != depth.shape
        ):
            raise ValueError(f"RGB/深度不匹配或不是原始 uint16：{depth_file.name}")
        h, w = depth.shape
        if (w, h) != (intrinsic["width"], intrinsic["height"]):
            raise ValueError("相机内参与图像尺寸不匹配")
        valid = depth > 0
        coverage.append(float(valid.mean()))
        center_coverage.append(float(valid[h // 4 : 3 * h // 4, w // 4 : 3 * w // 4].mean()))
        if i == len(depths) // 2:
            cv2.imwrite(str(folder.parent / "rgb.png"), color)
            meters = depth.astype(float) / scale
            vmax = max(0.1, float(np.percentile(meters[valid], 95))) if valid.any() else 1.0
            preview = cv2.applyColorMap(np.uint8(np.clip(meters / vmax, 0, 1) * 255), cv2.COLORMAP_TURBO)
            preview[~valid] = 0
            cv2.imwrite(str(folder.parent / "depth.png"), preview)
    return {
        "frames": len(depths),
        "depth_scale_units_per_meter": scale,
        "nonzero_depth_fraction_mean": float(np.mean(coverage)),
        "center_nonzero_depth_fraction_mean": float(np.mean(center_coverage)),
        "warning": "非零深度比例不等于几何准确度；反光错误深度可能仍为非零。",
    }


def inspect_bag(root, name, bag, seconds, stride):
    import open3d as o3d

    source = Path(bag).expanduser().resolve()
    if source.suffix.lower() != ".bag" or not source.is_file():
        raise ValueError("请选择电脑上的 RealSense Viewer .bag 录像文件")
    output = run_dir(root, name)
    output.mkdir(parents=True, exist_ok=False)
    manifest = {
        "schema": "scene_modeling.v1",
        "status": "importing",
        "name": name,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "source": str(source),
        "source_bytes": source.stat().st_size,
        "profile": "environment",
        "open3d_commit": OPEN3D_COMMIT,
        "calibrated": False,
        "world_aligned": False,
        "collision_ready": False,
        "seconds_requested": seconds,
        "frame_stride": stride,
    }
    write_json(output / "manifest.json", manifest)
    try:
        print("校验原始文件并导出对齐的 RGB/原始深度…", flush=True)
        manifest["source_sha256"] = sha256(source)
        reader = o3d.t.io.RSBagReader()
        if not reader.open(str(source)):
            raise ValueError("无法打开录像，需要 RealSense Viewer 录制的 RGB + Depth .bag（普通 ROS bag 不适用）")
        try:
            reader.save_frames(str(output / "rgbd"), 0, int(seconds * 1e6))
        finally:
            reader.close()
        # Subsample derived frames only; raw .bag is never changed or duplicated.
        for directory in ("color", "depth"):
            for i, path in enumerate(sorted((output / "rgbd" / directory).iterdir())):
                if i % stride:
                    path.unlink()
        manifest["quality"] = audit_rgbd(output / "rgbd")
        if manifest["quality"]["nonzero_depth_fraction_mean"] < 0.05:
            raise ValueError("有效深度过少，先检查录制模式、距离和反光")
        manifest["status"] = "imported"
    except (Exception, KeyboardInterrupt) as exc:
        manifest.update(status="failed", error=str(exc) or "用户停止了处理；请用新扫描名称重试")
        raise
    finally:
        write_json(output / "manifest.json", manifest)
    print(json.dumps(manifest["quality"], ensure_ascii=False, indent=2), flush=True)
    print(f"导入完成：{output}；先检查 RGB / 深度预览，再执行重建。", flush=True)


def reconstruct(root, name):
    import numpy as np
    import open3d as o3d

    output = run_dir(root, name)
    manifest = json.loads((output / "manifest.json").read_text())
    if manifest["status"] != "imported":
        raise ValueError("只能重建尚未处理的已导入扫描；重试请使用新的扫描名称")
    script = check_checkout(root)
    dataset = output / "rgbd"
    quality = audit_rgbd(dataset)
    cfg = {
        "path_dataset": str(dataset) + "/",
        "path_intrinsic": str(dataset / "intrinsic.json"),
        "depth_scale": quality["depth_scale_units_per_meter"],
        "depth_min": 0.15,
        "depth_max": 2.5,
        "voxel_size": 0.02,
        "depth_diff_max": 0.03,
        "tsdf_cubic_size": 1.536,
        "n_frames_per_fragment": 100,
        "n_keyframes_per_n_frame": 5,
        "icp_method": "color",
        "global_registration": "ransac",
        "python_multi_threading": False,
    }
    write_json(output / "reconstruction_config.json", cfg)
    manifest.update(status="reconstructing", quality=quality)
    write_json(output / "manifest.json", manifest)
    try:
        # The upstream example inserts adjacent edges even when odometry fails.
        # Check them first so a corrupted reconstruction is not reported as usable.
        intrinsic = o3d.io.read_pinhole_camera_intrinsic(cfg["path_intrinsic"])
        options = o3d.pipelines.odometry.OdometryOption()
        options.depth_min, options.depth_max, options.depth_diff_max = 0.15, 2.5, 0.03
        colors = sorted((dataset / "color").iterdir())
        depths = sorted((dataset / "depth").glob("*.png"))
        previous, failed = None, []
        for i, (color, depth) in enumerate(zip(colors, depths)):
            rgbd = o3d.geometry.RGBDImage.create_from_color_and_depth(
                o3d.io.read_image(str(color)),
                o3d.io.read_image(str(depth)),
                depth_scale=cfg["depth_scale"],
                depth_trunc=2.5,
            )
            if previous is not None:
                success, _, _ = o3d.pipelines.odometry.compute_rgbd_odometry(
                    previous,
                    rgbd,
                    intrinsic,
                    np.eye(4),
                    o3d.pipelines.odometry.RGBDOdometryJacobianFromHybridTerm(),
                    options,
                )
                if not success:
                    failed.append([i - 1, i])
            previous = rgbd
        manifest["adjacent_odometry_failed_pairs"] = failed
        if failed:
            raise ValueError(f"{len(failed)} 对相邻帧跟踪失败；请慢速重录并保留有纹理的静止背景。")
        subprocess.run(
            [
                sys.executable,
                str(script),
                "--config",
                str(output / "reconstruction_config.json"),
                "--make",
                "--register",
                "--refine",
                "--integrate",
            ],
            check=True,
            env={**os.environ, "OMP_NUM_THREADS": "4", "OPENBLAS_NUM_THREADS": "4"},
        )
        mesh_path = dataset / "scene/integrated.ply"
        mesh = o3d.io.read_triangle_mesh(str(mesh_path))
        if mesh.is_empty() or not mesh.has_triangles() or not np.isfinite(np.asarray(mesh.vertices)).all():
            raise ValueError("重建没有产生有效三角网格，请检查原始深度与相机运动")
        shutil.copyfile(mesh_path, output / "mesh.ply")
        indices = np.linspace(0, len(mesh.vertices) - 1, min(16000, len(mesh.vertices)), dtype=int)
        points = np.asarray(mesh.vertices)[indices]
        colors = np.asarray(mesh.vertex_colors)[indices] if mesh.has_vertex_colors() else np.full_like(points, 0.7)
        write_json(
            output / "points.json",
            {"points": np.round(points, 5).tolist(), "colors": np.round(colors * 255).astype(int).tolist()},
        )
        manifest.update(
            status="reconstructed",
            vertices=len(mesh.vertices),
            triangles=len(mesh.triangles),
            extent_m=mesh.get_axis_aligned_bounding_box().get_extent().tolist(),
            voxel_length_m=0.003,
            coordinate_frame="first camera; not robot/world",
            note="几何重建完成；仍需裁剪、桌面/机器人坐标对齐与独立碰撞建模。",
        )
    except (Exception, KeyboardInterrupt) as exc:
        manifest.update(status="failed", error=str(exc) or "用户停止了处理；请用新扫描名称重试")
        raise
    finally:
        write_json(output / "manifest.json", manifest)
    print(f"重建完成：{output / 'mesh.ply'}\n可在网页旋转检查点云；尚未载入机器人碰撞环境。", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("operation", choices=["setup", "reference", "inspect", "reconstruct"])
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[3])
    parser.add_argument("--name", default="table_scan")
    parser.add_argument("--bag", default="")
    parser.add_argument("--seconds", type=float, default=20.0)
    parser.add_argument("--stride", type=int, default=3)
    args = parser.parse_args()
    args.root = args.root.resolve()
    run_name(args.name)
    if not 1 <= args.seconds <= 120 or not 1 <= args.stride <= 10:
        parser.error("导入时长 1–120 秒；抽帧间隔 1–10")
    if args.operation in ("inspect", "reconstruct") and Path(sys.prefix) != engine(args.root).parent.parent:
        if not engine(args.root).exists():
            parser.error("请先执行「安装 / 检查重建工具」")
        env = {**os.environ, "OMP_NUM_THREADS": "4", "OPENBLAS_NUM_THREADS": "4"}
        return subprocess.call(
            [str(engine(args.root)), "-m", "gear_sonic.scripts.model_scene", *sys.argv[1:]], cwd=args.root, env=env
        )
    if args.operation == "setup":
        setup(args.root)
    elif args.operation == "reference":
        reference(args.root)
    elif args.operation == "inspect":
        inspect_bag(args.root, args.name, args.bag, args.seconds, args.stride)
    else:
        reconstruct(args.root, args.name)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
