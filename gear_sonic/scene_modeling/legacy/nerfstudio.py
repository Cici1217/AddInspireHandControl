"""Official Nerfstudio nerfacto/depth-nerfacto -> Poisson textured geometry.

Uses author CLIs. This module manages paths, environments and asset conversion,
not reconstruction algorithms. RialTo Appendix XII motivates the RGB branch;
the RGB-D branch uses Nerfstudio's DS-NeRF supervision. MuJoCo is our integration.
Validated target: Ubuntu 24.04 / RTX 5090.
"""

import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import urllib.request
import zipfile

from gear_sonic.scene_modeling.legacy.rgbd import run_name, write_json

NS_VERSION = "1.1.5"
TCNN_COMMIT = "3c7931caab7b691c6f30dffe20952ed727d935b9"


def paths(root):
    root = Path(root).resolve()
    return root / "outputs/scene_modeling/tools/nerfstudio_env", root / "outputs/scene_modeling/tools"


def environment(root):
    venv, tools = paths(root)
    cuda = tools / "cuda128/usr/local/cuda-12.8"
    lib = tools / "colmap_runtime/usr/lib/x86_64-linux-gnu"
    return {
        **os.environ,
        "CUDA_HOME": str(cuda),
        "MAX_JOBS": "4",
        "QT_QPA_PLATFORM": "offscreen",
        "OMP_NUM_THREADS": "4",
        "TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD": "1",
        "PATH": f"{venv}/bin:{tools}/colmap_runtime/usr/bin:{cuda}/bin:" + os.environ.get("PATH", ""),
        "LD_LIBRARY_PATH": f"{lib}:{cuda}/lib64:" + os.environ.get("LD_LIBRARY_PATH", ""),
    }


def setup(root):
    venv, tools = paths(root)
    tools.mkdir(parents=True, exist_ok=True)
    uv = shutil.which("uv") or str(Path.home() / ".local/bin/uv")
    python = venv / "bin/python"
    if not python.exists():
        subprocess.run([uv, "venv", str(venv), "--python", sys.executable], check=True)
    subprocess.run(
        [
            uv,
            "pip",
            "install",
            "--python",
            str(python),
            "torch==2.7.1",
            "torchvision==0.22.1",
            "--index-url",
            "https://download.pytorch.org/whl/cu128",
        ],
        check=True,
    )
    subprocess.run(
        [
            uv,
            "pip",
            "install",
            "--python",
            str(python),
            "nerfstudio==" + NS_VERSION,
            "numpy==1.26.4",
            "torch==2.7.1+cu128",
            "torchvision==0.22.1+cu128",
            "usd-core",
            "coacd==1.0.14",
            "--extra-index-url",
            "https://download.pytorch.org/whl/cu128",
            "--index-strategy",
            "unsafe-best-match",
        ],
        check=True,
    )
    # An isolated CUDA 12.8 compiler is required for Blackwell, unlike system 12.0.
    lock = Path(__file__).resolve().parent / "cuda128_packages.json"
    for package in json.loads(lock.read_text()).values():
        archive = tools / "cuda_debs" / Path(package["Filename"]).name
        archive.parent.mkdir(exist_ok=True)
        if not archive.exists():
            urllib.request.urlretrieve(
                "https://developer.download.nvidia.com/compute/cuda/repos/ubuntu2404/x86_64/"
                + package["Filename"],
                archive,
            )
        if hashlib.sha256(archive.read_bytes()).hexdigest() != package["SHA256"]:
            raise ValueError("CUDA 下载文件校验失败：" + archive.name)
        subprocess.run(["dpkg-deb", "-x", str(archive), str(tools / "cuda128")], check=True)
    if (
        not (tools / "colmap_runtime/usr/bin/colmap").exists()
        or subprocess.run(
            [str(tools / "colmap_runtime/usr/bin/colmap"), "-h"],
            env=environment(root),
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        ).returncode
    ):
        debs = tools / "colmap_debs"
        debs.mkdir(exist_ok=True)
        subprocess.run(
            [
                "apt-get",
                "download",
                "colmap",
                "libmetis5",
                "libceres4t64",
                "libgoogle-glog0v6t64",
                "libcholmod5",
                "libspqr4",
                "libgflags2.2",
                "libamd3",
                "libcolamd3",
                "libcamd3",
                "libccolamd3",
                "libsuitesparseconfig7",
            ],
            cwd=debs,
            check=True,
        )
        for archive in debs.glob("*.deb"):
            subprocess.run(["dpkg-deb", "-x", str(archive), str(tools / "colmap_runtime")], check=True)
    subprocess.run(
        [
            uv,
            "pip",
            "install",
            "--python",
            str(python),
            "--no-build-isolation",
            f"git+https://github.com/NVlabs/tiny-cuda-nn.git@{TCNN_COMMIT}#subdirectory=bindings/torch",
        ],
        env=environment(root),
        check=True,
    )
    check(root)


def check(root):
    venv, _ = paths(root)
    subprocess.run(
        [
            str(venv / "bin/python"),
            "-c",
            "import torch,tinycudann,nerfstudio,nerfacc; "
            'assert torch.cuda.is_available(); print("Nerfstudio GPU:",torch.cuda.get_device_name(0))',
        ],
        env=environment(root),
        check=True,
    )
    subprocess.run(["colmap", "-h"], env=environment(root), check=True, stdout=subprocess.DEVNULL)
    print("Nerfstudio / nerfacto / Poisson / COLMAP 环境已就绪。", flush=True)


def work(root, name):
    base = Path(root).resolve() / "outputs/scene_modeling/reconstruction"
    result = base / run_name(name)
    if result.is_symlink():
        raise ValueError("重建目录不能为外部链接")
    return result


def process(root, name, images):
    source = Path(images).expanduser().resolve()
    if source.suffix.lower() == ".zip" or (source / "keyframes/cameras").is_dir():
        return process_polycam(root, name, source)
    if not source.is_dir():
        raise ValueError("请填写环绕照片所在目录")
    if len([p for p in source.iterdir() if p.suffix.lower() in (".jpg", ".jpeg", ".png")]) < 8:
        raise ValueError("需要至少 8 张照片；完整环绕拍摄建议提供更多重叠视角")
    output = work(root, name)
    output.mkdir(parents=True, exist_ok=False)
    write_json(
        output / "method.json",
        {
            "method": "RialTo Appendix XII / Nerfstudio nerfacto + Poisson",
            "paper": "https://arxiv.org/html/2403.03949v3#S12",
            "nerfstudio_version": NS_VERSION,
            "source_images": str(source),
            "geometry_target_mm": 0.5,
            "metrology_status": "unmeasured",
        },
    )
    subprocess.run(
        [
            str(paths(root)[0] / "bin/ns-process-data"),
            "images",
            "--data",
            str(source),
            "--output-dir",
            str(output / "dataset"),
            "--no-gpu",
            "--num-downscales",
            "0",
        ],
        env=environment(root),
        check=True,
    )


def process_polycam(root, name, source):
    """Official Polycam parser, then retain high-confidence native depth samples."""
    output = work(root, name)
    output.mkdir(parents=True, exist_ok=False)
    source = Path(source)
    if source.is_file():
        raw = output / "raw"
        raw.mkdir()
        with zipfile.ZipFile(source) as archive:
            for item in archive.infolist():
                if not (raw / item.filename).resolve().is_relative_to(raw.resolve()):
                    raise ValueError("Archive path escapes raw directory")
            archive.extractall(raw)
        matches = list(raw.glob("**/keyframes/cameras"))
        if len(matches) != 1:
            raise ValueError("Expected one Polycam keyframes/cameras directory")
        source = matches[0].parent.parent
    dataset = output / "dataset"
    subprocess.run(
        [
            str(paths(root)[0] / "bin/ns-process-data"),
            "polycam",
            "--data",
            str(source),
            "--output-dir",
            str(dataset),
            "--use-depth",
            "--use-uncorrected-images",
            "--num-downscales",
            "0",
            "--max-dataset-size",
            "-1",
            "--min-blur-score",
            "0",
            "--crop-border-pixels",
            "0",
        ],
        env=environment(root),
        check=True,
    )
    # The parser numbers files sequentially; its original sorted camera order is retained
    # because min_blur_score=0 and max_dataset_size=-1 disable frame rejection/subsampling.
    code = r"""
import json,sys,numpy as np
from pathlib import Path
from PIL import Image
raw=Path(sys.argv[1]);dataset=Path(sys.argv[2]);meta=json.loads((dataset/'transforms.json').read_text())
depths=sorted((raw/'keyframes/depth').glob('*.png'))
assert len(depths)==len(meta['frames']), 'Depth/frame count mismatch'
kept=0;total=0
for frame,depth in zip(meta['frames'],depths):
 d=np.array(Image.open(depth));c=np.array(Image.open(raw/'keyframes/confidence'/depth.name))
 mask=(c==255)&(d>=150)&(d<=3500);kept+=int(mask.sum());total+=mask.size
 d[~mask]=0
 with Image.open(dataset/frame['file_path']) as rgb:size=rgb.size
 Image.fromarray(d).resize(size,Image.Resampling.NEAREST).save(dataset/frame['depth_file_path'])
meta['depth_unit_scale_factor']=.001
(dataset/'transforms.json').write_text(json.dumps(meta,indent=2))
print(f'High-confidence depth samples: {kept}/{total}')
"""
    subprocess.run(
        [str(paths(root)[0] / "bin/python"), "-c", code, str(source), str(dataset)],
        env=environment(root),
        check=True,
    )
    write_json(
        output / "method.json",
        {
            "method": "Nerfstudio depth-nerfacto / DS-NeRF + Poisson",
            "source": str(source),
            "depth_confidence": 255,
            "depth_range_m": [0.15, 3.5],
            "units": "meters from Polycam RGB-D",
            "metrology_status": "unmeasured",
            "nerfstudio_version": NS_VERSION,
        },
    )


def train(root, name, iterations, dataset=None, method="auto"):
    output = work(root, name)
    dataset = Path(dataset).resolve() if dataset else output / "dataset"
    if not (dataset / "transforms.json").is_file():
        raise ValueError("先完成照片和相机位姿处理")
    frames = json.loads((dataset / "transforms.json").read_text())["frames"]
    has_depth = bool(frames) and all("depth_file_path" in f for f in frames)
    if method == "auto":
        method = "depth-nerfacto" if has_depth else "nerfacto"
    if method == "depth-nerfacto" and not has_depth:
        raise ValueError("depth-nerfacto 需要每帧深度路径")
    target = output / "training" / name / method / "run"
    if target.exists():
        raise ValueError("训练输出已存在，请使用新名称保留原版本")
    subprocess.run(
        [
            str(paths(root)[0] / "bin/ns-train"),
            method,
            "--data",
            str(dataset),
            "--output-dir",
            str(output / "training"),
            "--experiment-name",
            name,
            "--timestamp",
            "run",
            "--vis",
            "tensorboard",
            "--max-num-iterations",
            str(iterations),
            "--pipeline.model.predict-normals",
            "True",
            "nerfstudio-data",
            "--downscale-factor",
            "1",
        ],
        env=environment(root),
        check=True,
    )


def training_config(output):
    configs = list((Path(output) / "training").glob("*/*/*/config.yml"))
    if len(configs) != 1:
        raise ValueError(f"需要唯一训练配置，找到 {len(configs)} 个：{output}")
    return configs[0]


def export(root, name):
    output = work(root, name)
    config = training_config(output)
    mesh = output / "mesh"
    if mesh.exists():
        raise ValueError("网格输出已存在，请保留原版本后使用新名称")
    subprocess.run(
        [
            str(paths(root)[0] / "bin/ns-export"),
            "poisson",
            "--load-config",
            str(config),
            "--output-dir",
            str(mesh),
            "--target-num-faces",
            "200000",
            "--save-point-cloud",
            "True",
        ],
        env=environment(root),
        check=True,
    )
    convert_mesh(root, name, mesh, config)


def convert_mesh(root, name, mesh, config=None):
    # Nerfstudio exports OBJ+textures. GLB is RialToGUI's native import format.
    convert = r"""
import json,sys,numpy as np,trimesh
from pathlib import Path
folder=Path(sys.argv[1]);files=list(folder.glob('*.obj'))
if len(files)!=1:raise ValueError('Expected one exported OBJ')
scene=trimesh.load(files[0],force='scene',process=False)
transform_path=Path(sys.argv[2]).with_name('dataparser_transforms.json')
if transform_path.exists():
    d=json.loads(transform_path.read_text());t=np.eye(4);t[:3,:]=np.asarray(d['transform']);scale=float(d['scale'])
    inv_scale=np.diag([1/scale,1/scale,1/scale,1]);scene.apply_transform(np.linalg.inv(t)@inv_scale)
# GLTF is Y-up; COLMAP-derived Nerfstudio original-world geometry is Z-up.
# Retain the inverse data-parser transform above, then change basis explicitly.
basis=np.array([[1,0,0,0],[0,0,1,0],[0,-1,0,0],[0,0,0,1]],float);scene.apply_transform(basis)
scene.export(folder/'asset.glb')
method_path=folder.parent/'method.json'
method=json.loads(method_path.read_text()) if method_path.exists() else {}
coordinate_info={'source':'Nerfstudio dataset frame','up_axis':'Y','accuracy_measured':False,
                 'basis':basis.tolist(),
                 'metric_scale':method.get('units','requires measured scale reference for monocular photos')}
(folder/'coordinates.json').write_text(json.dumps(coordinate_info,indent=2))
print(folder/'asset.glb')
"""
    subprocess.run(
        [
            str(paths(root)[0] / "bin/python"),
            "-c",
            convert,
            str(mesh),
            str(config or training_config(work(root, name))),
        ],
        env=environment(root),
        check=True,
    )


def mujoco(root, recipe):
    subprocess.run(
        [
            str(paths(root)[0] / "bin/python"),
            "-m",
            "gear_sonic.scripts.export_scene_mujoco",
            "--root",
            str(root),
            "--recipe",
            str(recipe),
        ],
        env=environment(root),
        check=True,
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("operation", choices=["setup", "check", "process", "train", "export", "mujoco"])
    p.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[3])
    p.add_argument("--name", default="object_scan")
    p.add_argument("--images", default="")
    p.add_argument("--iterations", type=int, default=30000)
    p.add_argument("--dataset", type=Path)
    p.add_argument("--method", choices=["auto", "nerfacto", "depth-nerfacto"], default="auto")
    p.add_argument("--recipe", type=Path)
    a = p.parse_args()
    run_name(a.name)
    if not 1 <= a.iterations <= 1000000:
        p.error("训练步数应为 1–1000000")
    if a.operation == "setup":
        setup(a.root)
    elif a.operation == "check":
        check(a.root)
    elif a.operation == "process":
        process(a.root, a.name, a.images)
    elif a.operation == "train":
        train(a.root, a.name, a.iterations, a.dataset, a.method)
    elif a.operation == "export":
        export(a.root, a.name)
    else:
        if not a.recipe:
            p.error("MuJoCo 导出需要 --recipe 场景坐标与碰撞配置 JSON")
        mujoco(a.root, a.recipe)


if __name__ == "__main__":
    main()
