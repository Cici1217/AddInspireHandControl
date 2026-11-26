"""Command plans for the console, including retained legacy commands."""

from pathlib import Path

from .configuration import alignment


def build_steps(self):
    from .legacy.rgbd import run_dir

    c = self.c
    common = ["--root", c["local.root"]]
    if c["modeling.workflow"] == "mujoco":
        self.py(
            "nerf_mujoco",
            "转换神经网格 → MuJoCo 场景",
            "reconstruct_nerf",
            ["mujoco", *common, "--recipe", c["modeling.recipe"]],
            deps=[],
            resources=["local:scene_conversion"],
            note="读取配置中的米制变换，保留纹理网格，使用 CoACD 生成碰撞体与 G1 场景。",
        )
        self.py(
            "nerf_validate",
            "验证 MuJoCo 加载与接触并生成预览",
            "validate_reconstructed_scene",
            [*common, "--recipe", c["modeling.recipe"]],
            deps=["nerf_mujoco"],
            env={"MUJOCO_GL": "egl"},
            resources=["local:scene_conversion"],
            note="检查 G1 接口、初始碰撞、桌面与地面落物，生成实际 MuJoCo 渲染。",
        )
        return
    if c["modeling.workflow"] in ("rialto", "rialto_export"):
        command = [c["local.sim_python"], "-m", "gear_sonic.scene_modeling", *common]
        if c["modeling.workflow"] == "rialto_export":
            output = str(Path(c["local.root"]) / "scenes/inspire" / c["modeling.name"])
            self.add(
                "rialto_export",
                "导出并校验 G1 MuJoCo 场景",
                command
                + [
                    "export",
                    "--project",
                    c["modeling.project"],
                    "--revision",
                    str(c["modeling.revision"]),
                    "--name",
                    c["modeling.name"],
                    "--sim-python",
                    c["local.sim_python"],
                    "--alignment",
                    *map(str, alignment(c["modeling.alignment"])),
                ],
                deps=[],
                resources=["local:scene_conversion", "output:" + output],
                outputs=[output],
                note="读取准备好的 USDZ，生成凸碰撞，检查质量、静置接触和 G1 接口；通过后加入场景库。",
            )
            return
        self.add(
            "rialto_setup",
            "安装 / 更新 RialTo 作者编辑器",
            command + ["editor"],
            deps=[],
            resources=["local:rialto_setup"],
            note="复用 RialToGUI 9f01914。安装完成后在上方创建场景，或选择已有场景添加物体。",
        )
        self.add(
            "rialto_tools",
            "安装 / 检查 MuJoCo 转换工具",
            command + ["setup"],
            deps=[],
            resources=["local:scene_conversion"],
            note="独立 Python 3.12 与 MuJoCo USD 导入器；G1 使用公共配置中的仿真环境。",
        )
        return
    if c["modeling.workflow"] == "nerfstudio":
        args = [*common, "--name", c["modeling.name"]]
        output = str(Path(c["local.root"]) / "outputs/scene_modeling/reconstruction" / c["modeling.name"])
        self.py(
            "nerf_setup",
            "安装 / 检查 Nerfstudio",
            "reconstruct_nerf",
            ["setup", *common],
            deps=[],
            resources=["local:nerfstudio_setup"],
            note="RialTo 附录 XII：nerfacto + Poisson。独立环境，支持此电脑的 RTX 5090。",
        )
        self.py(
            "nerf_process",
            "处理照片 / Polycam RGB-D",
            "reconstruct_nerf",
            ["process", *args, "--images", c["modeling.images"]],
            deps=["nerf_setup"],
            resources=["output:" + output],
            outputs=[output],
        )
        self.py(
            "nerf_train",
            "训练 Nerfacto / Depth-Nerfacto",
            "reconstruct_nerf",
            ["train", *args, "--iterations", c["modeling.iterations"]],
            deps=["nerf_process"],
            resources=["local:nerfstudio_gpu", "output:" + output],
            outputs=[output],
            note="RGB 照片用 nerfacto；Polycam RGB-D 用 depth-nerfacto；预测法线供 Poisson 重建。",
        )
        self.py(
            "nerf_export",
            "Poisson 导出纹理网格与 GLB",
            "reconstruct_nerf",
            ["export", *args],
            deps=["nerf_train"],
            resources=["local:nerfstudio_gpu", "output:" + output],
            outputs=[output + "/mesh"],
            note="导出 mesh/asset.glb，在 RialTo 编辑器中导入；照片重建的物理尺度需用实测长度标定。",
        )
        return
    if c["modeling.workflow"] == "reference":
        self.py(
            "model_reference",
            "生成水壶场景与预览",
            "model_scene",
            ["reference", *common],
            env={"MUJOCO_GL": "egl"},
            deps=[],
            resources=["local:scene_modeling_reference"],
            outputs=[str(Path(c["local.root"]) / "scenes/inspire/rigid_tabletop/preview")],
            note=(
                "采用已确认尺寸；桌高 72 cm，壶高 21 cm、直径 11 cm。"
                "质量、摩擦、相机标定待测。生成后点击刷新预览，再选用此仿真场景。"
            ),
        )
        return
    output = str(run_dir(c["local.root"], c["modeling.name"]))
    common += ["--name", c["modeling.name"]]
    self.py(
        "model_tools",
        "安装 / 检查重建工具",
        "model_scene",
        ["setup", *common],
        deps=[],
        resources=["local:scene_modeling_tools"],
        note="首次联网下载 Open3D 0.19.0 与官方示例；使用独立 .venv_reconstruction 环境。",
    )
    self.py(
        "model_import",
        "导入录像并检查深度",
        "model_scene",
        [
            "inspect",
            *common,
            "--bag",
            c["modeling.bag"],
            "--seconds",
            c["modeling.seconds"],
            "--stride",
            c["modeling.stride"],
        ],
        deps=["model_tools"],
        resources=["output:" + output],
        outputs=[output],
        note=(
            "填写本机 RealSense Viewer .bag 路径。保留原文件；同名输出不会覆盖。导入后刷新预览，检查 RGB 与深度。"
        ),
    )
    self.py(
        "model_reconstruct",
        "运行 Open3D 重建",
        "model_scene",
        ["reconstruct", *common],
        deps=["model_import"],
        resources=["output:" + output],
        outputs=[output],
        note="估计相机轨迹并融合为米制网格。跟踪失败会停止并提示重录。结果可旋转预览，仍需坐标对齐和碰撞建模才能用于抓取。",
    )
