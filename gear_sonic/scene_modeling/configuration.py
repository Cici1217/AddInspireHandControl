"""Scene modeling fields and validation used by the host console."""

import math
import re

FIELDS = [
    ("workflow", "建模步骤", "rialto"),
    ("project", "RialTo 项目", ""),
    ("revision", "场景版本", 0),
    ("alignment", "相对 G1 的位置 x y z（米）与朝向（度）", "0 0 0 0"),
    ("name", "导出场景名称", "table_scan"),
    # Retained for old command lines and profiles; not shown as parallel workflows.
    ("bag", "RealSense .bag 文件路径", ""),
    ("images", "照片目录 / Polycam 原始 ZIP", ""),
    ("recipe", "MuJoCo 场景配置 JSON", ""),
    ("iterations", "Nerfacto 训练步数", 30000),
    ("seconds", "导入前多少秒", 20.0),
    ("stride", "抽帧间隔", 3),
]
WORKFLOWS = ["rialto", "rialto_export", "nerfstudio", "mujoco", "reference", "scan"]


def scene_name(name):
    if (
        not isinstance(name, str)
        or name == "reference"
        or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,79}", name)
    ):
        raise ValueError("场景名称须为 1–80 位英文、数字、下划线或连字符，以字母或数字开头")
    return name


def alignment(value):
    try:
        numbers = [float(v) for v in value.split()]
    except (AttributeError, ValueError) as exc:
        raise ValueError("场景对齐需填写四个数：x y z yaw") from exc
    if len(numbers) != 4 or not all(math.isfinite(v) for v in numbers):
        raise ValueError("场景对齐需填写四个有限数：x y z yaw")
    return numbers


def validate(config):
    scene_name(config["modeling.name"])
    alignment(config["modeling.alignment"])
    if config["modeling.workflow"] == "rialto_export":
        if not re.fullmatch(r"[a-f0-9]{32}", config["modeling.project"]):
            raise ValueError("请选择已准备导出的 RialTo 项目")
        if config["modeling.revision"] < 1:
            raise ValueError("请先在编辑器保存并准备 MuJoCo 导出")
    if not 1 <= config["modeling.iterations"] <= 1000000:
        raise ValueError("Nerfacto 训练步数应为 1–1000000")
    if not 1 <= config["modeling.seconds"] <= 120 or not 1 <= config["modeling.stride"] <= 10:
        raise ValueError("扫描导入时长 1–120 秒；抽帧间隔 1–10")
