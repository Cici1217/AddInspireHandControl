# Scene 建模：RialTo → G1 MuJoCo

**所有建模代码、页面、说明和测试统一在本目录。** 从这里进入即可；控制台只保留接线和旧命令兼容入口。

```text
gear_sonic/scene_modeling/             # 唯一维护入口
├── README.md                         # 当前流程与文件位置
├── __main__.py                       # setup / editor / export 命令
├── configuration.py / plans.py       # 页面参数和执行任务
├── projects.py / api.py              # 项目版本、USDZ 保存与控制台接口
├── converter.py                     # RialTo USDZ → MuJoCo MJCF
├── validate.py                      # 用 G1 仿真 Python 校验
├── requirements.txt / requirements.lock
├── editor/                          # 作者 GUI 的安装与本地适配
├── ui/                              # Scene 建模页面 JS / CSS
├── tests/                           # 单元、物理和浏览器测试
├── docs/                            # 历史调研、审计和旧流程说明
└── legacy/                          # 旧 RGB-D / 神经重建 / 手工模型实现

outputs/scene_modeling/               # 运行数据和工具，不混进源码
├── projects/<项目编号>/              # 场景元数据与编辑器保存版本
│   └── exports/revision_000001/scene.usdz
├── reconstruction/                  # 历史神经重建结果
├── tools/                           # RialToGUI、usd_env 等独立工具环境
└── legacy_rgbd/                     # 历史 RGB-D 工具与记录

scenes/inspire/<场景名称>/             # 校验通过的仿真资产，供现有 G1 场景选择器使用
├── scene.xml                        # G1 + 环境，引用原有机器人模型
├── environment.xml                  # 固定背景和独立动态物体
├── textures/                        # 打包贴图（有贴图时）
├── source.usdz                      # 对应版本的原始 RialTo 导出
└── manifest.json                    # 来源、变换、质量、转换和校验记录
```

`scenes/` 是仿真器既有资产接口；建模实现不放在那里。旧 `gear_sonic/scripts/{model_scene,reconstruct_nerf,export_scene_mujoco,validate_reconstructed_scene}.py` 和 `utils/console/{scene_projects,rialto_setup,modeling}.py` 只是兼容转发。旧输出路径和 `.venv_nerfstudio` / `.venv_reconstruction` 保留软链接，已有记录及命令仍能找到数据。

## 做一张桌子上的抓取任务

1. 在 Scene 建模页点击「安装 / 检查建模工具」，执行下方编辑器和转换工具安装步骤。
2. 扫描**固定桌面和背景**；抓取物体单独扫描。按论文选择 Polycam（大场景）、AR Code（可环绕独立物体），或 Nerfacto + Poisson（细结构）。它们是不同采集选择，不是依次执行的步骤。
3. 将带纹理的网格转换为 GLB，在 RialTo 中创建场景：导入背景、添加独立物体。也可切分整体扫描，但必须移除背景中同一物体的原网格，避免重复碰撞。一个多网格物体需要在编辑器整理成预期刚体。
4. 用实测桌高和已知长度校正到**米**，调整摆放；背景固定，抓取物体启用动态刚体。MuJoCo 路线选择 `convexDecomposition`，设置物体质量和摩擦。
5. 点击编辑器「准备 MuJoCo 导出」，回到 Scene 建模页，刷新并选择该项目。填写新场景名称和相对 G1 的位置，点击「生成 MuJoCo 导出任务」，再执行下方导出步骤。
6. 校验通过后，在身体控制或遥操的仿真页面选择 **Inspire → 对应场景名称**。同一张桌子上的不同物体布局可保存为新版本，用不同名称导出。

导出不会启动 SONIC、DDS 或真机。需要检查仿真初始站位和手臂路径后，再运行你的控制与抓取任务。

## 命令行

从仓库根目录运行：

```bash
python3 -m gear_sonic.scene_modeling editor
python3 -m gear_sonic.scene_modeling setup
python3 -m gear_sonic.scene_modeling export \
  --project <项目编号> --revision <已准备的版本号> --name my_table \
  --alignment 0 0 0 0 --sim-python .venv_sim/bin/python
```

安装器使用 `uv` 创建 `outputs/scene_modeling/tools/usd_env`（Python 3.12），安装锁定的 MuJoCo 4.0 USD 导入器及 CoACD。转换后用 `--sim-python` 指定的实际 G1 环境重新加载校验；本机已验证 MuJoCo 3.12。转换依赖升级不要求同时升级 G1 控制环境。

`--alignment` 是 **x y z yaw**：位置单位米、朝向单位度。先将 RialTo 的 Y 向上转换为 MuJoCo Z 向上，即 `(x,y,z) → (x,-z,y)`，再绕 Z 轴旋转并平移。已经是 Z 向上的 USD 不重复旋转。尺度需在编辑器校准，这四项不做缩放。

已有导出目录不覆盖；编辑器修改后需重新准备 USDZ。版本不匹配、未准备 USDZ、转换或物理校验失败均不发布新场景，失败原因进入页面任务终端。

## 论文方法与适配范围

扫描、人工切分、位姿编辑和 USD 导出沿用 [RialTo III-B](https://arxiv.org/html/2403.03949v3#S3.SS2) 与 [作者 GUI](https://github.com/real-to-sim-to-real/RialToGUI)。GUI 固定提交 `9f0191453d7884d6eaf301a12e6f1cdb24a0ae28`，本地补丁集中在 `editor/`。

论文仿真后端是 Isaac Sim。本项目通过 [MuJoCo 官方 USD 导入器](https://mujoco.readthedocs.io/en/stable/OpenUSD/importing.html)读取编辑结果，再用 [CoACD](https://github.com/SarahWeiii/CoACD)生成真实的凸碰撞部件，保持每网格最多 32 凸包、每包最多 64 顶点。可视纹理网格单独保留，不参与接触。质量按 USD 记录保留，惯量由碰撞几何估计后按质量缩放。

当前支持固定背景与独立动态刚体，适用于先准备桌面抓取场景。**带关节物体、运动学驱动、PhysX SDF 和非零恢复系数会明确报错**；仍可用编辑器导出原 USDZ 供 Isaac Sim 使用。MuJoCo 的摩擦和求解器不与 PhysX 数值等价；论文默认 0.41 kg、摩擦 0.5 是初值，不代替实测。

校验包括实际 G1 环境编译、每个物体的自由关节与质量、2 秒落物后的稳定接触，以及 G1 原有身体、关节、执行器和传感器接口。场景碰撞体接受 Inspire 手部的碰撞分组（bit 2）。测试还覆盖真实手掌碰撞与物体响应、凹形间隙保留、纹理随场景打包、位置变换、推动响应和失败不发布。它们验证软件链路，不代表已验证真实扫描精度、控制稳定性或抓取成功率。

## 验证

```bash
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 .venv_sim/bin/python -m pytest \
  gear_sonic/scene_modeling/tests gear_sonic/tests/test_console.py -q
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 outputs/scene_modeling/tools/usd_env/bin/python -m pytest \
  gear_sonic/scene_modeling/tests/test_conversion.py -q
```

浏览器检查见 `tests/mujoco_browser.mjs` 和 `tests/console_modeling_browser.mjs`；前者用 `tests/fixture_assets.py` 生成的桌面/方块 GLB 检查完整链路。使用独立控制台配置目录运行测试，产生的项目和场景只用于验收。

历史方法对比和旧审计保存在 `docs/`，描述的是当时的实现；当前入口和支持范围以本文件为准。旧辅助重建实现保存在 `legacy/`，不作为本页的并行建模路线。
