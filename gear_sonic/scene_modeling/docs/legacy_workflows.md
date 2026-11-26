# 历史建模入口（归档）

以下是收拢前的流程记录，旧页面入口已移除。当前建模流程见 [README](../README.md)。

刚体水壶场景：网页「Scene 建模」可生成、预览并选用 `rigid_tabletop`，也可导入 RealSense Viewer `.bag`，运行 Open3D RGB-D 重建并查看点云。使用说明、参数来源及尚未校准的项目见 [建模流程](../../../scenes/inspire/rigid_tabletop/WORKFLOW.txt)。尺寸参考模型可以载入仿真；扫描网格仍需坐标对齐和独立碰撞建模。

Polycam 神经重建到 MuJoCo：网页「Scene 建模 → 神经重建（Nerfstudio）」接受照片目录或包含 RGB、相机位姿、深度、置信度的 Polycam 原始 ZIP。原始 RGB-D 使用官方 `ns-process-data polycam`、高置信度深度筛选、`depth-nerfacto`（DS-NeRF 深度损失）及官方 Poisson 导出；普通照片使用 COLMAP + `nerfacto`。完整 Poisson 网格保存在输出的 `mesh/poisson_mesh.ply`，纹理版本的目标面数为 20 万。官方方法与本项目 MuJoCo 集成分别记录在 `method.json`、`recipe.json` 和 `manifest.json`。

「导出与查看 MuJoCo 场景」读取配置 JSON：纹理 OBJ 路径、Nerfstudio `dataparser_transforms.json`、米制场景坐标变换、起始站位、落物验证位置和 CoACD 参数。转换会恢复训练时的缩放和相机中心平移，再生成 `environment.xml`、G1 + Inspire `scene.xml`、离线落物 `inspection.xml`，保留独立的显示与碰撞网格。地面采用扫描拟合高度的平面，并延伸到机器人起始区域；这是仿真接触建模假设。配置示例：[办公桌流程测试](../../../outputs/scene_reconstruction/polycam_20261118_2043/mujoco_recipe.json)。

```bash
.venv_sim/bin/python -m gear_sonic.scripts.reconstruct_nerf process --name NEW_SCAN --images /path/to/polycam_raw.zip
.venv_sim/bin/python -m gear_sonic.scripts.reconstruct_nerf train --name NEW_SCAN --iterations 30000
.venv_sim/bin/python -m gear_sonic.scripts.reconstruct_nerf export --name NEW_SCAN
.venv_sim/bin/python -m gear_sonic.scripts.reconstruct_nerf mujoco --recipe /path/to/scene_recipe.json
MUJOCO_GL=egl .venv_sim/bin/python -m gear_sonic.scripts.validate_reconstructed_scene --recipe /path/to/scene_recipe.json
```

离线验证包括设备关节/执行器/传感器兼容性、初始穿插、地面和桌面落物、接近方向的显示/碰撞射线对照，以及实际 MuJoCo 渲染。它与真实几何精度验收、SONIC 站立测试和机器人任务成功率评估是不同项目。场景列表选用只修改下次仿真的场景，不会发送机器人控制命令。

方法来源：[Nerfstudio 深度数据约定](https://docs.nerf.studio/quickstart/data_conventions.html)、[Poisson 导出](https://docs.nerf.studio/quickstart/export_geometry.html)、[CoACD，SIGGRAPH 2022](https://github.com/SarahWeiii/CoACD)。RialTo 附录 XII 使用 Nerfacto + Poisson；这里的深度监督版本及 MuJoCo 接入不等于逐项复现 RialTo 的 Isaac Sim 实验。
