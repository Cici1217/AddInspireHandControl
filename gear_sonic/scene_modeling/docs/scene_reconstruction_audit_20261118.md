# 场景与物品重建方法对比及实现审计

> 历史审计：下文描述 2026-11-18 的状态。当前流程和文件位置见 [建模入口](../README.md)。

后续专题：[面向 Real-to-Sim 的经典与近期方法系统对比](real_to_sim_methods_review_20261118.md)，附[35项方法档案](real_to_sim_method_catalog_20261118.md)和[可筛选CSV](real_to_sim_method_catalog_20261118.csv)。新调研包含 NVIDIA 官方 SimFoundry、与 G1/Inspire/SONIC 直接相关的 Zero-HLM，以及真实物理参数辨识和 sim/real 配对评估；不改变本文对当前本地组合并非官方端到端流程的判断。

审计日期：2026-11-18。对象：当前 `experiment/sim-real-rl` 工作目录，包括未提交代码及本地运行产物；Git HEAD 为 `67ed7efa5c7b233f6c5f2bc0a938f26f265e45f3`。运行状态首次冻结于日本时间 22:13，已纳入 22:17 的补查结果。本文评估的是机器人抓取所需的场景和物品资产，不把人体动作编码中的 reconstruction loss 算作三维重建。

**结论：当前系统有明确论文和官方实现依据，但整体是本项目自行集成的实验流程，尚不是经过精度与任务验收的数字孪生生产流程。已有具体的接口分叉、文档漂移和碰撞失败，不能称为 NVIDIA 官方端到端流程，也没有证据称为最优方法。** 对大场景和独立物品采用不同算法是合理的；需要整改的是每条路线的职责、来源、质量门槛和最终仿真资产的一致性。

| 用户的问题 | 审计结论 |
| --- | --- |
| 参照了什么论文？ | 直接路线依据是 RialTo、Nerfstudio、DS-NeRF、Open3D 重建系统和 CoACD；底层还涉及 COLMAP SfM、RGB-D 配准、TSDF 融合、Poisson 曲面重建。手工水壶和葡萄模型没有对应的扫描重建论文。 |
| 是否官方流程？ | Open3D 和 Nerfstudio 核心调用是官方实现；RialToGUI 来自作者仓库，但已修改；Polycam 深度过滤、MuJoCo 导出、项目管理和验证是本地实现。整个组合不属于某一家官方发布的完整流程。 |
| 是否最好？ | 未开展同数据、同标定、同验收标准的对照实验，无法证明。对精细接触几何，当前选择也没有充分的实测支撑。 |
| 是否乱堆？ | 算法组合有逻辑，工程上存在未收敛的拼接。最明显的是 USD/PhysX 与 MJCF/MuJoCo 分叉、预览与最终资产分离，以及 0.5 mm 目标与厘米级碰撞检查脱节。 |
| 当前可用于什么？ | 软件流程验证、场景预览和参考资产搭建；已有手工物体可做受限仿真实验。尚不能凭这些结果证明真实抓取几何准确、接触动力学准确或 sim-to-real 有效。 |

**实际存在的是多条路线，不是一条顺序执行所有算法的流水线。**

```mermaid
flowchart TD
    A[照片与人工尺寸] --> B[参数化桌子 水壶 葡萄]
    B --> C[手工 MJCF 与分块碰撞体]
    D[RealSense bag] --> E[Open3D 配准与 TSDF]
    E --> F[PLY 与点云预览 待对齐]
    G[普通多视角照片] --> H[COLMAP SfM]
    H --> I[Nerfacto]
    J[Polycam 原始 RGB 深度 位姿] --> K[置信度过滤]
    K --> L[Depth Nerfacto]
    J --> M[Open3D TSDF 检查预览]
    I --> N[Poisson 母网格与纹理 OBJ]
    L --> N
    N --> O[GLB 与修改后的 RialToGUI]
    M --> O
    O --> P[USDZ 与 PhysX 碰撞属性]
    N --> Q[本地坐标 recipe 与 CoACD]
    Q --> R[MuJoCo 静态环境]
```

图中 RialToGUI 的保存结果与 MuJoCo 的 recipe 导出之间，目前没有统一的资产编译步骤。修改编辑器里的物体、质量和变换，不等于这些修改会进入 MuJoCo。

| 路线 | 当前真实实现 | 实际到达的阶段 | 主要边界 |
| --- | --- | --- | --- |
| 参数化参考模型 | `rigid_tabletop/build_scene.py`、`grape_grasp/build_scene.py` | 有可加载的 MJCF、可动物体和接触检查 | 水壶部分尺寸来自用户确认，其余外形/相机/物理参数仍有估计；葡萄是刚体近似 |
| RealSense RGB-D | `model_scene.py` 调用 Open3D 0.19.0 官方 fragments/register/refine/integrate | 找到 12 帧 MuJoCo 合成数据的完整重建记录 | 所检查的该分支产物只有合成验证；不能把它算作真实水壶扫描验证 |
| 普通 RGB 照片 | `ns-process-data images` → `nerfacto` → `ns-export poisson` | 有实现和合成软件验证 | 单目尺度必须另行标定；没有发现本次真实独立物品的计量报告 |
| Polycam RGB-D 神经重建 | 官方 Polycam parser → 自定义深度过滤 → `depth-nerfacto` → Poisson | 办公室 89 帧、30,000 步训练已完成，已有 PLY/OBJ/GLB | 场景完整性和真实误差未经独立测量 |
| Polycam TSDF 预览 | 原始位姿与深度 → Open3D `ScalableTSDFVolume` | 5 mm 体素预览已生成，已导入 RialTo | 这是直接深度融合预览，不是 NeRF 的中间步骤 |
| 场景编辑 | 作者 RialToGUI 加本地桥接、版本管理及 USDZ 修改 | 有保存/重开/导入/导出的软件验证 | 编辑器不是扫描算法；USD 字段存在不等于 PhysX 实际碰撞已验证 |
| MuJoCo 导出 | 本地坐标变换、纹理转换、CoACD、MJCF、落块/射线检查 | 首轮 192 凸包失败；后续 6,837 凸包版本通过现有软件检查 | 导出的是静态环境，尚没有把 RialTo 独立物品完整转成 MuJoCo 可抓取刚体 |

本地依据：[重建入口](../../../gear_sonic/scripts/reconstruct_nerf.py)、[Open3D 入口](../../../gear_sonic/scripts/model_scene.py)、[MuJoCo 导出器](../../../gear_sonic/scripts/export_scene_mujoco.py)、[水壶参数及来源](../../../scenes/inspire/rigid_tabletop/parameters.json)、[葡萄模型说明](../../../scenes/inspire/grape_grasp/README.md)。

**论文对应关系需要区分“直接采用”“底层依赖”和“仅作为对照”。**

| 论文或官方方法 | 当前项目具体用了什么 | 不能据此声称什么 |
| --- | --- | --- |
| Torne 等，RialTo，RSS 2024，*Reconciling Reality through Simulation: A Real-to-Sim-to-Real Approach for Robust Manipulation* | 扫描资产进入物理场景的总体思路、作者 GUI、附录中的 Nerfacto＋Poisson 路线 | 不是已经复现其完整策略迁移、RL、蒸馏和真机实验。[作者项目](https://real-to-sim-to-real.github.io/RialTo/) |
| Tancik 等，Nerfstudio，SIGGRAPH 2023，*A Modular Framework for Neural Radiance Field Development* | 官方 1.1.5 包和 process/train/export CLI，Nerfacto 模型 | Nerfstudio 是框架，Nerfacto 是作者整合多项技术的默认模型，不是独立的“最高精度算法”。[论文](https://arxiv.org/abs/2302.04264)、[Nerfacto 官方说明](https://docs.nerf.studio/nerfology/methods/nerfacto.html) |
| Deng 等，DS-NeRF，CVPR 2022，*Depth-supervised NeRF: Fewer Views and Faster Training for Free* | `depth-nerfacto` 默认的 `DepthLossType.DS_NERF`；本地使用传感器深度 | 原论文强调 SfM 稀疏深度；这里是 Nerfstudio 实现上的稠密深度应用，并非原论文所有配置的复现。[论文](https://arxiv.org/abs/2107.02791)、[1.1.5 官方代码](https://github.com/nerfstudio-project/nerfstudio/blob/v1.1.5/nerfstudio/models/depth_nerfacto.py) |
| Schönberger 与 Frahm，*Structure-from-Motion Revisited*，CVPR 2016 | 普通照片分支用 COLMAP 求相机位姿/稀疏结构 | 当前 Polycam 分支已有位姿，不再跑 COLMAP；也不能把当前照片流程说成已跑 COLMAP 稠密 MVS。[论文](https://openaccess.thecvf.com/content_cvpr_2016/papers/Schonberger_Structure-From-Motion_Revisited_CVPR_2016_paper.pdf)、[COLMAP 官方说明](https://colmap.github.io/) |
| Zhou、Park、Koltun，*Open3D: A Modern Library for 3D Data Processing*，2018 | Open3D 库、官方 RGB-D 系统、TSDF 与网格处理 | 库名不能替代具体算法说明。[论文](https://arxiv.org/abs/1801.09847) |
| Choi 等，*Robust Reconstruction of Indoor Scenes*，CVPR 2015；Park 等，*Colored Point Cloud Registration Revisited*，ICCV 2017 | Open3D 官方系统的配准依据；当前配置使用彩色 ICP | 不是本地重新实现或完整复现论文实验。[官方流程](https://www.open3d.org/docs/release/tutorial/reconstruction_system/index.html)、[官方参考文献](https://www.open3d.org/docs/release/tutorial/reference.html) |
| Curless 与 Levoy，*A Volumetric Method for Building Complex Models from Range Images*，SIGGRAPH 1996 | TSDF 融合的基础方法脉络 | 5 mm/3 mm 体素是离散化设置，不是实测精度。[Open3D 参考文献](https://www.open3d.org/docs/release/tutorial/reference.html)、[RGB-D 融合接口](https://www.open3d.org/docs/release/tutorial/pipelines/rgbd_integration.html) |
| Kazhdan、Bolitho、Hoppe，*Poisson Surface Reconstruction*，2006 | NeRF 点云和法线经官方 exporter 调用 Open3D Poisson 形成网格 | Poisson 只处理已有点和法线，不会补回缺失的真实测量；网格光滑或面数多都不等于准确。[Open3D 方法说明](https://www.open3d.org/docs/release/tutorial/geometry/surface_reconstruction.html)、[Nerfstudio 导出文档](https://docs.nerf.studio/quickstart/export_geometry.html) |
| Wei 等，CoACD，SIGGRAPH 2022，*Approximate Convex Decomposition for 3D Meshes with Collision-Aware Concavity and Tree Search* | 把网格变成可用于 MuJoCo 的多个凸碰撞体 | 它是碰撞近似算法，不是重建算法，也不会修正源网格错误。[作者项目](https://colin97.github.io/CoACD/)、[作者代码](https://github.com/SarahWeiii/CoACD) |
| Polycam、AR Code、PhysX、MuJoCo | Polycam 是输入来源；AR Code 仅出现在参考流程；PhysX/MuJoCo 是物理后端 | 不能给 Polycam 私有实现强行配上一篇论文；AR Code 没有在当前代码中接通；引擎和格式转换不属于新重建算法 |

还需纠正一个易混淆的名称：**当前的 Depth-Nerfacto 不是 CVPR 2022 的《Neural RGB-D Surface Reconstruction》。** 后者直接学习隐式截断 SDF，当前模型仍是带深度监督的 NeRF，之后另做 Poisson。当前 [method.json](../../../outputs/scene_reconstruction/polycam_20261118_2043/method.json) 已明确写出这个区别；不能因为输入都是 RGB-D 就认为两者相同。[Neural RGB-D 作者项目](https://dazinovic.github.io/neural-rgbd-surface-reconstruction/)

**“官方”只能落实到具体模块和版本。**

NVIDIA [GR00T-WholeBodyControl 官方仓库](https://github.com/NVlabs/GR00T-WholeBodyControl) 是全身控制平台。本次重建核心脚本在当前工作目录是未跟踪文件，所查本地 `origin/main` 树中也没有这些入口。因此不能把它们标成 NVIDIA 随 WBC 发布的场景重建流程；未跟踪本身不说明算法错误，但会影响移机复现和版本追踪。

RialTo 原文附录 XII 的安排是：大场景用 Polycam、单物体用 AR Code、更细结构用 Nerfacto＋Poisson；附录 VIII-A 使用凸分解，精细盘架例外使用 SDF 256。当前项目中 Polycam 原始 RGB-D 进入 Depth-Nerfacto、SDF 默认 1024、再导出 MuJoCo/CoACD，都属于新增或变更。[RialTo 原文附录](https://arxiv.org/html/2403.03949v3#S12)

| 层级 | 核验结果 | 合适的对外描述 |
| --- | --- | --- |
| Open3D 示例 | 固定 `1e7b17438687a0b0c1e5a7187321ac7044afe275`，检查时工作树干净；外围增加输入检查和相邻跟踪失败中止 | 复用官方 Open3D RGB-D 重建系统，外加本地数据和质量检查 |
| Nerfstudio | 固定 1.1.5，调用官方 CLI；本地新增输入过滤、配置、坐标还原和资产转换 | 使用官方 Nerfstudio 模型与导出器的本地流水线 |
| RialToGUI | 固定 `9f0191453d7884d6eaf301a12e6f1cdb24a0ae28`；`SceneInit.js`、`USDZExporter.js` 有本地修改，另加桥接文件 | 基于作者 RialToGUI 的修改版 |
| Polycam 深度处理 | 保留置信度 255、0.15–3.5 m 深度、最近邻放大、禁用模糊帧筛除 | 本项目的数据处理策略，需要消融验证 |
| MuJoCo/CoACD | 自写导出、地面替换、配方与检查；MuJoCo 官方确实支持用凸分解表达非凸几何 | 符合引擎常见资产处理方式的本地适配；不是 RialTo 官方后端。[MuJoCo 碰撞文档](https://mujoco.readthedocs.io/en/stable/computation/index.html#collision-detection) |
| 0.5 mm | 项目字段为目标，元数据仍为 `unmeasured` | 几何精度目标尚未验收；不能称为论文给出的性能或已达指标 |

**已有真实证据比“训练完成”和“导出成功”更能说明当前质量。**

办公室扫描来自约 43 秒采集，共 89 帧；RGB 为 1024×768，原始深度为 256×192，约 50.16% 像素具有最高置信度。37 帧带有 Polycam 的弱连接标记；这个标记提示位姿/连通性需要复核，不能直接判定 37 帧全部无效。深度放大至 RGB 尺寸只改变采样网格，不增加新的实测细节。[数据检查报告](../../../outputs/scene_reconstruction/polycam_20261118_2043/inspection/report.json)

| 产物或指标 | 当前读到的证据 | 正确解释 |
| --- | --- | --- |
| TSDF 检查预览 | 5 mm 体素，401,786 顶点，763,426 三角形 | 已有可视化资产；不是 5 mm 精度认证 |
| 神经训练 | `depth-nerfacto`，30,000 步，返回码 0 | 训练完成；不是几何验收完成 |
| 神经母网格 | `poisson_mesh.ply`：781,079 顶点，1,538,946 面 | 保留了较高面数母网格；面数不衡量真实误差 |
| 纹理网格 | `mesh.obj`：107,586 顶点，199,991 面；纹理 2048×2048 | 后续 OBJ/GLB 是简化分支，不是全部面数的母网格 |
| 图像指标 | train PSNR 30.14；eval batch PSNR 16.59；eval image PSNR 19.39、SSIM 0.734、LPIPS 0.327 | 采样口径和步数不同，不能当同一集合直接相减判定过拟合；更不能换算成毫米误差 |
| 编辑器已保存项目 | 当前 `project.json` 引用 `depth_preview.glb` | 页面里保存的是 TSDF 检查预览，不是自动更新后的神经 GLB |
| 物理与计量 | `accuracy_measured=false` / `metrology_status=unmeasured` | 尚无独立的真实几何误差报告 |

依据：[训练命令与状态](../../../outputs/scene_reconstruction/polycam_20261118_2043/training_run.json)、[训练指标](../../../outputs/scene_reconstruction/polycam_20261118_2043/training_metrics.json)、[编辑器项目](../../../outputs/scene_projects/946c7579ee0049129287bbe351d67120/project.json)。其中 `inspection/report.json` 的 `neural_training_started=false` 是早期检查快照，不能覆盖后续 `training_run.json` 的完成状态；这种状态分散正是需要统一管理的问题。

已有图像可观察到神经网格中的浮片、孔洞和不完整区域。以下两个预览的相机和渲染条件不完全相同，只用于展示现象，不能据此做精度排名：

| TSDF 直接融合检查预览 | 神经 Poisson 母网格预览 |
| --- | --- |
| ![TSDF 检查预览](../../../outputs/scene_reconstruction/polycam_20261118_2043/inspection/depth_preview_front.png) | ![神经母网格预览](../../../outputs/scene_reconstruction/polycam_20261118_2043/inspection/neural_master_preview.png) |

**首轮 MuJoCo 碰撞失败已经实证了部分问题。** 日本时间 22:10:58，192 凸包版本导出完成，随后整体检查为 `passed=false`，并被后台任务归档。CoACD 日志明确警告：凸包数量上限使最终凹度超出目标阈值。日志内部阈值经过归一化，不能把其中的浮点数直接当米。

| 该失败版本的检查 | 实际数值 | 结论 |
| --- | --- | --- |
| 一条接近空间射线 | 可视面距离 1.721801 m，碰撞面距离 1.575078 m，相差 146.72 mm | 碰撞体提前封住了一部分空间；超过当前 80 mm 宽松门槛，故失败 |
| 桌面落块 | 旧验证器报告方块底面 0.722708 m，配方预期表面 0.690040 m，相差 32.67 mm | 仍被 40 mm 门槛判为通过；旧底面公式未考虑方块倾斜，数值不能当作准确的表面误差 |
| 地面落块 | 高度差约 0.108 mm | 检查的是后来添加的解析平面，不能据此说扫描地面有亚毫米精度 |
| 机器人接口与初始穿透 | 接口通过，未报告超过门槛的初始环境穿透 | 只证明启动兼容的一部分；该记录明确未做控制器站立实验 |

上述距离是同一仿真中可视、碰撞或配方表面的差异，不是与真实物体比较得到的重建误差。原始证据：[失败验证 JSON](../../../outputs/scene_reconstruction/polycam_20261118_2043/failed_convex_limit_192/validation.json)、[失败版本 manifest](../../../outputs/scene_reconstruction/polycam_20261118_2043/failed_convex_limit_192/manifest.json)、[碰撞预览](../../../outputs/scene_reconstruction/polycam_20261118_2043/failed_convex_limit_192/preview/collisions.png)、[CoACD 日志](../../../outputs/scene_reconstruction/polycam_20261118_2043/coacd.log)。

在 22:13 的冻结点，后台任务已把凸包数量上限取消并关闭合并，开始重做；导出器默认值也已修改。**192 个凸包是被归档的失败版本，不应继续当作最新配置。** 22:17 补查时，新一轮已完成并通过现有软件检查，结果如下。

| 新一轮结果 | 读到的数值与含义 |
| --- | --- |
| 碰撞组件 | 6,837 个，约为首轮的 35.6 倍；仍使用 10 mm 米制凹度阈值 |
| 三条射线的显示/碰撞距离差 | 26.72、6.95、24.54 mm，均满足当前 80 mm 门槛；采样方向上的一致性改善，但不构成 0.5 mm 验收 |
| 桌面落块 | 新验证器考虑方块旋转后的底面，高度差 4.88 mm；仍用 40 mm 门槛 |
| 软件状态 | `passed=true`；机器人接口通过，没有报告超过门槛的初始环境穿透 |
| 检查成本 | 该小方块桌面测试模拟 3 秒，用时约 0.295 秒；不代表含 G1 控制器的完整场景性能 |
| 仍未验证 | 独立实测精度、控制器站立、实际抓取及 sim-to-real |

同时发生了碰撞设置和验证公式的变化，因此不能把落块数值从 32.67 mm 到 4.88 mm 全部归因于凸包细化。新一轮还把“可视有命中而碰撞无命中可通过”的条件改掉，改成需要命中且双向距离差小于 80 mm。依据：[新验证 JSON](../../../scenes/inspire/polycam_office_20261118/validation.json)、[新 manifest](../../../scenes/inspire/polycam_office_20261118/manifest.json)、[新 CoACD 日志](../../../outputs/scene_reconstruction/polycam_20261118_2043/coacd_detailed.log)。

**“堆叠”问题应按证据逐项判断。**

| 发现 | 严重性及影响 | 处理方向 |
| --- | --- | --- |
| 目标、重建和碰撞精度脱节 | 高：GUI 写抓取区域 0.5 mm；CoACD 使用 `threshold=0.01, real_metric=True`，即米制 10 mm 凹度阈值；二者相差 20 倍。阈值不是最终误差保证 | 区分背景、接触区、视觉区；给重建、简化、碰撞和坐标对齐分别分配误差预算。[CoACD 参数依据](https://github.com/SarahWeiii/CoACD) |
| 验证门槛不能支撑精细抓取 | 高：最新版本桌面容差仍为 40 mm，射线距离差容差仍为 80 mm，且仅三条射线。漏碰撞通过的问题已在审计期间修正 | 扩展接触区双向距离、孔洞通行和多点落块验收；不能只收紧数值而忽略测量依据 |
| 两条仿真资产链未统一 | 高：RialTo 输出 USDZ/PhysX；MuJoCo 读 NeRF 网格和另一个 recipe，不读编辑器的项目对象列表 | 用一个资产清单保存对象、坐标、尺度和物理参数，再分别导出两种后端 |
| MuJoCo 神经导出仅有静态环境 | 高：`scan_environment` 无自由关节；只另外生成测试方块 | 独立物品需要单独的 body/freejoint、质量、惯量、碰撞体和初始位姿；背景里原有物体还需移除以免重复 |
| 文档和实际输出不一致 | 中：WORKFLOW 写 `target-num-faces=None`，当前 wrapper 明确 200,000；真实纹理 OBJ 也是约 20 万面 | 标清母网格、显示网格、碰撞输入三个资产和对应参数，分别记录哈希 |
| 无同条件算法对照 | 高：有 TSDF 和 NeRF 产物，但没有共同的独立参照与统一指标 | 先验证神经步骤相对直接深度融合的收益，再决定是否保留为默认 |
| 预览、训练、编辑器和仿真状态散落 | 中：多个 JSON 记录不同阶段，编辑器仍引用旧 TSDF | 统一 run/asset ID 和派生关系，页面明确当前看的资产是哪一版 |
| RialTo 修改方式脆弱 | 中：依赖多处字符串替换来改变上游 JavaScript；部分替换没有命中次数断言 | 固定版本虽减轻风险，仍宜使用可检查补丁及导出集成测试；不能仅以构建成功判断语义正确 |
| 单物品真实流程证据不足 | 高：目前主要真实扫描是办公室；水壶和葡萄仍为参数化近似 | 单独采集物品、背景移除、全周覆盖、尺度标定，并验证独立刚体导出 |
| 物理参数尚未辨识 | 高：水壶质量待测，0.35 kg 是运行占位；葡萄 0.12 kg、摩擦 0.9 是仿真假设 | 质量、质心、惯量和摩擦独立记录与辨识，避免把抓取失败全部归因于视觉重建 |

本地代码依据：[验证条件](../../../gear_sonic/scripts/validate_reconstructed_scene.py)、[导出与碰撞设置](../../../gear_sonic/scripts/export_scene_mujoco.py)、[RialTo 修改代码](../../../gear_sonic/utils/console/rialto_setup.py)、[滞后的流程说明](WORKFLOW.txt)、[UI 文案和资产选择](../../../gear_sonic/utils/console/static/modeling.js)。UI 当前也没有根据 `validation_status` 禁用“选用此场景”按钮，应避免把失败或待验证资产与通过资产以同等状态交付。

同样需要保留已有的正确设计：固定关键依赖版本；对原始输入保留来源信息；Open3D 示例完整性检查；恢复 Nerfstudio 的坐标和尺度；分离视觉与碰撞；GLB 保存/重开保留几何；水壶把手空隙测试；明确 `unmeasured`。因此不应把整套工作描述成毫无依据。更准确的评价是：**有根据的原型集成，缺少统一资产定义、可靠验收和方法优选。**

**不同任务的“最好”必须分别比较。** 下表是依据方法目标和当前任务的工程适配判断，并非在本项目上跑出的性能榜单；“未接入”方法不应出现在当前成果的署名里。

| 方法 | 输入及强项 | 对当前任务的限制 | 当前状态与建议 |
| --- | --- | --- | --- |
| 实测参数化 CAD/基础几何 | 少量可靠尺寸；规则桌面、壶身和把手可显式控制 | 复杂外形和照片外观需要额外工作；漏测尺寸仍会错 | 已有。对规则接触结构应保留为可解释基线，尤其适合先验证尺寸和孔洞 |
| RGB-D＋TSDF | 带内参与位姿的深度；直接融合实测几何 | 受传感器噪声、反光、遮挡和配准影响；细结构易缺失 | 已有。适合作为大场景几何基线，不应未经对照就被神经步骤替换。[官方方法](https://www.open3d.org/docs/release/tutorial/pipelines/rgbd_integration.html) |
| SfM＋稠密 MVS | 多视角高质量 RGB；适于有纹理、静止物体 | 无纹理、镜面和透明区域困难；需外部尺度 | 当前只有 SfM，未接通稠密 MVS。可作为普通物品摄影测量对照。[COLMAP](https://colmap.github.io/) |
| Nerfacto / Depth-Nerfacto＋Poisson | 多视角外观、深度约束、成熟 CLI 和纹理导出 | 优化目标并非计量精度；密度场到表面及后续简化会引入额外误差 | 已有。保留为候选，要求对 TSDF/CAD 的实际收益证据，不设为所有任务必经步骤 |
| Neural RGB-D Surface Reconstruction | RGB-D，直接学习隐式 SDF，并优化相机对齐 | 仍依赖输入质量；旧实现环境需要评估；论文基准结果不能外推到这只物品 | 未接入。若 RGB-D 几何是瓶颈，可选择它作为一个表面方法对照。[官方代码](https://github.com/dazinovic/neural-rgbd-surface-reconstruction) |
| NeuS2 | 多视角 RGB，面向隐式表面重建 | 需要适当位姿、覆盖和对象处理；没有免标定的亚毫米保证 | 未接入。适合独立静态物品的表面对照。[ICCV 2023 论文](https://openaccess.thecvf.com/content/ICCV2023/html/Wang_NeuS2_Fast_Learning_of_Neural_Implicit_Surfaces_for_Multi-view_Reconstruction_ICCV_2023_paper.html) |
| BundleSDF | 单相机 RGB-D，联合未知刚体跟踪和重建 | 物体需满足刚体等假设；有效深度依然重要；不是通用全屋重建替代 | 未接入。需要手持/转动物品扫描时再评估。[作者实现](https://github.com/NVlabs/BundleSDF) |
| 3DGS / 2DGS | 快速外观表示；2DGS 明确加强表面几何一致性 | 原始 3DGS 不是现成的碰撞表面；2DGS 导出网格仍需尺度、接触和物理验证 | 未接入。外观成为瓶颈时可比较，不能仅因新或快就替换碰撞资产。[2DGS 作者项目](https://surfsplatting.github.io/) |
| VGGT / VGGT-Ω | 从图像前馈预测位姿、深度等；Ω 是可查的 2026 后续工作 | 快速预测结果仍需标定、表面处理、对象拆分和物理验收 | 未接入。更适合作为位姿/初始化候选，而不是直接宣布数字孪生完成。[VGGT](https://github.com/facebookresearch/vggt)、[VGGT-Ω](https://vggt-omega.github.io/) |
| SAM 3D Objects 等单图模型 | 单图估计物体形状、纹理和布局，降低建模门槛 | 不可见区域存在不确定性；本项目无计量或抓取验证可证明其符合精度目标 | 未接入。适于快速原型或干扰物候选，精确接触区域需额外测量。[官方实现](https://github.com/facebookresearch/sam-3d-objects) |
| 可溯源的专用扫描/测量＋CAD 修正 | 把真实尺寸、表面和关键孔隙作为验收对象 | 需要合适设备、材料处理和独立测量；不能只相信设备标称 | 若坚持接触区 0.5 mm，应评估这条路线的可行性；目前没有足够数据推荐具体设备或承诺达标 |

以上覆盖当前问题相关的代表路线，并包含查询到的 2026 进展，不是对全部公开算法的穷尽排名。对于反光水壶、薄把手和会变形的葡萄，“更复杂的神经网络”不能替代材质适配、覆盖和正确的物理建模；特别是当前刚体葡萄不能表达真实果实变形或脱落。

**建议收敛为背景和物品两条主流程，共用一套资产与验收规则。**

背景优先走“RGB-D/Polycam → 标定和位姿检查 → TSDF 基线 → 地面/台面等结构拟合 → 仿真环境”。如需要更好的相机外观，再比较 NeRF 或 Gaussian 的视觉收益；视觉表示与接触表示分别验收。纯背景无需付出与指尖接触区域相同的面数和碰撞计算成本。

物品优先走“独立全周采集或实测 CAD → 物品局部坐标和尺度 → 母网格 → 显示网格与碰撞网格 → 质量/惯量/摩擦 → 仿真刚体 → 抓取验证”。规则水壶先把真实把手空隙、壁厚、质量和接触面测清；复杂外形再挑选一条合适扫描路线。应先确定图像、深度和物品运动方式，再选择 MVS、NeuS2 或 BundleSDF，避免同时把它们全部接入主流程。

共享资产清单至少要记录原始数据哈希、算法与版本、完整参数、坐标变换、米制尺度依据、母网格/显示网格/碰撞网格哈希、物体或背景角色、物理参数来源以及各类验收结果。USD 和 MJCF 从同一清单导出；渲染通过、碰撞通过和真实计量通过使用不同状态，不能由一个 `passed` 混合表达。

**要回答“到底哪个最好”，最小有用对照应这样做。**

| 对照项目 | 固定条件 | 比较对象 | 决策指标 |
| --- | --- | --- | --- |
| 当前办公室场景 | 同一组 89 帧、同一尺度与坐标基准、固定评估视角；若各方法优化位姿，单独记录差异 | 直接 TSDF、现有 Depth-Nerfacto＋Poisson；有原生导出时再加 Polycam 网格 | 独立尺寸偏差、接触区域误差、空洞/浮片、外观、人工工时、总耗时和碰撞成本 |
| 规则水壶 | 同一真实物体，区分标定尺寸与未参与拟合的验证尺寸 | 实测 CAD、当前方法、最多一种表面重建候选 | 壶径/高度/把手净空/薄片厚度误差，手指通行，碰撞体与参考表面的距离 |
| 独立复杂物品 | 固定采集覆盖与材料条件；物体运动方式一致 | 现有路线与一条合适对象级方法 | 几何完整性、姿态/尺度误差、接触可用性、操作成本 |
| 抓取任务 | 同一控制器、相机、物理参数、初始位姿分布和随机种子 | 各路线导出的资产 | 接近无假碰撞、接触位置、抬起保持、滑移与失败模式；模拟和真实分别统计 |

几何评估至少报告接触区域的双向表面距离、median/P95、局部最坏误差和缺失覆盖，不能只给平均 Chamfer 距离；把手内孔等关键结构应单独测量。注册时应保留实际米制尺度；不能用自由缩放的 ICP 把尺度错误“对齐掉”。参与拟合的尺寸不能再次充当独立验收真值。

如果保留 0.5 mm 目标，应先定义它约束的是接触区尺寸、表面 P95、最大误差还是其他量，同时限定测量不确定度和允许的缺失范围。重建、网格简化、碰撞近似、物体定位、相机/机器人标定都会贡献误差。提高 SDF 分辨率或增加 Poisson 面数只影响表示能力，不能单独满足这个误差预算。

**执行优先级应先解决证据和资产一致性，再增加算法。**

1. 立即明确当前产物标签：TSDF 预览、神经显示网格、碰撞实验、未计量；把“基于 RialTo 的本地流程”与“作者原始流程”分开写，并修正已滞后的面数说明。
2. 建立统一资产清单，接通独立物品到 MuJoCo 的动态刚体导出；将验证失败/待验证状态与可选用状态关联。
3. 对已出现的碰撞失真做接触区与孔洞检查，评估 6,837 凸包方案的完整机器人运行成本，并比较按对象/接触区拆分的方案；不要通过放宽门槛来获得通过。
4. 先完成 TSDF 与现有 Depth-Nerfacto 的同条件基线，再按失败原因决定是否引入一种新的重建方法。
5. 完成水壶实测与物理参数辨识，随后进行受控抓取和 sim-to-real 对照。

这项审计的建议是保留已有的官方实现和有价值的适配，把可用路线收敛成可以复现、可以追踪、可以验收的系统。现阶段最缺的是这三件事，而不是更多模型名称。

**验证记录与适用边界。**

本次检查了源码、配置、官方论文/文档、训练与导出记录、预览图和失败验证文件；没有重新训练模型或启动硬件。重跑现有测试命令如下，结果为 **19 passed**。覆盖路径与版本管理、坐标还原、局部物体空隙和基础仿真功能，不包含真实几何计量或完整 RialTo 策略复现。

```bash
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 .venv_sim/bin/python -m pytest \
  gear_sonic/tests/test_scene_modeling.py \
  gear_sonic/tests/test_scene_projects.py \
  gear_sonic/tests/test_neural_scene.py -q
```

运行中的另一任务在审计期间修改了导出器并重做碰撞资产；本文只新增报告，没有修改重建实现。22:17 补查时关键文件 SHA-256 前缀：`reconstruct_nerf.py` 为 `9cbb6c89e824429e`，`export_scene_mujoco.py` 为 `8c9c7d2f8e878204`，`validate_reconstructed_scene.py` 为 `f9a23eb06051a52e`。相关 19 项测试在补查时再次通过，报告中的本地文件链接已检查存在。结论以注明版本的证据为准；软件检查通过不能自动替代真实精度与任务验证。
