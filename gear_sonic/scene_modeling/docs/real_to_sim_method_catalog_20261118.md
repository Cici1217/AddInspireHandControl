# Real-to-sim 方法档案（35项）

核查日期：2026-11-18。与[系统分析报告](real_to_sim_methods_review_20261118.md)配套；[CSV记录](real_to_sim_method_catalog_20261118.csv)采用UTF-8 BOM，可用表格工具筛选。编号固定，分类按功能而非排行榜。一个编号可能是一条方法谱系，不表示仅对应一篇论文。

所有效果均指作者报告，本次没有安装、训练或实机复现这些外部方法。“公开”表示已找到作者关联的入口和说明，不保证权重、数据、API和所有论文模块齐备。缺少入口记录为“本次未核到”，不推断绝不存在。正文中的推荐是针对当前G1/Inspire/MuJoCo任务的工程判断。

| 编号 | 方法 | 时间 | 角色 |
| --- | --- | --- | --- |
| R01 | [RialTo](#r01) | RSS 2024；预印本 2024-03 | 完整 real-to-sim-to-real |
| R02 | [Re³Sim](#r02) | 预印本 2025-02；作者仓库标注 ICRA 2026 | 真实场景重建与数据生成 |
| R03 | [SplatSim](#r03) | 预印本 2024-09；ICRA 2025 | 仿真视觉与策略迁移 |
| R04 | [PolaRiS](#r04) | 预印本 2025-12；本次未核定正式会议 | 真实策略的仿真评估 |
| R05 | [Zero-HLM](#r05) | 2026-10-26 预印本 | G1 全身 real-to-sim-to-real |
| R06 | [ACDC / Digital Cousins](#r06) | 预印本 2024-10；本次未核定正式会议 | 功能相似场景生成 |
| R07 | [URDFormer](#r07) | RSS 2024 | 图像到关节化场景 |
| R08 | [RoboTwin 2.0](#r08) | 预印本 2025-06；作者仓库标注 ICML 2026 | 可扩展双臂仿真数据平台 |
| R09 | [RoboCousin](#r09) | 2026-09 预印本 | 观测到仿真资产及 cousin 扩展 |
| R10 | [RoboSimStudio](#r10) | 2026-10 技术报告；作者称 CoRL 2026 LBR/工作坊展示 | 交互式物理建模工具 |
| R11 | [Ditto](#r11) | CVPR 2022 Oral | 真实关节物体重建 |
| R12 | [Articulate-Anything](#r12) | ICLR 2025；预印本 2024-10 | 生成/检索式关节模型 |
| R13 | [PhysX-Anything](#r13) | CVPR 2026；预印本 2025-11 | 单图生成 sim-ready 物品 |
| R14 | [BundleSDF](#r14) | CVPR 2023 | 未知刚体扫描与跟踪 |
| R15 | [PhysTwin](#r15) | ICCV 2025 | 形变物体物理孪生 |
| R16 | [Real2Sim-Eval（软体交互）](#r16) | 预印本 2025-11；ICRA 2026 | 含软体的 real-to-sim 策略评估 |
| R17 | [SimOpt](#r17) | 预印本 2018；2019 版本 | 经典动力学随机化校准 |
| R18 | [BayesSim](#r18) | RSS 2019 | 经典模拟参数不确定性估计 |
| R19 | [SIMPLER](#r19) | CoRL 2024 | 仿真评估协议与基线 |
| R20 | [SplatMesh / Splatting Physical Scenes](#r20) | 2025-06 预印本 | 联合几何、外观与机器人标定 |
| R21 | [ROSE](#r21) | 2025 项目/投稿稿件；正式发表状态未核定 | 随手视频到物体、场景和轨迹 |
| R22 | [Agentic RSR](#r22) | 2026-10 预印本 | agent闭环重建与策略 |
| R23 | [Asset/Scene Reconstruction Effects](#r23) | 2026-09/10 预印本 | 重建质量影响的受控研究 |
| R24 | [Curless–Levoy / TSDF 融合](#r24) | SIGGRAPH 1996 | 经典几何融合 |
| R25 | [KinectFusion](#r25) | 2011；ISMAR/UIST 两篇相关原始工作 | 实时RGB-D建图经典 |
| R26 | [Choi 2015 / Open3D 重建系统](#r26) | CVPR 2015；Open3D为后续官方工程实现 | 鲁棒RGB-D场景几何 |
| R27 | [BundleFusion](#r27) | ACM TOG 2017 | 全局一致RGB-D扫描 |
| R28 | [COLMAP SfM/MVS + OpenMVS](#r28) | COLMAP CVPR/ECCV 2016；OpenMVS为独立工程库 | 经典多视角摄影测量 |
| R29 | [Neural RGB-D Surface Reconstruction](#r29) | CVPR 2022；预印本2021 | 深度监督神经表面 |
| R30 | [NeuS2](#r30) | ICCV 2023；预印本2022-12 | 高效神经隐式表面 |
| R31 | [2D Gaussian Splatting](#r31) | SIGGRAPH 2024 | 几何与视觉联合表示 |
| R32 | [MAtCha Gaussians](#r32) | CVPR 2025 Highlight；预印本2024-12 | 稀疏图像表面与外观 |
| R33 | [CoACD](#r33) | SIGGRAPH 2022 | 网格到碰撞几何 |
| R34 | [SimFoundry](#r34) | 2026-06 预印本；NVIDIA GEAR官方研究项目 | 自动场景生成、cousin、策略评估 |
| R35 | [TwinAligner](#r35) | 2025-12 预印本；本次未核定正式会议 | 视觉与刚体动态共同对齐 |

<a id="r01"></a>
**R01 · RialTo**

- **论文全名：** Reconciling Reality through Simulation: A Real-to-Sim-to-Real Approach for Robust Manipulation。
- **时间与发表状态：** RSS 2024；预印本 2024-03。
- **解决的问题：** 完整 real-to-sim-to-real。
- **输入：** 真实场景扫描、独立对象扫描、少量真实示范。
- **具体流程：** Polycam/ARCode/NeRF 重建→GUI 分割、对象化、关节与碰撞配置→真实示范逆蒸馏→仿真 RL→观测策略。
- **物理参数从哪里来：** 物体质量、摩擦等主要用默认值或人工指定；有任务物理交互，不等于参数辨识。
- **人工与标定：** 人工编辑几何、关节、坐标和任务；需要真实示范。
- **仿真后端与输出：** USD/Isaac Sim；本项目迁移到 MuJoCo 属于额外集成。
- **公开实现核查：** 作者 RialToGUI 公开；本地使用修改版；本次未重跑完整学习系统。
- **论文证据：** 真实机器人、多种操作任务、迁移和鲁棒性实验。
- **限制与复现风险：** 主要贡献包含策略训练闭环；扫描误差、默认物理和人工编辑不能忽略。
- **本项目判断：** 优先参考资产对象化、人工修复和任务验收；不要只复刻 NeRF→Poisson。

来源：[论文/原始来源](https://arxiv.org/abs/2403.03949)；[作者项目/官方文档](https://real-to-sim-to-real.github.io/RialTo/)；[作者/官方实现](https://github.com/real-to-sim-to-real/RialToGUI)。

<a id="r02"></a>
**R02 · Re³Sim**

- **论文全名：** Re³Sim: Generating High-Fidelity Simulation Data via 3D-Photorealistic Real-to-Sim for Robotic Manipulation。
- **时间与发表状态：** 预印本 2025-02；作者仓库标注 ICRA 2026。
- **解决的问题：** 真实场景重建与数据生成。
- **输入：** 背景多视角 RGB、独立物品扫描、标定板和机器人标定。
- **具体流程：** 背景 COLMAP→OpenMVS 网格及 3DGS；前景 ARCode 网格→USD；标定/ICP 对齐；高斯背景与仿真渲染按深度合成。
- **物理参数从哪里来：** PhysX 刚体；论文默认质量、摩擦，没有从静态扫描恢复真实动力学。
- **人工与标定：** 背景与物品分别采集；ArUco、手眼/基座标定；对象对齐和网格清理。
- **仿真后端与输出：** Isaac Sim/PhysX；背景 GS、物品 mesh。
- **公开实现核查：** 作者代码、重建和标定入口公开；未本地复现。
- **论文证据：** 真实操作任务的零样本 sim-to-real；视觉和数据规模对照。
- **限制与复现风险：** 适用桌面刚体；透明反光和未观测面仍困难；不保证毫米精度。
- **本项目判断：** 优先作为前景/背景分离与标定的工程主参考。

来源：[论文/原始来源](https://arxiv.org/abs/2502.08645)；[作者项目/官方文档](https://re3sim.github.io/)；[作者/官方实现](https://github.com/InternRobotics/Re3Sim)。

<a id="r03"></a>
**R03 · SplatSim**

- **论文全名：** SplatSim: Zero-Shot Sim2Real Transfer of RGB Manipulation Policies Using Gaussian Splatting。
- **时间与发表状态：** 预印本 2024-09；ICRA 2025。
- **解决的问题：** 仿真视觉与策略迁移。
- **输入：** 场景、机器人、物品的多视角扫描；已有机器人模型和仿真。
- **具体流程：** 分别重建 GS→与 URDF/模拟场景对齐→按机器人连杆和物体状态移动 GS→生成 RGB 策略数据。
- **物理参数从哪里来：** 碰撞和状态推进由独立物理引擎负责；高斯不是碰撞体。
- **人工与标定：** 扫描、分割、连杆绑定、尺度与相机对齐。
- **仿真后端与输出：** 论文与代码主要 PyBullet + GS 渲染。
- **公开实现核查：** 作者代码和操作入口公开；含较多子模块。
- **论文证据：** 多种真机操作任务与 RGB 策略迁移。
- **限制与复现风险：** 需要已有可靠的物理模型；视角外观、遮挡和动态光照有边界。
- **本项目判断：** 物理验收后再评估作为可选渲染层。

来源：[论文/原始来源](https://arxiv.org/abs/2409.10161)；[作者项目/官方文档](https://splatsim.github.io/)；[作者/官方实现](https://github.com/qureshinomaan/SplatSim)。

<a id="r04"></a>
**R04 · PolaRiS**

- **论文全名：** PolaRiS: Scalable Real-to-Sim Evaluations for Generalist Robot Policies。
- **时间与发表状态：** 预印本 2025-12；本次未核定正式会议。
- **解决的问题：** 真实策略的仿真评估。
- **输入：** 短场景/机器人视频、ChArUco、多视角物品图片。
- **具体流程：** COLMAP→2DGS→场景碰撞网格；SAM2+多视角 TRELLIS 物品；GUI 组装→仿真共训练与配对评估。
- **物理参数从哪里来：** Isaac Sim 默认接触参数；用户可估计物体质量；无自动测量物理参数。
- **人工与标定：** 独立扫描；ChArUco 定尺度；GUI 配置和成功判据。
- **仿真后端与输出：** Isaac Sim/Isaac Lab、USD、高斯渲染。
- **公开实现核查：** 作者仓库、场景 Hub、评估入口可访问；未下载运行。
- **论文证据：** 配对 sim/real 评估，相关性和 MMRV；部分结论建立在少量仿真共训练后。
- **限制与复现风险：** 生成物体的隐藏面是先验；高相关性不代表绝对成功率无偏；共训练改变被评估策略。
- **本项目判断：** 优先借用评估协议，作为完整视觉路线候选。

来源：[论文/原始来源](https://arxiv.org/abs/2512.16881)；[作者项目/官方文档](https://polaris-evals.github.io/)；[作者/官方实现](https://github.com/arhanjain/PolaRiS)。

<a id="r05"></a>
**R05 · Zero-HLM**

- **论文全名：** Zero-HLM: Generalizable Humanoid Loco-Manipulation without Real Robot Data。
- **时间与发表状态：** 2026-10-26 预印本。
- **解决的问题：** G1 全身 real-to-sim-to-real。
- **输入：** 手机场景/独立物品视频、棋盘格、仿真遥操作源示范。
- **具体流程：** MAtCha 高斯/网格→agent 在 Blender/Isaac Lab 细化物理场景→SONIC 验证全身动作→动作与环境协同修正→GR00T 数据。
- **物理参数从哪里来：** 配置质量、摩擦、质心和关节；通过开门/释放等交互检查，并非完整真实动力学辨识。
- **人工与标定：** 标定板；独立关键物体扫描；相机标注/PnP；仿真源示范及注释。
- **仿真后端与输出：** 论文重建在 Isaac Lab；发布基准须按其接口独立适配。
- **公开实现核查：** 作者当前公开 Bench、仿真训练数据与检查点；完整生成和真机部署代码明确仍待发布。
- **论文证据：** Unitree G1 + Inspire RH56E2 + SONIC + GR00T；三项真机长时序任务。
- **限制与复现风险：** 新预印本；重建 Chamfer 为场景厘米量级；66.7% 对比46.7%使用800仿真/100真实示范，非等数据量；手仅标量开合。
- **本项目判断：** 与当前硬件/控制最相关，优先读架构；不能声称可立即复现完整流程。

来源：[论文/原始来源](https://arxiv.org/abs/2610.35075)；[作者项目/官方文档](https://young-bit.github.io/zero-hlm/)；[作者/官方实现](https://github.com/BIGAI-General-Vision-Lab/Zero-HLM)。

<a id="r06"></a>
**R06 · ACDC / Digital Cousins**

- **论文全名：** Automated Creation of Digital Cousins for Robust Policy Learning。
- **时间与发表状态：** 预印本 2024-10；本次未核定正式会议。
- **解决的问题：** 功能相似场景生成。
- **输入：** 单张真实场景 RGB 和可交互资产库。
- **具体流程：** 提取物体信息→视觉/语义检索相似资产→布局与空间关系处理→生成多个 cousin→训练策略。
- **物理参数从哪里来：** 继承可交互资产库的关节和物理属性；不辨识目标实物。
- **人工与标定：** 依赖 OmniGibson 资产、模型/API 和合理的场景解析。
- **仿真后端与输出：** OmniGibson 可交互场景。
- **公开实现核查：** 作者仓库公开；依赖外部数据和模型访问。
- **论文证据：** 模拟对照及真实柜门任务迁移。
- **限制与复现风险：** 目标是功能相近的替代实例；库外形状与真实尺寸不能保证。
- **本项目判断：** 用于域扩展和鲁棒训练；不作为精确水壶/葡萄主重建。

来源：[论文/原始来源](https://arxiv.org/abs/2410.07408)；[作者项目/官方文档](https://digital-cousins.github.io/)；[作者/官方实现](https://github.com/cremebrule/digital-cousins)。

<a id="r07"></a>
**R07 · URDFormer**

- **论文全名：** URDFormer: A Pipeline for Constructing Articulated Simulation Environments from Real-World Images。
- **时间与发表状态：** RSS 2024。
- **解决的问题：** 图像到关节化场景。
- **输入：** 真实 RGB、部件检测框；训练时合成图像/URDF。
- **具体流程：** 合成 URDF 渲染与外观增强→模型预测 mesh 类别、布局和部件关系→组合 URDF。
- **物理参数从哪里来：** 关节/拓扑来自结构预测和模板；不识别真实质量、摩擦。
- **人工与标定：** 检测框质量关键；部分实验人工框；需要尺度和模板适配。
- **仿真后端与输出：** URDF；示例 PyBullet。
- **公开实现核查：** 作者代码公开；README 只发布五类别权重，训练数据生成细节仍有 Coming soon。
- **论文证据：** 真实图像与关节对象重建、机器人迁移实验。
- **限制与复现风险：** 预定义几何与类别限制；外形像真实实例不代表精确扫描。
- **本项目判断：** 柜门/抽屉结构初始化参考，精密几何要另测。

来源：[论文/原始来源](https://arxiv.org/abs/2405.11656)；[作者项目/官方文档](https://urdformer.github.io/)；[作者/官方实现](https://github.com/WEIRDLabUW/urdformer)。

<a id="r08"></a>
**R08 · RoboTwin 2.0**

- **论文全名：** RoboTwin 2.0: A Scalable Data Generator and Benchmark with Strong Domain Randomization for Robust Bimanual Robotic Manipulation。
- **时间与发表状态：** 预印本 2025-06；作者仓库标注 ICML 2026。
- **解决的问题：** 可扩展双臂仿真数据平台。
- **输入：** 生成/扫描/公开库物体、任务模板、机器人模型。
- **具体流程：** 生成与整理资产→功能/放置/抓取注释→对象中心接口和规划→仿真反馈改进专家代码→域随机化。
- **物理参数从哪里来：** 仿真可执行资产与物理配置；不是特定场景的参数辨识。
- **人工与标定：** 资产注释、任务配置；原始对象生成含商业 Rodin。
- **仿真后端与输出：** SAPIEN，含规划/数据/策略工具。
- **公开实现核查：** 作者平台、资产和数据入口公开；生成来源和下游组件需分别核查。
- **论文证据：** 大量任务、机器人和数据生成实验，含真机迁移。
- **限制与复现风险：** 生成资产≠指定实物孪生；迁移到 G1 全身和 MuJoCo 需要另做接口。
- **本项目判断：** 参考资产规范、任务执行和随机化；不是主扫描算法。

来源：[论文/原始来源](https://arxiv.org/abs/2506.18088)；[作者项目/官方文档](https://robotwin-platform.github.io/)；[作者/官方实现](https://github.com/RoboTwin-Platform/RoboTwin)。

<a id="r09"></a>
**R09 · RoboCousin**

- **论文全名：** RoboCousin: Build Your Own Simulation Playground for Robust Bimanual Robotic Manipulation。
- **时间与发表状态：** 2026-09 预印本。
- **解决的问题：** 观测到仿真资产及 cousin 扩展。
- **输入：** 物体图像、场景/房间提示、RoboTwin 2.0。
- **具体流程：** SAM/SAM3 分割→SAM3D 生成→URDF/碰撞→VLM 属性→OBB/对称性抓取候选→仿真过滤与 cousin 数据。
- **物理参数从哪里来：** 质量/摩擦/尺度主要 VLM 估计；摩擦分级和虚拟10cm立方体仅一致性检查。
- **人工与标定：** 用户输入；模型与资产集；没有用虚拟参照恢复真实尺度的物理依据。
- **仿真后端与输出：** 基于 RoboTwin 2.0 的资产和专家轨迹。
- **公开实现核查：** 论文可访问；本次未定位作者正式代码下载入口，不能把宣称 release 当已复现。
- **论文证据：** 论文报告真机资产迁移与 cousin 泛化。
- **限制与复现风险：** 很新；库/代码发布待核；生成几何和属性不是测量。
- **本项目判断：** 关注自动抓取注释和数据扩展，暂不作为重建基线。

来源：[论文/原始来源](https://arxiv.org/abs/2609.08339)。

<a id="r10"></a>
**R10 · RoboSimStudio**

- **论文全名：** RoboSimStudio: An Interactive Toolkit for Human and Agent Rapid Real2Sim of Robot Manipulation Tasks。
- **时间与发表状态：** 2026-10 技术报告；作者称 CoRL 2026 LBR/工作坊展示。
- **解决的问题：** 交互式物理建模工具。
- **输入：** 任务视频、机器人/物体资产、人或 agent 反馈。
- **具体流程：** 选模型/接触/求解器→交互编辑→与实物行为对照→视觉或力反馈调参→任务试验。
- **物理参数从哪里来：** 显式选择刚体、绳、布、软体求解器及耦合；支持物理参数修改。
- **人工与标定：** 人工/agent 建模；现有材料模型和资产依赖。
- **仿真后端与输出：** Newton、Warp、MuJoCo Warp 等组合。
- **公开实现核查：** 作者工具代码公开；未本地安装。
- **论文证据：** 18类操作模拟示例；真机迁移为单项擦拭任务 pilot，主要定性比较。
- **限制与复现风险：** 论文自己承认验证规模有限；多求解器有开销；不能据工作坊展示称通用可靠。
- **本项目判断：** 值得参考物理编辑和失败反馈，不建议当前整栈迁移。

来源：[论文/原始来源](https://arxiv.org/abs/2610.18835)；[作者项目/官方文档](https://robosimstudio.github.io/)；[作者/官方实现](https://github.com/robosimstudio/robosimstudio)。

<a id="r11"></a>
**R11 · Ditto**

- **论文全名：** Ditto: Building Digital Twins of Articulated Objects From Interaction。
- **时间与发表状态：** CVPR 2022 Oral。
- **解决的问题：** 真实关节物体重建。
- **输入：** 交互前后两状态点云，实物实验用多视角 RGB-D 聚合。
- **具体流程：** 编码前后点云→隐式部件占据/分割→估计关节类型与轴→部件几何和 URDF。
- **物理参数从哪里来：** 估计运动学结构；不等同质量/摩擦辨识。
- **人工与标定：** 需要真实交互激励关节，点云采集和对齐。
- **仿真后端与输出：** URDF；论文含 robosuite/MuJoCo 实物龙头示例。
- **公开实现核查：** 作者推理/训练及数据生成代码公开。
- **论文证据：** 仿真数据定量、真实对象重建、龙头仿真动作迁回实物示例。
- **限制与复现风险：** 遮挡、少量状态和关节复杂度限制；弱激励无法唯一确定运动学。
- **本项目判断：** 真实门、盖、抽屉优先候选；固定把手无需关节模型。

来源：[论文/原始来源](https://arxiv.org/abs/2202.08227)；[作者项目/官方文档](https://ut-austin-rpl.github.io/Ditto/)；[作者/官方实现](https://github.com/UT-Austin-RPL/Ditto)。

<a id="r12"></a>
**R12 · Articulate-Anything**

- **论文全名：** Articulate-Anything: Automatic Modeling of Articulated Objects via a Vision-Language Foundation Model。
- **时间与发表状态：** ICLR 2025；预印本 2024-10。
- **解决的问题：** 生成/检索式关节模型。
- **输入：** 图像、视频或文本以及 PartNet-Mobility 等资产。
- **具体流程：** 检索部件 mesh→VLM actor/critic 摆放→关节预测→Python API 编译 URDF→渲染/碰撞反馈。
- **物理参数从哪里来：** 预测关节结构；未证明图片估计物理量等于真实测量。
- **人工与标定：** 资产库和外部 VLM/API；结果需要检查。
- **仿真后端与输出：** URDF 和物理模拟。
- **公开实现核查：** 作者代码、数据与提示公开；外部模型版本影响复现。
- **论文证据：** 关节建模与多模态输入评测，含机器人应用演示。
- **限制与复现风险：** 几何主要检索拼装；不保证目标实物尺度、轴线和隐藏结构。
- **本项目判断：** 可替代部分手工关节编辑；真实观测约束优先。

来源：[论文/原始来源](https://arxiv.org/abs/2410.13882)；[作者项目/官方文档](https://articulate-anything.github.io/)；[作者/官方实现](https://github.com/vlongle/articulate-anything)。

<a id="r13"></a>
**R13 · PhysX-Anything**

- **论文全名：** PhysX-Anything: Simulation-Ready Physical 3D Assets from Single Image。
- **时间与发表状态：** CVPR 2026；预印本 2025-11。
- **解决的问题：** 单图生成 sim-ready 物品。
- **输入：** 单张 RGB；训练用 PhysX-Mobility。
- **具体流程：** VLM 粗体素/部件树/物理描述→高精度几何 decoder→拆部件→导出仿真资产。
- **物理参数从哪里来：** 预测尺度、材料、可供性、关节等先验；不是由真实交互识别质量摩擦。
- **人工与标定：** 权重/环境和导出检查；真实尺度需外部标定。
- **仿真后端与输出：** 支持 URDF/MJCF 等多格式。
- **公开实现核查：** 作者训练/推理代码、模型及数据入口公开；README建议MuJoCo中禁用不稳定的deformable标记。
- **论文证据：** 生成几何/属性评测及仿真策略学习；本次未核到成规模真机迁移。
- **限制与复现风险：** VLM/人工偏好指标不能代替物理测量；生成背面和孔洞可能错误。
- **本项目判断：** 快速资产初稿/遮挡补全备选，关键接触面另测。

来源：[论文/原始来源](https://arxiv.org/abs/2511.13648)；[作者项目/官方文档](https://physx-anything.github.io/)；[作者/官方实现](https://github.com/ziangcao0312/PhysX-Anything)。

<a id="r14"></a>
**R14 · BundleSDF**

- **论文全名：** BundleSDF: Neural 6-DoF Tracking and 3D Reconstruction of Unknown Objects。
- **时间与发表状态：** CVPR 2023。
- **解决的问题：** 未知刚体扫描与跟踪。
- **输入：** RGB-D 视频，首帧物体 mask，内参。
- **具体流程：** 特征匹配→姿态图和记忆帧→神经物体场→全局精化→纹理 mesh 与逐帧6DoF。
- **物理参数从哪里来：** 仅几何/外观/姿态，不包含动态物理参数。
- **人工与标定：** 近距多角度观测；深度标定；实际仓库分割器需额外安装/逐帧mask。
- **仿真后端与输出：** OBJ/纹理/姿态；再做碰撞及MJCF。
- **公开实现核查：** NVIDIA 作者实现公开；README 明确在线 XMem 未内置，需自接。
- **论文证据：** HO3D、YCBInEOAT、BEHAVE 和真实扫描实验。
- **限制与复现风险：** 刚体假设；透明/高反光导致的深度失效不能凭算法名称解决。
- **本项目判断：** 独立水壶、容器等物体的优先 RGB-D 候选。

来源：[论文/原始来源](https://arxiv.org/abs/2303.14158)；[作者项目/官方文档](https://bundlesdf.github.io/)；[作者/官方实现](https://github.com/NVlabs/BundleSDF)。

<a id="r15"></a>
**R15 · PhysTwin**

- **论文全名：** PhysTwin: Physics-Informed Reconstruction and Simulation of Deformable Objects from Videos。
- **时间与发表状态：** ICCV 2025。
- **解决的问题：** 形变物体物理孪生。
- **输入：** 少视角物体交互视频和手部/物体运动。
- **具体流程：** 形状补全→质点弹簧系统→优化拓扑/刚度等物理参数→绑定高斯外观→预测新交互。
- **物理参数从哪里来：** 使用动态观测拟合弹簧系统；是实际物理辨识路线，但参数依赖模型与激励。
- **人工与标定：** 需交互视频、分割和跟踪；非静态绕拍即可。
- **仿真后端与输出：** 作者质点弹簧模拟器与高斯外观。
- **公开实现核查：** 作者代码与数据流程公开；后续 Boba 加速属于独立扩展。
- **论文证据：** 绳、布、软体等真实视频拟合与新交互/机器人应用演示。
- **限制与复现风险：** 特定材料模型；自碰撞、断裂、流体和复杂接触不是通用解决。
- **本项目判断：** 只有任务确实依赖葡萄等形变时再做专项验证。

来源：[论文/原始来源](https://arxiv.org/abs/2503.17973)；[作者项目/官方文档](https://jianghanxiao.github.io/phystwin-web/)；[作者/官方实现](https://github.com/jianghanxiao/phystwin)。

<a id="r16"></a>
**R16 · Real2Sim-Eval（软体交互）**

- **论文全名：** Real-to-Sim Robot Policy Evaluation with Gaussian Splatting Simulation of Soft-Body Interactions。
- **时间与发表状态：** 预印本 2025-11；ICRA 2026。
- **解决的问题：** 含软体的 real-to-sim 策略评估。
- **输入：** 场景/机器人/对象独立扫描、物体交互视频、真实策略。
- **具体流程：** Scaniverse GS→分割与URDF/ICP对齐→颜色校正→PhysTwin参数拟合→真实摩擦接触→配对策略评估。
- **物理参数从哪里来：** 自定义 Warp 软体物理；抓取靠摩擦接触，不把节点固定在夹爪上。
- **人工与标定：** 交互视频、分割、GS/物理对齐、相机颜色对齐和一致初始条件。
- **仿真后端与输出：** Warp + GS，Gym接口。
- **公开实现核查：** 作者仿真/训练/评估/遥操作公开；未本地复现。
- **论文证据：** 毛绒玩具装箱、绳索路由、T块推动；sim/real策略相关性。
- **限制与复现风险：** 速度、形变模型和任务规模有限；不能直接导出普通刚体MJCF替代。
- **本项目判断：** 软体任务验收的重要参考，比只看渲染更切题。

来源：[论文/原始来源](https://arxiv.org/abs/2511.04665)；[作者项目/官方文档](https://real2sim-eval.github.io/)；[作者/官方实现](https://github.com/kywind/real2sim-eval)。

<a id="r17"></a>
**R17 · SimOpt**

- **论文全名：** Closing the Sim-to-Real Loop: Adapting Simulation Randomization with Real World Experience。
- **时间与发表状态：** 预印本 2018；2019 版本。
- **解决的问题：** 经典动力学随机化校准。
- **输入：** 已有仿真、策略及少量真实执行轨迹。
- **具体流程：** 仿真训练→真实少量rollout→比较轨迹→更新模拟参数分布→重复训练。
- **物理参数从哪里来：** 从真实行为优化参数分布；不是重建几何。
- **人工与标定：** 需要真实动作执行、观测同步、参数范围和任务相关轨迹。
- **仿真后端与输出：** 方法可用于多模拟器；不能直接等同本项目实现。
- **公开实现核查：** 论文和作者实验页面可访问；本次未核到原论文完整官方训练仓库。
- **论文证据：** 两项真机任务：摆动插孔与开抽屉。
- **限制与复现风险：** 参数可能不唯一；需要真实试验；分布拟合不是每个参数都测准。
- **本项目判断：** 借鉴基于真实残差更新摩擦/控制/随机化范围。

来源：[论文/原始来源](https://arxiv.org/abs/1810.05687)；[作者项目/官方文档](https://sites.google.com/view/simopt)。

<a id="r18"></a>
**R18 · BayesSim**

- **论文全名：** BayesSim: adaptive domain randomization via probabilistic inference for robotics simulators。
- **时间与发表状态：** RSS 2019。
- **解决的问题：** 经典模拟参数不确定性估计。
- **输入：** 模拟器生成轨迹与真实观测轨迹。
- **具体流程：** 采样参数/模拟轨迹→条件密度估计→真实轨迹推断参数后验→用于域随机化。
- **物理参数从哪里来：** 对物理参数给分布而非唯一猜测。
- **人工与标定：** 需选参数、轨迹摘要和充分激励；先有可信几何与控制接口。
- **仿真后端与输出：** 黑盒模拟器通用方法。
- **公开实现核查：** 作者 bayes_sim 实现公开；依赖较旧需隔离复现。
- **论文证据：** 控制和机器人问题的参数后验与策略对照。
- **限制与复现风险：** 摘要不足和模型误差可产生偏后验；不能修复错误碰撞拓扑。
- **本项目判断：** 适合将未知摩擦/质量保留成有数据支持的不确定区间。

来源：[论文/原始来源](https://arxiv.org/abs/1906.01728)；[作者项目/官方文档](https://www.roboticsproceedings.org/rss15/p29.html)；[作者/官方实现](https://github.com/rafaelpossas/bayes_sim)。

<a id="r19"></a>
**R19 · SIMPLER**

- **论文全名：** Evaluating Real-World Robot Manipulation Policies in Simulation。
- **时间与发表状态：** CoRL 2024。
- **解决的问题：** 仿真评估协议与基线。
- **输入：** 已知机器人、真实环境参照和策略。
- **具体流程：** 匹配控制与视觉→构建任务环境→视觉匹配/变体聚合→配对sim/real评估。
- **物理参数从哪里来：** 强调控制差异与视觉差异；不要求完整几何孪生。
- **人工与标定：** 人工构建环境和匹配控制/相机。
- **仿真后端与输出：** SAPIEN/ManiSkill 系列、Gym。
- **公开实现核查：** 作者环境与评估代码公开。
- **论文证据：** 常见 Google Robot、WidowX 设置的真机配对验证。
- **限制与复现风险：** 特定相机、机器人和任务；不能直接验证G1灵巧手。
- **本项目判断：** 优先借鉴控制一致性、相关性和排序评估。

来源：[论文/原始来源](https://arxiv.org/abs/2405.05941)；[作者项目/官方文档](https://simpler-env.github.io/)；[作者/官方实现](https://github.com/simpler-env/SimplerEnv)。

<a id="r20"></a>
**R20 · SplatMesh / Splatting Physical Scenes**

- **论文全名：** Splatting Physical Scenes: End-to-End Real-to-Sim from Imperfect Robot Data。
- **时间与发表状态：** 2025-06 预印本。
- **解决的问题：** 联合几何、外观与机器人标定。
- **输入：** 已有粗模型、RGB与机器人本体状态。
- **具体流程：** mesh表面绑定GS→可微渲染+MJX→优化顶点、GS、相机和机器人状态。
- **物理参数从哪里来：** 实验重点是标定与几何；不能按标题推断已验证通用质量/摩擦辨识。
- **人工与标定：** 已有拓扑和近似初始化、机器人轨迹。
- **仿真后端与输出：** MuJoCo/MJX + SplatMesh。
- **公开实现核查：** 论文可访问；本次未定位独立官方完整实现。
- **论文证据：** ALOHA2等真实机器人数据的标定、几何/渲染实验。
- **限制与复现风险：** 拓扑固定；球面初始网格不能凭优化生成把手孔；局部极值与重照明限制。
- **本项目判断：** MuJoCo架构研究价值高，先作为后续优化方向。

来源：[论文/原始来源](https://arxiv.org/abs/2506.04120)。

<a id="r21"></a>
**R21 · ROSE**

- **论文全名：** ROSE: Reconstructing Objects, Scenes, and Trajectories from Casual Videos for Robotic Manipulation。
- **时间与发表状态：** 2025 项目/投稿稿件；正式发表状态未核定。
- **解决的问题：** 随手视频到物体、场景和轨迹。
- **输入：** 单目人类操作视频。
- **具体流程：** 视频场景/相机恢复→对象分割→对象重建与6DoF轨迹→机器人规划/策略。
- **物理参数从哪里来：** 主要粗物理先验；未证实完整实际参数辨识。
- **人工与标定：** 遮挡、尺度/重力对齐、视频对象跟踪。
- **仿真后端与输出：** 项目展示可交互场景和机器人部署。
- **公开实现核查：** 项目可访问；稿件检索可见，但直接PDF复核遇到OpenReview浏览器验证；未发现作者代码入口；不计为可直接复现。
- **论文证据：** 项目展示多项真机动作；验证规模与发表状态待进一步确认。
- **限制与复现风险：** 可见视频约束不足；没有独立检验其物理精度。
- **本项目判断：** 列入观察，暂不占首轮实施资源。

来源：[论文/原始来源](https://openreview.net/pdf/e4e4231c5e8a7cef3e977d568859001ececf1c6c.pdf)；[作者项目/官方文档](https://rose-project-2025.github.io/)。

<a id="r22"></a>
**R22 · Agentic RSR**

- **论文全名：** Agentic RSR: Real-to-Sim-to-Real through Scene Reconstruction and Execution-Grounded Robot Policies。
- **时间与发表状态：** 2026-10 预印本。
- **解决的问题：** agent闭环重建与策略。
- **输入：** 工作区视频、任务和已知机器人模型。
- **具体流程：** 机器人作为尺度/坐标锚点→agent视觉反馈修场景→MuJoCo物理检查→特权状态/视觉/随机化策略迭代→真机。
- **物理参数从哪里来：** 通过交互检查完善配置；不等于全部参数实测。
- **人工与标定：** 依赖大模型、现有机器人和多轮评估。
- **仿真后端与输出：** MuJoCo与共享任务接口。
- **公开实现核查：** 论文称代码/场景将公开；本次未核到完整官方发布。
- **论文证据：** 18场景、两类机器人；报告sim/real任务结果。
- **限制与复现风险：** 0.1057m深度MAE参照的是估计深度，不是计量真值；80%是相对模拟成功的保留比例，非全部任务真实成功率。
- **本项目判断：** 可参考自动验收迭代；不能作精细手指接触精度证据。

来源：[论文/原始来源](https://arxiv.org/abs/2610.10479)。

<a id="r23"></a>
**R23 · Asset/Scene Reconstruction Effects**

- **论文全名：** Measuring Asset and Scene Reconstruction Effects in Real-to-Sim Robot Evaluation。
- **时间与发表状态：** 2026-09/10 预印本。
- **解决的问题：** 重建质量影响的受控研究。
- **输入：** 同一双臂工作站、相同真实照片/视频、两种资产流程。
- **具体流程：** 标定尺度/专门配置的几何物理场景 vs 自建默认流程→同策略任务运行→对比真实评分。
- **物理参数从哪里来：** 比较作者配置物理与引擎默认；作者物理仍含VLM/材料表估计。
- **人工与标定：** 一套真实场景、人工配置和统一评分。
- **仿真后端与输出：** 实验使用的仿真资产及评估脚本。
- **公开实现核查：** 论文声明释放脚本/资产；本次未独立定位核验完整下载包。
- **论文证据：** 2策略×5任务；报告相关性与绝对评分误差。
- **限制与复现风险：** 同时改变多项因素，无法分离几何/尺度/物理贡献；对照是单图、手定尺度的PolaRiS-inspired实现。
- **本项目判断：** 用于提醒做消融和防止夸大结论，不作为算法冠军。

来源：[论文/原始来源](https://arxiv.org/abs/2610.00731)。

<a id="r24"></a>
**R24 · Curless–Levoy / TSDF 融合**

- **论文全名：** A Volumetric Method for Building Complex Models from Range Images。
- **时间与发表状态：** SIGGRAPH 1996。
- **解决的问题：** 经典几何融合。
- **输入：** 已配准的多视角深度/距离图。
- **具体流程：** 带置信度的截断有符号距离累积→零等值面提取。
- **物理参数从哪里来：** 只生成表面；没有对象语义、质量、摩擦或关节。
- **人工与标定：** 需要可靠深度、内外参和公制尺度。
- **仿真后端与输出：** 体积/点云/mesh；现代实现如Open3D。
- **公开实现核查：** 原论文可访问；本项目Open3D是现代实现，不能称1996原始代码复现。
- **论文证据：** 经典范围图几何融合实验，后续系统长期使用。
- **限制与复现风险：** 深度系统偏差和配准误差会累积；体素大小不是测量精度。
- **本项目判断：** 首选可解释的背景几何对照基线。

来源：[论文/原始来源](https://www.graphics.stanford.edu/papers/volrange/paper_2_levels/paper.html)；[作者项目/官方文档](https://www.open3d.org/docs/release/tutorial/pipelines/rgbd_integration.html)。

<a id="r25"></a>
**R25 · KinectFusion**

- **论文全名：** KinectFusion: Real-Time Dense Surface Mapping and Tracking; KinectFusion: Real-time 3D Reconstruction and Interaction Using a Moving Depth Camera。
- **时间与发表状态：** 2011；ISMAR/UIST 两篇相关原始工作。
- **解决的问题：** 实时RGB-D建图经典。
- **输入：** 移动深度相机连续观测。
- **具体流程：** 相机到模型跟踪→TSDF融合→raycast反馈→连续扫描。
- **物理参数从哪里来：** 只处理几何表面；动态交互能力不要与物理参数识别混同。
- **人工与标定：** 相机标定、适用扫描范围和足够表面约束。
- **仿真后端与输出：** TSDF/mesh。
- **公开实现核查：** Microsoft原始项目/论文可访问；Open3D等为后续实现，不标作原始官方源码。
- **论文证据：** 真实深度相机扫描与交互展示。
- **限制与复现风险：** 原始版本体积/漂移限制；大场景需回环与重融合。
- **本项目判断：** 理解RGB-D工程基线；不必复活旧完整工具链。

来源：[论文/原始来源](https://www.microsoft.com/en-us/research/publication/kinectfusion-real-time-dense-surface-mapping-tracking/)；[作者项目/官方文档](https://www.microsoft.com/en-us/research/project/kinectfusion-project-page/)。

<a id="r26"></a>
**R26 · Choi 2015 / Open3D 重建系统**

- **论文全名：** Robust Reconstruction of Indoor Scenes; Open3D Reconstruction System。
- **时间与发表状态：** CVPR 2015；Open3D为后续官方工程实现。
- **解决的问题：** 鲁棒RGB-D场景几何。
- **输入：** 标定后的RGB-D视频。
- **具体流程：** 局部fragment→几何配准→鲁棒全局优化过滤错误边→精配准/TSDF融合。
- **物理参数从哪里来：** 无动态物理辨识。
- **人工与标定：** 深度质量、相机与全局坐标校准；检查回环。
- **仿真后端与输出：** 点云/mesh；本地已采用Open3D0.19分步系统。
- **公开实现核查：** 论文公开；Open3D官方文档/实现公开；整体还参考后续配准论文。
- **论文证据：** 室内真实数据几何重建对照。
- **限制与复现风险：** 重复结构/弱纹理/反射会失配；整个房间mesh不自动成为独立可动物体。
- **本项目判断：** 当前仓库可保留为基准，但必须用真实采集和独立测量验收。

来源：[论文/原始来源](https://openaccess.thecvf.com/content_cvpr_2015/html/Choi_Robust_Reconstruction_of_2015_CVPR_paper.html)；[作者项目/官方文档](https://www.open3d.org/docs/release/tutorial/reconstruction_system/index.html)；[作者/官方实现](https://github.com/isl-org/Open3D)。

<a id="r27"></a>
**R27 · BundleFusion**

- **论文全名：** BundleFusion: Real-time Globally Consistent 3D Reconstruction using On-the-fly Surface Re-integration。
- **时间与发表状态：** ACM TOG 2017。
- **解决的问题：** 全局一致RGB-D扫描。
- **输入：** RGB-D连续视频。
- **具体流程：** 层级全局位姿优化→回环/重定位→撤销旧融合并重融合。
- **物理参数从哪里来：** 几何重建，无物理参数。
- **人工与标定：** 可靠RGB-D与标定、长轨迹覆盖。
- **仿真后端与输出：** 全局mesh与相机轨迹。
- **公开实现核查：** 作者代码/数据公开，工具链较旧。
- **论文证据：** 7个大场景数据及几何重建实验。
- **限制与复现风险：** 旧CUDA/系统依赖；全局一致不等于绝对尺寸真值。
- **本项目判断：** 理解全局位姿和重融合，作为数据/方法参考。

来源：[论文/原始来源](https://arxiv.org/abs/1604.01093)；[作者项目/官方文档](https://graphics.stanford.edu/projects/bundlefusion/)；[作者/官方实现](https://github.com/niessner/BundleFusion)。

<a id="r28"></a>
**R28 · COLMAP SfM/MVS + OpenMVS**

- **论文全名：** Structure-from-Motion Revisited; Pixelwise View Selection for Unstructured Multi-View Stereo; OpenMVS。
- **时间与发表状态：** COLMAP CVPR/ECCV 2016；OpenMVS为独立工程库。
- **解决的问题：** 经典多视角摄影测量。
- **输入：** 有重叠和纹理的多视角RGB。
- **具体流程：** 特征/匹配→SfM与bundle adjustment→稠密MVS→网格/纹理。
- **物理参数从哪里来：** 仅几何外观。
- **人工与标定：** 单目必须外部定尺度；光照稳定、物体不变形、遮罩。
- **仿真后端与输出：** 相机/点云/mesh；可进入任意资产编译器。
- **公开实现核查：** 各自官方开源；不是一篇论文的单一官方流程。
- **论文证据：** 广泛多视角几何评测，也被Re³Sim等采用。
- **限制与复现风险：** 透明、镜面、纯色和细杆薄面困难；需拍到抓取背面。
- **本项目判断：** RGB条件下必要基线；与神经方法用同一标定数据比。

来源：[论文/原始来源](https://colmap.github.io/)；[作者项目/官方文档](https://github.com/cdcseacave/openMVS)；[作者/官方实现](https://github.com/colmap/colmap)。

<a id="r29"></a>
**R29 · Neural RGB-D Surface Reconstruction**

- **论文全名：** Neural RGB-D Surface Reconstruction。
- **时间与发表状态：** CVPR 2022；预印本2021。
- **解决的问题：** 深度监督神经表面。
- **输入：** RGB-D序列和初始相机位姿。
- **具体流程：** 学习截断SDF与颜色→RGB/深度监督→联合相机修正→mesh。
- **物理参数从哪里来：** 表面几何；不是Dynamics模型。
- **人工与标定：** 深度单位和内参；初始位姿/尺度不能随意猜。
- **仿真后端与输出：** SDF/mesh。
- **公开实现核查：** 作者代码公开。
- **论文证据：** ScanNet等真实RGB-D重建与经典融合对照。
- **限制与复现风险：** 优化开销、深度系统偏差、未观测区域；不能自动分离真实物体物理。
- **本项目判断：** 比density-NeRF→Poisson更直接的接触几何候选，须同数据验证。

来源：[论文/原始来源](https://arxiv.org/abs/2104.04532)；[作者项目/官方文档](https://dazinovic.github.io/neural-rgbd-surface-reconstruction/)；[作者/官方实现](https://github.com/dazinovic/neural-rgbd-surface-reconstruction)。

<a id="r30"></a>
**R30 · NeuS2**

- **论文全名：** NeuS2: Fast Learning of Neural Implicit Surfaces for Multi-view Reconstruction。
- **时间与发表状态：** ICCV 2023；预印本2022-12。
- **解决的问题：** 高效神经隐式表面。
- **输入：** 多视角RGB及相机参数。
- **具体流程：** 多分辨率编码与SDF渲染优化→提取表面。
- **物理参数从哪里来：** 无实际动力学参数。
- **人工与标定：** 相机位姿、尺度、对象遮罩/背景条件。
- **仿真后端与输出：** SDF/mesh。
- **公开实现核查：** 作者代码公开，含扩展分支。
- **论文证据：** 多视角表面重建基准实验。
- **限制与复现风险：** 几何优化不能凭空保证不透明假设外的正确性；薄结构需验证。
- **本项目判断：** 物品RGB扫描第二候选，不作为整场景端到端方案。

来源：[论文/原始来源](https://arxiv.org/abs/2212.05231)；[作者项目/官方文档](https://vcai.mpi-inf.mpg.de/projects/NeuS2/)；[作者/官方实现](https://github.com/19reborn/NeuS2)。

<a id="r31"></a>
**R31 · 2D Gaussian Splatting**

- **论文全名：** 2D Gaussian Splatting for Geometrically Accurate Radiance Fields。
- **时间与发表状态：** SIGGRAPH 2024。
- **解决的问题：** 几何与视觉联合表示。
- **输入：** 多视角RGB、已知/估计相机。
- **具体流程：** 用有方向平面高斯→深度畸变和法线一致约束→渲染与网格提取。
- **物理参数从哪里来：** 没有质量、关节和可执行接触定义。
- **人工与标定：** 相机/尺度标定；后续对象分离和碰撞处理。
- **仿真后端与输出：** 2DGS/mesh。
- **公开实现核查：** 作者代码/数据公开；PolaRiS采用。
- **论文证据：** 表面几何与视觉基准。
- **限制与复现风险：** 更好的表面指标不保证洞、薄结构与碰撞正确；GS不是物理资产。
- **本项目判断：** 作为RGB路线的视觉/表面候选，和TSDF并列对照。

来源：[论文/原始来源](https://arxiv.org/abs/2403.17888)；[作者项目/官方文档](https://surfsplatting.github.io/)；[作者/官方实现](https://github.com/hbb1/2d-gaussian-splatting)。

<a id="r32"></a>
**R32 · MAtCha Gaussians**

- **论文全名：** MAtCha Gaussians: Atlas of Charts for High-Quality Geometry and Photorealism From Sparse Views。
- **时间与发表状态：** CVPR 2025 Highlight；预印本2024-12。
- **解决的问题：** 稀疏图像表面与外观。
- **输入：** 稀疏多视角RGB、深度先验与相机。
- **具体流程：** atlas of charts建模表面→2D高斯渲染→几何/外观优化。
- **物理参数从哪里来：** 不含动态物理辨识。
- **人工与标定：** 先验与相机/尺度；输出mesh后还需物理编辑。
- **仿真后端与输出：** 表面mesh与高斯。
- **公开实现核查：** 作者核心代码公开；README仍列部分评估脚本待发布。
- **论文证据：** 多视角几何与渲染评测；被Zero-HLM作为视觉参考。
- **限制与复现风险：** 外部先验误差、未观测几何和标定限制。
- **本项目判断：** 与Zero-HLM一起读；不因其使用就默认优于本项目RGB-D基线。

来源：[论文/原始来源](https://arxiv.org/abs/2412.06767)；[作者项目/官方文档](https://anttwo.github.io/matcha/)；[作者/官方实现](https://github.com/Anttwo/MAtCha)。

<a id="r33"></a>
**R33 · CoACD**

- **论文全名：** Approximate Convex Decomposition for 3D Meshes with Collision-Aware Concavity and Tree Search。
- **时间与发表状态：** SIGGRAPH 2022。
- **解决的问题：** 网格到碰撞几何。
- **输入：** 已有三角网格。
- **具体流程：** 碰撞感知凹度度量→树搜索分割→多个凸块。
- **物理参数从哪里来：** 生成碰撞代理；不重建真实几何，不校准摩擦质量。
- **人工与标定：** 阈值/预处理/块数选择；任务接触检查。
- **仿真后端与输出：** 凸分块，可编译到多物理引擎。
- **公开实现核查：** 作者代码与文档公开。
- **论文证据：** 分解质量与碰撞用途实验；现仓库已用。
- **限制与复现风险：** 输入错误不会自动修复；孔洞可能受预处理/近似影响；更多凸块不保证总体更好。
- **本项目判断：** 保留为资产编译工具，按物体/接触区域验收并控制成本。

来源：[论文/原始来源](https://colin97.github.io/CoACD/)；[作者/官方实现](https://github.com/SarahWeiii/CoACD)。

<a id="r34"></a>
**R34 · SimFoundry**

- **论文全名：** SimFoundry: Modular and Automated Scene Generation for Policy Learning and Evaluation。
- **时间与发表状态：** 2026-06 预印本；NVIDIA GEAR官方研究项目。
- **解决的问题：** 自动场景生成、cousin、策略评估。
- **输入：** 单段真实RGB视频；可选真实深度/背景扫描。
- **具体流程：** 场景理解/深度/分割→生成物体mesh→姿态/尺度对齐→关节→CoACD→物理属性→消穿透→导出→cousin。
- **物理参数从哪里来：** 质量与摩擦由VLM赋值；仿真稳定不代表实测正确。
- **人工与标定：** 模型/API和权重；需要独立尺度核验；背景可自动补全或另拍。
- **仿真后端与输出：** 论文含PyBullet稳定化和IsaacLab下游；当前代码主输出OmniGibson/USD。
- **公开实现核查：** NVlabs官方核心重建/关节/增强与示例公开；自动背景已有文档/脚本入口但News仍标Coming Soon；训练/评估代码明确未发布。
- **论文证据：** 7任务×5策略配对评估和真机学习/泛化；作者报告相关性。
- **限制与复现风险：** 模型/生成先验叠加；桌面布局假设；公开代码覆盖不等于论文全链齐备。
- **本项目判断：** 新方法第一梯队对照；借用模块化资产结构，勿直接承诺MuJoCo/G1即插即用。

来源：[论文/原始来源](https://arxiv.org/abs/2606.28276)；[作者项目/官方文档](https://research.nvidia.com/labs/gear/simfoundry/)；[作者/官方实现](https://github.com/NVlabs/SimFoundry)。

<a id="r35"></a>
**R35 · TwinAligner**

- **论文全名：** TwinAligner: Visual-Dynamic Alignment Empowers Physics-aware Real2Sim2Real for Robotic Manipulation。
- **时间与发表状态：** 2025-12 预印本；本次未核定正式会议。
- **解决的问题：** 视觉与刚体动态共同对齐。
- **输入：** 物体/场景多视角RGB、RGB-D标定、机器人撞击-滑动轨迹。
- **具体流程：** 物体SDF→GS；场景PGSR/TSDF；URDF对齐→相机细化→先控制器后质量/摩擦/质心优化。
- **物理参数从哪里来：** 用真实Control-Hit-Slide轨迹和ADD/ADD-S目标拟合刚体参数。
- **人工与标定：** 实际交互、6DoF跟踪、控制同步和初始模型；参数可辨识性需要检查。
- **仿真后端与输出：** mesh/GS与机器人仿真；迁移到MuJoCo需适配。
- **公开实现核查：** 作者视觉重建/视点对齐/采集代码公开；README的Dynamic Real2Sim仍未勾选、文档写Coming soon。
- **论文证据：** 论文含动态轨迹拟合、真机迁移与跨环境策略评估。
- **限制与复现风险：** 动力学核心发布尚不完整；单次滑动不自动唯一确定质量；不能照搬刚体模型到葡萄形变。
- **本项目判断：** 刚体物理辨识的重点论文；先借鉴实验设计，不假设已有可运行全实现。

来源：[论文/原始来源](https://arxiv.org/abs/2512.19390)；[作者项目/官方文档](https://twin-aligner.github.io/)；[作者/官方实现](https://github.com/TwinAligner/TwinAligner)。
