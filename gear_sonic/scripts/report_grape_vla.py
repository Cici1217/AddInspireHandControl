"""Build the local evidence report for the frozen 20261116 grape experiment.

This report deliberately separates benchmark results, invalid attempts and
privileged/modified-physics controls. It launches no simulation or training.
"""
import argparse
from collections import Counter
import html
import json
from pathlib import Path


def read(path):
    return json.loads(path.read_text())


def build(base):
    rows=read(base/'analysis.json');manifest=read(base/'manifest.json')
    integrity=read(base/'integrity_audit.json');probe=read(base/'offline_probe/summary.json')
    controls=base.parent/'20261116_controls';tracking=read(controls/'demo_tracking.json')
    trial={t['id']:t for t in manifest['trials']}
    diagnoses={r['trial']:read(Path(r['attempt'])/'diagnosis.json') for r in rows}
    counts=Counter(e['type'] for d in diagnoses.values() for e in d['confirmed'])
    chunks=[]
    def paragraph(text):chunks.append(text.strip())
    paragraph('葡萄 VLA 仿真实测报告｜experiment/sim-real-rl｜2026-11-16\n'
              '正式组：20261116_v3，冻结清单 9 个位置 × 3 个朝向，每轮 30 秒。\n'
              '本次只做仿真评估、诊断及后续训练建议；没有启动 RL，也没有向真机发送动作。')
    paragraph('结果：接触葡萄 13/27（48.1%）；满足标准的抓住并抬起 0/27；放回 0/27；返回 0/27；完整任务 0/27。\n'
              '以上是依次完成的阶段，放回/返回只能在前一阶段成功后计分。不能解释为机器人从不放下或从不收手。\n'
              '27/27 都完整发送 1500 帧、运行 30 秒，正式组运行故障 0/27、倒地 0/27。\n'
              '补充现象：t26 有一次真实短暂抓起，抬离 5 cm 后保持 0.899 秒，随后滑落。短暂抓起为 1/27（3.7%），不满足预设 1 秒标准。\n'
              '每种位置/朝向只有一次闭环试验，没有独立重复估计随机性；这些是本清单的描述性比例，不是真机成功率或可靠泛化概率。')
    grouped=[]
    for x in (.38,.41,.44):
        for y in (-.14,-.08,-.02):
            subset=[r for r in rows if trial[r['trial']]['xy_m']==[x,y]]
            grouped.append(f'({x:.2f}, {y:.2f}) m：接触 {sum(r["touch"] for r in subset)}/3；合格抬起/完整任务 0/3')
    paragraph('按名义位置分组（每组 3 个朝向，受实际站位差异混淆）\n'+'\n'.join(grouped))
    paragraph('判据（测试前冻结）\n'
              '接触：右手、手腕或掌与葡萄的接触法向力至少 0.02 N。接触不等于抓住。\n'
              '抬起：葡萄碰撞几何的最低点比初始稳定最低点高至少 5 cm，连续至少 1 秒；拇指和其他手指同时有至少 0.02 N 接触，朝向相反的接触法线点积 < -0.1；无桌面或其他身体支撑；吊挂支撑关闭。\n'
              '放回：在合格抬起后，接触桌面，最低点在初始高度 ±2 cm 内，物体线速度 < 0.05 m/s，且无手接触，连续 1 秒。\n'
              '返回：在合格放回后，右掌距离推理开始位置 < 5 cm，native6 手指最大角度差 ≤ 0.15 rad，连续 1 秒。\n'
              '完整：上述阶段按序发生、30 秒窗口完整、无倒地和吊挂支撑。另检查指令中的 once，重复空抓不算完成。\n'
              '状态与接触采样约 50 Hz；间断超过 60 ms 不跨越计算连续保持。未因 t26 接近标准而事后放宽阈值。若仅作敏感性说明、将保持改成 0.8 秒，抬起将是 1/27，仍不能证明完整任务成功。')
    paragraph('链路核对\n'
              'checkpoint：outputs/checkpoints/finetuned/checkpoint-11200-grape；3 个权重分片存在，模态和动作维度检查通过。配置、源码及当前 SONIC 文件哈希见 audit.json、server_audit.json、source_snapshot/。\n'
              '任务文本：'+manifest['prompt']+'\n'
              '输入：640×480 RGB，仿真相机约 30 Hz，JPEG 传输的通道顺序已核对。当前实际 eval 预处理为方形 LetterBoxPad → 最短边 256 → 中心 95% 裁剪 → 最短边 256；配置里的 image_crop_size=230、letter_box_transform=false 不是该分支实际执行路径。训练路径同样使用 letterbox。\n'
              '状态映射：身体 29 关节按明确名称映射到 URDF 的 41 个驱动关节；双手分别使用 native6（小指、无名指、中指、食指、拇指弯曲、拇指旋转），不把 URDF 手指顺序当作 native 顺序；重力来自机身四元数。\n'
              '动作：motion_token64 + 左右手各 6，horizon=40，控制 50 Hz，RTC overlap=20、frozen=5、ramp=1.0；必须收到 rtc_applied。正式组每轮推理延迟 p95 为 59.5–59.7 ms。物理步长 5 ms（200 Hz）。\n'
              '超时/保护：身体状态超时 0.25 s，手状态新鲜度 0.3 s，最大 hold 0.1 s，lateness 0.02 s；手动作位置和速率限幅保留。原始反馈、目标、限幅后目标与计数均保存。\n'
              '每轮使用新仿真、SONIC、VLA 客户端，调用服务端 reset；但该服务端 reset 是无状态 no-op，不能重置 GPU 采样随机数。NumPy seed=16000…16026 已记录，不能宣称逐位可复现。')
    paragraph('场景、初始状态与限制\n'
              '桌面高 0.72 m，中心 x=0.52 m，宽 0.80 m、深 0.50 m，前侧内凹；屏风为 4 扇、高 1.8 m。葡萄用 31 个椭球构成 0.12 kg 刚体，摩擦系数 0.9；叶子、枝梗仅视觉显示。上述尺寸、相机外参和物理参数是依据照片/demo 的估计，没有实测标定，也不包含真实葡萄的柔性和损伤。\n'
              '世界坐标 x 向机器人前方，y 向机器人左方；冻结网格 x={0.38,0.41,0.44} m，y={-0.14,-0.08,-0.02} m，yaw={15,75,135}°。默认位置 t13=(0.41,-0.08,15°) 保留。位置基于 demo 手部 FK 工作区近似，不能当作测得的真实物体坐标。\n'
              '每轮同一 scene_start 准备姿态，站立后按模拟 9，支撑分 2 秒释放，再等到释放请求后 8 秒才推理。实际全部推理样本支撑关闭。葡萄在所有实际初始视角均可见（至少 '+str(integrity['minimum_initial_grape_pixels'])+' 像素），预检查摆放稳定。\n'
              '重要限制：同样的 reset/站立流程没有得到完全相同的最终站姿。实际推理开始的 root x/y 峰峰差分别为 '
              f"{integrity['initial_root_peak_to_peak_xyz_m'][0]*100:.2f}/{integrity['initial_root_peak_to_peak_xyz_m'][1]*100:.2f} cm。"
              '这与 3 cm 网格间距同量级，混淆了位置效应；本组适合诊断当前整条部署链路，不能单独用于推断哪个位置/朝向更容易。实际 qpos/qvel、物体姿态见每轮 attempt.json，物体相对 root 的坐标见 extended_review.json。\n'
              '下一轮比较模型或 RL 前，应增加站稳后位置、朝向、手掌位置的验收/复位门槛，并做每个配置多随机种子重复。当前不能声称起点完全一致。')
    paragraph('确认的失败现象（可重叠）\n'
              f"闭合时手指距离葡萄 > 1.5 cm：{counts['fingers_close_away_from_grape']}/27。\n"
              f"重复闭合且无合格抬起：{counts['repeated_closure_without_valid_lift']}/27。\n"
              f"模型始终没有给出食指/中指均值 > 0.45 rad 的闭合目标：{counts['no_finger_closing_target_above_0.45_rad']}/27（t07、t16、t17、t23）。这几轮不是只被限幅器拦住了完整闭合命令。\n"
              f"手/腕与桌接触：{counts['hand_table_contact']}/27；接触本身不等于卡住。\n"
              't26：短暂抓起后失去手指接触并落回桌面；t01：推动并翻转葡萄，物体原点升高，不能算抬起。\n'
              '正式组没有推理超时、通信中断、控制保护中止或倒地。最大 root 平面漂移约 10.1 cm、最低 root 高度约 0.782 m；漂移存在，未达到倒地阈值。\n'
              't16 最后 5 秒手掌每轴变化 < 2 mm，动作仍在 50 Hz 连续发送；t25 末段手掌每轴变化 < 6 mm。这是运动停滞/低变化输出的证据，不是进程停止。原因须结合接触和任务阶段判断。')
    paragraph('关键证据与时间（task 为推理开始后的秒，video 为原录像中的秒）\n'
              't13 默认位置：闭合 task 8.43 / 17.59 / 26.95 s，对应 video 46.83 / 56.00 / 65.37 s，最近手指与葡萄的几何间隙约 3.64 / 9.24 / 10.01 cm，重复抓空。握持中心近似偏差不能与最近表面间隙混用。\n'
              't16：持续桌面接触和近静止手掌，没有明显闭合目标；看 review.jpg、diagnosis.json 中精确接触时间与力。\n'
              't26：task 9.396–10.295 s（video 47.73–48.63 s）在双指对向接触下离桌超过 5 cm；最高 25.54 cm。约 task 10.315 s 失去接触、10.555 s 再接触桌面。之后没有完成返回。\n'
              't26 失去接触附近食指/中指目标仍约 0.88 rad、实测约 0.72 rad，没有瞬间完全张手的命令；抓持几何、接触力和减弱的目标共同作用仍需区分。看 t26_brief_grasp_then_slip.mp4 和该轮 lift_review.jpg。\n'
              't01：物体平面位移最高约 31.2 cm，原点升高 7.28 cm，但碰撞最低点最高仅升约 1.29 cm；若只用原点 z 做奖励就会误判。\n'
              '逐轮闭合时间、手指间隙、接触力、初始状态和双视角视频链接见本报告附表及每轮 diagnosis.json。')
    paragraph('对照实验及其解释\n'
              'A. 物理可抓性：20261116_v1/physics_control_02 使用相同手部 PD/力矩上限，不焊接、不搬移物体、不对物体加外力。正确绕过桌沿并修正约 2 cm 的落手位置后，葡萄最低点在 12–14 s 始终 ≥0.795865 m（离桌 ≥7.59 cm），有对向手指接触、无桌面接触。此对照支撑机身，证明手和葡萄的物理模型可以夹持，不能算自由站立 VLA 成功。初始直线接近被桌挡住的失败搜索也保留。t26 另提供自由站立下真实短暂抓持的证据。\n'
              'B. 视觉/语言离线对照：取训练集 ep0/11/30 的 4/8/12 s，共 9 个状态，每个条件 3 次（81 次查询），固定关节状态与 RTC 历史。真实图+正确文本、真实图+test data、同关节仿真图+正确文本，分别得到右手动作 RMSE '
              f"{probe['real_correct']['right_hand_joints_rmse_after_frozen']:.4f} / {probe['real_wrong_prompt']['right_hand_joints_rmse_after_frozen']:.4f} / {probe['sim_correct']['right_hand_joints_rmse_after_frozen']:.4f} rad；token RMSE 分别 "
              f"{probe['real_correct']['motion_token_rmse_after_frozen']:.4f} / {probe['real_wrong_prompt']['motion_token_rmse_after_frozen']:.4f} / {probe['sim_correct']['motion_token_rmse_after_frozen']:.4f}。\n"
              '这支持图像条件变化显著影响预测，优先标定相机、物体形状和颜色有依据。它不是闭环成功率：样本来自训练集、使用真实历史，仿真图的物体/root 姿态也只是近似，所以不能把差异全部归为纹理，不能证明只改相机就会成功。错误文本影响较小也不意味着可以忽略正确文本。\n'
              'C. 真实动作 token 重放：ep11 的 1484 帧由当前低延迟 SONIC 执行，末尾补持至 1500 帧。1–29.68 s 身体 29 关节 RMSE '
              f"{tracking['body29_rmse_rad']:.4f} rad，右臂 7 关节 RMSE {tracking['right_arm7_rmse_rad']:.4f} rad，右臂绝对误差 p95 {tracking['right_arm_error_p50_p95_rad'][1]:.4f} rad。"
              '支持当前 token/关节链路基本能跟随 demo。采集时 SONIC 哈希未保存，历史版本身份仍不能证实；也不能把这个重放当作 VLA 推理成功。\n'
              'D. t16 固定动作序列，桌碰撞开/关：开时 1238 个采样有手桌接触、无葡萄接触；关时手桌接触 0、接触到葡萄，仍未抬起。相同 token 下桌碰撞会影响可到达轨迹；但两次初始 root 差约 6.74 cm，不能宣称它严格隔离了桌沿因素。关桌碰撞是非物理诊断，不作为修复或成功。\n'
              'E. 自由站立 IK→SONIC 对照：尝试把已能物理抓持的参考轨迹经 IK/SONIC 执行，因接触造成 thumb_rotation=-0.01624 rad 越过仿真 0.01 rad 容差而停止。没有放宽保护掩盖问题。该桥接方案目前未验证可用，不能直接作为 RL 残差接口。\n'
              'F. t26 固定动作序列与加强握持目标的对照：见后面的对照表和 grip_hold_control.json；只改 9–12 s 右手目标为 [1.1,1.1,1.1,1.1,0.4,0.85]，速率限制保留。另报实际起点差异；不可计入 VLA 成功率。')
    paragraph('版本、运行故障及修复\n'
              '此前控制台曾使用 test data，正式评估全部改为训练原文。历史日志不构成提示词的闭环因果对照。\n'
              'v1：默认位单轮 pilot 完整 30 s，接触但未抬起；独立物理搜索保留。\n'
              'v2：7 个诊断尝试，6 个完整任务窗口，完整窗口中接触 3/6、抬起 0/6。t03 在 1500 帧之后的清理阶段出现 -0.003234 rad 限位反馈错误，不能算任务中断；t05 在 500 帧/约 10 s 因 -0.003360 rad 中断，不纳入完整 30 s 分母。另保留启动时 TIME_WAIT 被误报端口占用的日志。\n'
              '修复 1：端口检查使用 SO_REUSEADDR，仍拒绝活跃监听，避免把已关闭连接的 TIME_WAIT 当成占用。\n'
              '修复 2：仅仿真反馈允许有限、≤0.01 rad 的软限位残差投影到合法范围，原始状态与次数保留；真机限位和动作限位不变，>0.01 rad 仍报错。guard_replay_control.json 对旧错误做确定性复核。v3 最大实际投影仅 0.005435 rad。\n'
              '修复 3：scene_start 被动手指耦合初始化原先覆盖了 10 个主动关节值，改为按耦合方向求被动关节，保留全部 41 个 demo 驱动关节。v3 前完成并回归测试；这不等于运行时映射曾经错序。\n'
              'v3：冻结同一源码/模型/场景快照，27 轮哈希全部一致；完整任务窗口 27，运行故障 0。v2→v3 同时含两项修复，不用组间差异证明某一项单独改善成功率。\n'
              '额外诊断中，最初 t16 重放对照因旧 trace 的 NumPy 标量被写成数字字符串、读者未转 float，在第一帧日志计算处失败。修复读者后以 *_fixed 重跑，原始失败保留，不计入正式结果。\n'
              '验证：50 个相关测试通过；git diff --check 通过。测试需 PYTEST_DISABLE_PLUGIN_AUTOLOAD=1，避免系统 ROS 插件误加载缺失的 lark；未为本任务改动系统 ROS。')
    paragraph('是否开始 RL：建议分两步，先修正评估和视觉对齐，再做小范围残差 RL 试验。\n'
              '不建议根据 0/27 就直接大规模端到端训练。当前已有短暂抓起，物理夹持也可实现；瓶颈包含空间对齐、闭合时机/保持、桌沿路径和阶段恢复。运行链路在正式组已稳定，下一优先级是起点验收、相机内外参、手安装/指尖坐标、物体碰撞与质量摩擦标定，以及覆盖失败位姿的纠正示范。\n'
              '先做：固定实际站姿容差（建议 root 平面误差 <5 mm、朝向 <0.5°、掌位置 <1 cm，需验证能稳定达成），用真实相机和已知标定板估计外参；在多个已知姿态比较手与葡萄投影。对偏移目标、桌沿接近和滑落恢复补示范，清洗 50 条中异常帧后继续监督微调，再用独立重复清单复测。这里的容差是下一阶段建议，不是本轮已实现条件。\n'
              '若确认接 RL：第一阶段冻结视觉语言骨干、SONIC 编解码器和站立控制；优先仅训练有界的右手 native6 握持残差，处理 t26 类型保持/滑落，并限制力量/关节/速度。第二阶段再扩展右臂调整。当前 VLA 是 whole-body token64，不能直接把 ΔXYZ 加进 token；IK→SONIC 桥目前失败，需先验证，或研究受限 token 残差并约束全身姿态，不能假设天然只影响右手。\n'
              '奖励按阶段推进：接近可抓区域 → 对向指接触 → 无桌/身体支撑下最低点离桌 5 cm 且保持 1 秒 → 平稳放置并松手 → 返回；成功一次即终止。每一阶段只给一次奖励，不累积重复空抓；滑落、推飞、撞桌/屏风、关节越界、机身漂移/失衡和高速度处罚。不要单用物体原点 z、接触次数、视频外观或“葡萄在手附近”作为成功。奖励/判据冻结后再评估，防止 t01 式翻转刷分、桌面托举和球弹起。\n'
              '使用 50 demos：28 perfect、22 usable 是原元数据标签，并非本次逐段重新验证。共有 73184 帧，127 个 hand_gateway_unhealthy 帧、16 个命令未发送帧，先检查并剔除/切段，保留恢复轨迹。用离线数据暖启动和混合回放约束在线学习，避免早期探索破坏已学行为。原 50 条已用于训练，不能再宣称为未见测试集，应新增独立真机/仿真测试集。\n'
              '随机化从实测范围开始：位置/朝向、站姿微差、相机外参/光照、葡萄质量/摩擦/柔性近似、手 PD/延迟/噪声。先小范围，再扩展，不要用任意大随机化掩盖标定错误；训练集与测试位置/种子分开，保留本 27 点作为回归清单，并加入未见位置。\n'
              '迁移到真机仍需验证：同相机曝光/投影、关节零位/指尖/重力映射、命令延迟与速率、握力和软接触。先无物体低速轨迹、再在原有安全保护下做有监督抓持与恢复；仿真刚体葡萄无法证明真机不滑落或不损伤。仿真分数提高本身不等于 sim-to-real 成功。\n'
              '参考：RLPD 支持结合离线数据与在线 RL 的思路；HIL-SERL 展示示范、奖励与人工纠正的闭环；PLD 展示残差探索失败并蒸馏为监督数据的路线。这些工作不能替代本 G1 的接口和迁移验证。\n'
              'https://proceedings.mlr.press/v202/ball23a.html\nhttps://hil-serl.github.io/\nhttps://arxiv.org/abs/2511.00091\n'
              '按用户要求，本次没有启动 RL。')
    paragraph('证据完整性\n'
              '54 段正式双视角视频全部完整解码；物理状态均为有限值，MuJoCo warning=0，推理区间支撑启用样本=0，trace 写入错误=0。所有模型输入图像/状态、输出 chunk、逐帧 token 与手命令、qpos/qvel/ctrl、接触位置/法线/力均保留。\n'
              '每轮目录包含 ego.mp4、external.mp4、video_frames.jsonl、physics.npz、policy_trace/、vla.log、controller.log、attempt.json、metrics.json、diagnosis.json、review.jpg。video_frames.jsonl 将视频帧精确对应到物理 monotonic_ns，录像含约 38 s 启动过程，勿把 task 秒直接当 video 秒。\n'
              '查看 integrity_audit.json、results.csv、analysis.json、extended_review.json。历史版本和对照都保留，未覆盖失败记录。每轮复核双视角关键帧与事件/状态/接触，重点 t26 加密取帧；不声称人工逐帧观看了所有录像。')
    commands="""cd /home/cici/projects/GrootReproucing/newbranch/GR00T-WholeBodyControl
# 条件：独立 GR00T 服务已在 127.0.0.1:5550 加载 checkpoint-11200-grape；启动原命令见 server_audit.json。
# 不应同时运行其他 G1 仿真/控制器；脚本会检查端口和 G1 进程，不会替你关闭他人任务。
# 新建目录，prepare 会拒绝覆盖已有目录：
MUJOCO_GL=egl OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 .venv_sim/bin/python -m gear_sonic.scripts.evaluate_grape_vla outputs/grape_vla_eval/reproduce_01 --prepare
MUJOCO_GL=egl OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 .venv_sim/bin/python -u -m gear_sonic.scripts.evaluate_grape_vla outputs/grape_vla_eval/reproduce_01 --all
OPENBLAS_NUM_THREADS=1 .venv_sim/bin/python -m gear_sonic.scripts.analyze_grape_vla outputs/grape_vla_eval/reproduce_01
# 只复核已保存证据（不连接机器人/模型，不重跑推理）：
OPENBLAS_NUM_THREADS=1 .venv_sim/bin/python -m gear_sonic.scripts.analyze_grape_vla outputs/grape_vla_eval/20261116_v3
.venv_sim/bin/python -m gear_sonic.scripts.report_grape_vla outputs/grape_vla_eval/20261116_v3
# 相关回归测试：
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 OPENBLAS_NUM_THREADS=1 .venv_sim/bin/python -m pytest gear_sonic/tests/test_grape_evaluation.py gear_sonic/tests/test_grape_scene.py gear_sonic/tests/test_sim_support.py gear_sonic/tests/test_vla.py -q
# 小规模对照的完整参数见 ../20261116_controls/protocol.json 和 followup_protocol.json。
# v3 当时源码和完整场景已存 source_snapshot/、scene.mjb；现工作树另增加了默认关闭的对照入口。
# 服务端随机数未完全受控：复现流程和统计方法，不保证逐位相同轨迹。"""
    paragraph('复现命令\n'+commands)
    appendix=[];table=[]
    tags={'fingers_close_away_from_grape':'抓空/偏离','repeated_closure_without_valid_lift':'重复无效闭合',
          'hand_table_contact':'手桌接触','no_finger_closing_target_above_0.45_rad':'无明显闭合目标',
          'brief_grasp_lift_below_one_second':'短暂抓起后滑落','object_displaced_without_qualifying_lift':'物体移位'}
    for row in rows:
        name=row['trial'];tr=trial[name];d=diagnoses[name];events=d['closures'];labels='；'.join(tags.get(e['type'],e['type']) for e in d['confirmed']) or '接触但未形成合格抓持'
        event='；'.join(f"{e['task_s']:.2f}s / video {e['video_s']:.2f}s / 间隙 {e['nearest_finger_grape_distance_m']*100:.2f}cm" for e in events) or '无 >0.45 rad 闭合事件'
        text=f"{name} x/y={tr['xy_m']}, yaw={tr['yaw_deg']}° | 接触={row['touch']} | 抬起/放回/返回/完整=0 | {labels} | {event}"
        appendix.append(text)
        rel=Path('trials')/name/'attempt_01'
        links=' · '.join(f'<a href="{rel}/{file}">{label}</a>' for file,label in [('ego.mp4','第一视角'),('external.mp4','外部'),('review.jpg','关键帧'),('diagnosis.json','诊断'),('attempt.json','实际初始状态')])
        table.append('<tr><td>'+name+('</td><td>默认基线 ' if tr['baseline'] else '</td><td>')+html.escape(str(tr['xy_m'])+f" / {tr['yaw_deg']}°")+'</td><td>'+('接触' if row['touch'] else '未接触')+'</td><td>'+html.escape(labels)+'</td><td>'+html.escape(event)+'</td><td>'+links+'</td></tr>')
    control_lines=[];control_table=[]
    for p in sorted((controls/'trials').glob('*/*/metrics.json')):
        m=read(p);label=p.parent.name;attempt=read(p.parent/'attempt.json');rel=Path('..')/controls.name/'trials'/m['trial']/label
        line=f"{m['trial']} / {label}: 任务窗口完整={m.get('task_window_complete')}, 帧={m.get('frames_sent')}, 接触={m['touch']}, 抬起={m['lift']}, 完整任务={m['full']}, 错误={m.get('runtime_error')}, 取消机器人/桌碰撞={attempt.get('robot_table_contact_disabled')}"
        control_lines.append(line);control_table.append('<tr><td>'+html.escape(label)+'</td><td>'+html.escape(line)+'</td><td><a href="'+str(rel/'external.mp4')+'">录像</a> · <a href="'+str(rel/'attempt.json')+'">完整记录</a></td></tr>')
    paragraph('对照结果（全部排除在 27 轮分母外）\n'+'\n'.join(control_lines))
    if (controls/'grip_hold_control.json').exists():paragraph('握持保持对照定量结果\n'+json.dumps(read(controls/'grip_hold_control.json'),indent=2,ensure_ascii=False))
    text='\n\n'.join(chunks)+'\n\n逐轮附表\n'+'\n'.join(appendix)+'\n'
    (base/'report_zh.txt').write_text(text)
    styles='body{max-width:1300px;margin:40px auto;padding:0 24px;font:16px/1.8 system-ui;color:#162532;background:#f7f8fa}section{white-space:pre-wrap;background:white;padding:24px;margin:16px 0;border:1px solid #dde3e8;border-radius:10px}table{border-collapse:collapse;width:100%;background:white}td,th{border:1px solid #d6dde5;padding:10px;text-align:left;vertical-align:top}a{color:#075ea8}video{max-width:100%;background:#000}h1{font-size:28px}'
    intro='<h1>葡萄 VLA 仿真实测与 RL 建议</h1><p>分支 experiment/sim-real-rl · 正式组 27 轮 · '+ '<a href="results.csv">逐轮 CSV</a> · <a href="report_zh.txt">纯文本报告</a> · <a href="integrity_audit.json">完整性核查</a></p>'
    video='<p>t26：确实抓起，但不足 1 秒后滑落；此片段不计为成功。</p><video controls preload="metadata" src="t26_brief_grasp_then_slip.mp4"></video>'
    video+='<p><a href="../20261116_v2/camera_audit_corrected/comparison.jpg">真实/仿真同关节姿态对比（修正后的版本）</a> · <a href="../20261116_v1/physics_control_02/external.mp4">有机身支撑的物理抓持正对照</a></p>'
    page='<!doctype html><html lang="zh-CN"><meta charset="utf-8"><title>葡萄 VLA 评估</title><style>'+styles+'</style><body>'+intro+video
    page+=''.join('<section>'+html.escape(s)+'</section>' for s in chunks)
    page+='<h2>27 轮逐轮证据</h2><table><tr><th>编号</th><th>位置 / 朝向</th><th>接触</th><th>确认现象</th><th>闭合证据</th><th>录像/日志</th></tr>'+''.join(table)+'</table>'
    page+='<h2>独立诊断对照，非 VLA 成功率</h2><table>'+''.join(control_table)+'</table></body></html>'
    (base/'report_zh.html').write_text(page)
    summary={'formal_trials':27,'touch':sum(r['touch'] for r in rows),'lift':sum(r['lift'] for r in rows),
             'replace':sum(r['replace'] for r in rows),'return':sum(r['return'] for r in rows),'full':sum(r['full'] for r in rows),
             'brief_physical_grasp_below_one_second':1,'runtime_faults':sum(bool(r['runtime_error']) for r in rows),
             'failure_counts_overlapping':dict(counts),'report':str(base/'report_zh.html'),'RL_training_started':False,
             'major_limitations':['actual settled root XY differs across trials','one rollout per configuration','uncontrolled policy GPU RNG','estimated camera/object geometry/physics','training-set probes are not held-out success']}
    (base/'summary.json').write_text(json.dumps(summary,indent=2,ensure_ascii=False)+'\n')
    print(json.dumps(summary,ensure_ascii=False))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('directory',type=Path)
    build(p.parse_args().directory.resolve())
