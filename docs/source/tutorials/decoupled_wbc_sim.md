# 1.5 解耦控制：Balance / Walk 与双臂

使用原版 `decoupled_wbc` 的 Balance / Walk ONNX 控制腿和腰（15 关节），
原版上身插值控制双臂（14 关节）。启动时速度为零，选择 Balance；
速度指令的模长达到 0.05 时，原版自动选择 Walk。手指走现有 Inspire 独立接口。
这一阶段尚未接入 SpaceMouse、PICO IK 或 VLA。

## 首次准备

从项目根目录执行（已有仿真环境）：

```bash
uv pip install --python .venv_sim/bin/python onnxruntime gymnasium
git lfs pull origin --include='decoupled_wbc/sim2mujoco/resources/robots/g1/policy/GR00T-WholeBodyControl-*.onnx' --exclude=''
git lfs pull origin --include='external_dependencies/unitree_sdk2_python/unitree_sdk2py/utils/lib/crc_*.so' --exclude=''
.venv_sim/bin/python -m gear_sonic.scripts.run_decoupled_wbc --check
```

新增依赖也已列入 `gear_sonic[sim]`。适配入口不需要 ROS，使用现有仿真环境。

## 网页运行

1. 在 **01 身体控制** 后选择 **1.5 解耦控制**，选择 Inspire 和默认场景，保留仿真窗口。
2. 依次执行检查、仿真。看到 MuJoCo 窗口后，点击「确认仿真已显示」。
3. 启动解耦身体与双臂控制。看到 `DECOUPLED_READY`，点击「启动 / 恢复策略 ]」。
4. 看到 `DECOUPLED_ACTIVE`，在 MuJoCo 窗口按 **9**，等待约 2 秒释放支撑。
5. 确认站稳后，在分组面板测试行走、身高、躯干姿态和双臂。可点击「启用键盘控制」，Esc 停用键盘输入。
6. 手指到 **手指控制** 页操作，关闭「同时启动身体」，复用同一个仿真场景。

停止时先结束独立手指任务，再停止身体控制器，最后停止仿真。SONIC 和解耦控制占用同一个身体资源，不能同时启动。
无窗口模式不能手动按 9 释放支撑；第一次验证请保留窗口。

## 真机运行

选择 **1.5 解耦控制 → 真机**，点击「启动 G1 解耦身体与双臂控制」。
与 01 相同，通过已保存的 SSH 主机、用户、端口连接 G1，在同一个身体目录启动；
页面没有额外部署步骤或连接设置。保持吊架支撑，看到 `DECOUPLED_READY` 后按 `]`，
等待 3 秒过渡并确认站稳，再使用同一组身体和双臂按键。
真机没有 MuJoCo 的 `9` 键。正常停步用 `Z`，保持 Balance；小写 `o` 会关闭主动平衡。
手指仍在原页面独立操作，关闭「同时启动身体」。

启动时只等待状态，按 `]` 才通过 Unitree MotionSwitcher 释放原运动服务并接管。
29 个身体电机的模式码使用实际反馈；反馈超时、输入关闭、SSH 的 SIGHUP 或正常退出时，
已接管的控制器发送 `Kp=0, Kd=8` 阻尼指令后退出。尚未接管时退出不发送指令。
本控制器不恢复厂商运动服务；后续按既有机器操作流程恢复。
01 与 1.5 共用 `g1:body` 资源，避免同时控制身体。

实现位置：G1 身体目录中的 `run_decoupled_body.sh`，运行文件位于其 `decoupled/` 子目录。
维护工具 `gear_sonic/scripts/prepare_decoupled_wbc.py` 可生成独立运行包并复用 01 的 SSH 选项同步；
它不在操作页面中，也不启动身体控制。`--build-only` 仅生成本地压缩包。
`gear_sonic_deploy/decoupled/setup.sh` 管理独立 Python 环境和 CycloneDDS 库，
`run_body.sh` 仅增加与 1.5 共用的 `.body_control.lock`，避免独立 SSH 终端同时启动两套身体控制。
SONIC 二进制、权重和手桥接环境保持原样；只读 `--check` 不占用身体锁。

## 命令行

终端 A：

```bash
.venv_sim/bin/python -m gear_sonic.scripts.run_sim_loop --hand inspire --interface sim
```

终端 B：

```bash
.venv_sim/bin/python -m gear_sonic.scripts.run_decoupled_wbc --hand inspire
```

终端 B 和网页键盘控制使用同一组按键：

| 按键 | 原版身体控制行为 |
|---|---|
| `]` | 启动 / 恢复下身策略 |
| 小写 `o` | 暂停下身策略，腿腰目标跟随实测关节位置；双臂仍继续控制 |
| `w` / `s` | 前向速度每次 +0.2 / −0.2 m/s |
| `a` / `d` | 横向速度每次 +0.2 / −0.2 m/s |
| `q` / `e` | 转向速度每次 +0.2 / −0.2 rad/s |
| `z` | 三个速度归零，恢复 Balance；身高和躯干角度保留 |
| `1` / `2` | 身高每次 +0.1 / −0.1 m |
| `3` / `4` | 躯干 Roll 每次 −10° / +10° |
| `5` / `6` | 躯干 Pitch 每次 −10° / +10° |
| `7` / `8` | 躯干 Yaw 每次 −10° / +10° |
| `n` / `m` | 原版步频参数 −0.1 / +0.1；**当前 ONNX 没有使用该参数，实际步频不变** |
| 大写 `O` 或反引号 | 退出当前控制进程 |

速度按键会累加，松开按键不会自动停步，按 `z` 停步。网页会显示实际发送的
速度、身高、RPY 指令和策略状态。网页禁用长按自动连发，每次按下只调整一次。
`o` 和 `O` 含义不同。暂停下身策略并不保持自主平衡，仿真中需先重新挂上支撑。

新增的便利按键：`h` 将速度、身高、躯干角度和步频参数恢复原版默认值，
保留双臂目标与策略开关；`l` / `r` / `b` 分别测试左臂、右臂、双臂，`0` 恢复双臂。
测试目标相对按 `]` 时记录的姿态：肩俯仰 −0.8 rad（约 46°）、肘 +0.6 rad（约 34°），
约 2 秒插值，并按当前机器人模型的关节范围裁剪。重复点击不累加。
`l` / `r` 会将另一臂恢复到启动姿态；`b` 同时抬起两臂。双臂动作可与行走组合。

这些是原版解耦控制器的能力；01 的 SONIC 跑跳、拳击等动作库属于另一个控制器。

入口默认仿真回环网卡；真机启动器与 01 一样自动选择 G1 的 `192.168.123.x` 内网接口。
只发布身体 `rt/lowcmd`，不创建 Dex3 或 Inspire 手控制器。
运行中手指命令由独立进程发送。

## 本次改动范围

- `gear_sonic/scripts/run_decoupled_wbc.py`：仿真 DDS 接入、身体观测映射、按键与双臂测试。复用原版策略及身体命令发送器。
- `gear_sonic/utils/console/catalog.py`：新增 1.5 功能、检查及启动步骤；沿用身体资源互斥。
- `gear_sonic/utils/console/runner.py`：解析并保留解耦控制器的指令和策略状态，供网页显示。
- `gear_sonic/utils/console/static/app.js`：导航编号、解耦控制按钮与操作提示。
- `gear_sonic/utils/console/static/settings.js`：解耦控制的设备、场景设置。
- `gear_sonic/utils/console/static/ja.js`：新增界面文字的日语翻译。
- `gear_sonic/pyproject.toml`：仿真依赖增加 `onnxruntime`、`gymnasium`。
- `gear_sonic/tests/test_decoupled_wbc.py`：仿真入口约束和真实 ONNX / MuJoCo 自由站立、双臂运动回归测试。
- `gear_sonic/tests/console_decoupled_browser.mjs`：网页分组控制、键盘映射、大小写区分和状态显示验证，不发送真实控制指令。
- `gear_sonic/tests/test_console.py`：现有导航列表断言增加 `decoupled`。
- `gear_sonic/tests/console_browser.mjs`：导航数量更新为当前 9 个可见功能，回归检查原有 SONIC 面板。
- 本文档：运行方法与改动清单。

`decoupled_wbc/` 下的控制算法、IK、观测拼接、ONNX 模型内容均未修改。
两个 ONNX 文件从 Git LFS 指针恢复为仓库对应的原始权重。
Unitree SDK 的 CRC 动态库也从 LFS 恢复，用于原版身体指令的校验。
现有 SONIC 与 Inspire 手控制代码保持不变。

真机接入这一轮另增加 / 修改：

- `gear_sonic/scripts/run_decoupled_wbc.py`：真机 DDS、状态校验、实际电机模式码、按键接管、3 秒过渡及退出阻尼。沿用原 YAML 的非负增益，避开旧真机分支把腰俯仰 `Kd=5` 减成 `-5` 的行为。
- `gear_sonic/scripts/prepare_decoupled_wbc.py`：独立运行包与内部同步工具。
- `gear_sonic_deploy/run_decoupled_body.sh`：G1 启动器，沿用 01 的内网识别；运行锁与 SONIC 进程检查。
- `gear_sonic_deploy/decoupled/setup.sh`、`requirements.txt`：独立运行环境。
- `gear_sonic/utils/console/catalog.py`：1.5 真机模式，单步 SSH 启动，连接参数与 01 共用。
- `gear_sonic/utils/console/static/app.js`、`settings.js`、`ja.js`：真机操作提示、3 秒过渡状态和按键限制；没有额外配置表单。
- `gear_sonic/tests/test_decoupled_wbc.py`、`test_decoupled_real.py`、`console_decoupled_browser.mjs`：共享连接、单步启动、无控制检查、接管失败 / 超时 / SSH 退出及网页回归。
- 本文档。

`decoupled_wbc/` 原算法保持不变。

### G1 实际安装的改动

所有机器人端文件写入限定在 `/home/unitree/inspire_hand_bridge/`：

- 新增 `sonic/run_decoupled_body.sh`，运行原版解耦策略，自动选择与 01 相同的内网接口。
- 新增 `sonic/decoupled/`，包含代码、模型、独立 `.venv`、`.cyclonedds`、离线 `downloads/`、编译目录、`.cache/` 和 `.tmp/`。
- `sonic/run_body.sh` 仅增加共用进程锁；原文件备份在 `sonic/decoupled/backups/20261126_220633/run_body.sh`。
- `sonic/.body_control.lock` 供 01 / 1.5 互斥，`sonic/.decoupled_body.lock` 供解耦程序与安装互斥。
- 现有手桥接、相机、`instruction.txt` 和系统安装位置不修改。

电脑端对应改动：`gear_sonic_deploy/run_body.sh`、`run_decoupled_body.sh`、
`decoupled/setup.sh`、`gear_sonic/tests/test_g1_body_launcher.py` 与本文档。
离线依赖由电脑下载 ARM 包，再传至 `sonic/decoupled/downloads/`，无需修改 G1 网络设置。

## 验证

第一版默认 Inspire 场景中，50 Hz 原版策略配合 200 Hz MuJoCo，运行 30 秒：
释放支撑后骨盆最低高度 0.7448 m、最大倾斜 1.32°，包含左右臂测试和复位。
另通过实际 DDS 进程与独立 Inspire gateway 联调双臂及手指动作。
结果位于 `outputs/decoupled_wbc_validation/`。这些结果只覆盖当前模型与默认场景。

完整按键版另验证了 60 秒前后行走、左右侧移、左右转向、停步及行走中抬起双臂，
没有跌倒或触发仿真重置；单独验证了 70 秒身高与躯干姿态指令。
身高指令 0.64 m 时实测约 0.620 m、0.84 m 时约 0.772 m；
身高和 RPY 是原版策略的输入目标，实测姿态不保证精确等于指令。
此次身高与姿态测试最大骨盆倾斜约 3.07°，数据见 `body_modes.json`。

回归检查：

```bash
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 .venv_sim/bin/python -m pytest \
  gear_sonic/tests/test_decoupled_wbc.py gear_sonic/tests/test_console.py -q
```

禁用 pytest 插件自动加载是为了避开本机 ROS Jazzy 的 Python 3.12 插件，
仿真环境使用 Python 3.10；控制入口本身不依赖 ROS。

真机分支在隔离 DDS domain 97 的 MuJoCo 中验证了接管过渡、身体按键与退出；
MotionSwitcher 使用替身，DDS 与策略实际运行，未连接物理机器人。
故障处理测试使用模拟反馈，运行包另在项目外的独立目录验证 Inspire / Dex3 模型加载。
2026-11-26 已在 G1 完成安装和只读验证：

- 原版 Balance / Walk ONNX、Inspire 机器人模型和 ARM CRC 库加载成功。
- 从 `enP8p1s0` 收到实际 `rt/lowstate`，包含 29 个身体关节与 IMU，`mode_machine=5`。
- 使用网页同款 SSH / PTY 启动命令，收到 `DECOUPLED_READY` 和未接管状态，再仅发送 `O` 正常退出；没有发送 `]` 或身体动作。
- 1.5 等待接管期间，01 启动器被共用锁拒绝；反向占锁检查也通过。
- 618 个部署文件的 SHA256 校验通过；对原有文件的检查中，仅 `sonic/run_body.sh` 有变化，其余 126 个记录文件保持一致。
- 本地 93 项测试通过，包含两个启动器的双向互斥。

实际站立、行走、抬臂尚未在物理 G1 上执行。当前可从网页启动并等待现场操作者接管。
完整安装日志、备份记录和验证结果位于 `outputs/decoupled_wbc_validation/g1_install/`。
