# 自定义仿真场景

默认放在项目的 `scenes/设备名/场景名/scene.xml`。`scenes` 是相对项目根目录的路径；不是相对浏览器、终端当前位置或设备包。

在网页「公共配置 → 本地电脑 → 仿真场景目录」查看或修改目录：默认填 `scenes`，也可以填绝对路径（如 `/absolute/path/to/project/scenes`）。页面显示解析后的实际位置。目录供所有仿真功能共用，更换目录不会搬动已有文件，XML 的资源引用需要有效。

在身体控制、手指控制、PICO 或采集等功能中选择仿真，再选择末端执行器和场景；侧栏不再单列场景入口。下拉框按当前设备的文件夹扫描场景。新增文件夹后重新进入功能页，列表会自动更新。

```text
scenes/
├── inspire/table_box/scene.xml       # G1 + Inspire、桌子、可移动方块
├── inspire/grape_grasp/scene.xml     # 50 条 demo + 侧面图估计的桌子、葡萄与屏风
├── inspire/basket_chair/             # 迁入旧椅子、网篮、屏风场景
│   ├── scene.xml
│   ├── assets/                      # 原网格与贴图
│   └── SOURCES.md                   # 原尺寸、物理参数及来源
└── dex3/table_box/scene.xml          # G1 + Dex3、桌子、可移动方块
```

创建自己的 Inspire 场景，在项目目录执行：

```bash
cp -r scenes/inspire/table_box scenes/inspire/my_scene
nano scenes/inspire/my_scene/scene.xml
```

在 `worldbody` 中修改桌子和方块的 `pos`、`size`、`rgba`，也可以增加物体。MuJoCo 的 `size` 对方盒表示三个方向的半长，单位为米。场景专用资源也放在自己的场景文件夹。

保留示例的 `include` 和 `compiler meshdir`：它们复用设备包的机器人模型及网格，不需要复制模型。场景列表只扫描文件，不预先编译或比较机器人结构。点击执行后由 MuJoCo 正常加载；失败时在运行终端显示错误，换一个场景即可。现有控制程序仍需场景包含对应机器人的关节、执行器和传感器。

Inspire 和 Dex3 分别记住场景选择。身体、手指、遥操、采集和回放的仿真入口都会使用该选择；真机不使用它。选「设备默认场景」恢复原模型。切换选择只影响下次启动，已有仿真需要先停止再启动。

命令行也可指定：

```bash
.venv_sim/bin/python -m gear_sonic.scripts.run_sim_loop --interface sim --hand inspire --scene scenes/inspire/my_scene/scene.xml
```

删除自建场景前先停止使用它的任务，再切回默认场景、删除自己的场景文件夹；设备包和历史数据不受影响。

原椅子网篮场景：网页选择 Inspire → `basket_chair`。其项目相对路径为 `scenes/inspire/basket_chair/scene.xml`。机器人、手驱动和控制方式继续使用设备包及现有入口。

葡萄抓取场景：网页选择 Inspire → `grape_grasp`。尺寸、位置、估计依据与启动方式见 [grape_grasp/README.md](inspire/grape_grasp/README.md)，参数集中在该目录的 `parameters.json`。

自定义场景可声明名为 `scene_start` 的 MuJoCo 关键帧，身体仿真会在启动和重置时自动应用。显式 `--initial-keyframe` 优先；未声明 `scene_start` 的场景沿用原来的默认姿态。葡萄场景使用这个入口让双手收回，避开初始化到站立时扫过桌面的路径。

仿真启动支撑使用场景初始身体位置与朝向，G1 不再被默认拉到骨盆 1 m 的悬空位置。先启动身体控制，按页面流程进入站立并观察姿态稳定，再点击 **MuJoCo 窗口**按 `9` 一次。约 2 秒内先撤去竖直支撑，让双脚承重，再撤去水平和姿态支撑。终端出现“仿真支撑已完全释放”后再次确认站稳，再开始抓取、录制或回放。网页身体终端的“减速 9”是另一个功能。

未收到腿部位置/力矩控制时按 `9` 会保留支撑，不再直接放倒未受控的机器人。这只检查电机命令，不代替对 SONIC 站立模式和姿态的确认。释放中或释放后再按 `9`，会在当前位置恢复支撑；仿真重置会恢复场景初始站位与支撑。`7`/`8` 仍可手动降低/升高支撑，正常桌面抓取启动不需要先升高。

完全释放后，机器人由身体控制器自由平衡，允许控制器所需的小幅调整；这不是世界坐标下的固定站位约束。修改支撑代码后，需要停止并重新启动已有仿真才会生效。

Scene 建模的代码、页面、项目数据位置和 RialTo → G1 MuJoCo 操作统一见 [建模入口](../gear_sonic/scene_modeling/README.md)。导出通过实际仿真环境校验后写入 `scenes/inspire/<名称>/`，在上述仿真场景选择器中使用。
