# LocoMan

[English](./locoman.md) | 简体中文

Benchmark：`locoman`。[LocoMan](https://github.com/zhutengjie/LocoMan)
（[论文](https://arxiv.org/abs/2612.01678)、[主页](https://zhutengjie.github.io/LocoMan_page/)，
数据在 Hugging Face `Zhutengjie/LocoMan`）已发布的 36 个评测任务：Unitree G1 带两只 Dex3 手，
在 MuJoCo 场景里做全身移动操作。冻结的 SONIC v1.1 decoder 每个 50 Hz 控制步把一个 64 维 motion token
转成身体关节目标；每只手按二值指令开合。协议按 LocoMan 的同步 MuJoCo 评测器，commit `1ccfdde`
（GR00T N1.7 入口 `eval/sync_eval_mujoco_gr00t/run.py` 和共用的 `eval/sync_eval_mujoco/`）。
driver 直接 import 这个评测器的物理、控制器、相机和成功判定，不重写。LocoMan 仓库没有写明许可；
它的代码从你自己的检出里使用，hiBench 不再分发。

- [协议](#协议)
- [接口](#接口)
- [选项](#选项)
- [环境](#环境)
- [冒烟运行](#冒烟运行)
- [LocoMan 和 LocoManiLab](#locoman-和-locomanilab)
- [状态](#状态)

## 协议

- **任务：** 36 个，六类各 6 个（Upper-Body-Manipulation、Lower-Body-Control、Long-Horizon-Execution、
  Bimanual-Coordination、Whole-Body-Coordination、Postural-Adaptation），用每个任务标注的指令。
  论文有 121 个任务，目前只发布了这 36 个，而且只有 MuJoCo 部分。汇总按 `category` 分组。
- **试次：** 每个任务 20 次，第 `k` 次用固定场景 `scene_<k>`。仿真里没有随机性，场景 XML 决定整个 episode。
  重置种子是 GR00T 的每场景模型种子 `42 + (task_index*100 + k)*100000`（`task_index` 来自上游
  `task_ids.py`），driver 把它映射回场景；策略可以像上游 GR00T 服务那样用它给自己的采样定种子。
- **初始：** 数据集站姿（`standing_pose.json` 里标定的站立姿态，保留场景里的位置和朝向），
  按任务的 `camera.json` 设置头部相机，再用 SONIC 站立 0.4 s（20 步）后给出第一次观测。任务计时从这之后开始。
- **步数预算：** 任务在 `eval_timeouts.json`（`sonic_1_1`）里的时限，10 到 48 s，
  换算成 50 Hz 控制步（500 到 2400 步）。
- **成功：** 每个控制步后调用任务的 checker（不要求保持时间，物体速度低于 0.05 m/s）；首次成功就结束。
- **失败：** checker 报失败，或者骨盆低于 0.4 m 或倾倒持续 0.5 s（`robot_fell`；
  checker 自己判摔倒的任务跳过这一项）。
- **指标 `progress`：** episode 结束时任务按顺序完成的子任务比例，取值 [0, 1]
  （上游的“原子进度”；成功记 1；越高越好）。

MuJoCo 出错（上游遇到 MuJoCo 的非法状态警告会抛错）或预热时摔倒，会把该 episode 判为失败结束；
上游把这种试次记为无效，不计入成功率。

## 接口

| | |
|---|---|
| 动作 | `MOTION_LATENT`：`latent` 是 64 维 SONIC token，由 SONIC v1.1 decoder（10 帧历史）解码成 29 个身体目标。超过 `|1.25|` 的值会被拒绝，这是上游的界限 |
| 手 | `gripper` `{"left": g, "right": g}`，取值 [0, 1]，0 为闭合。上游的手是二值的：`g <= 0.5` 时闭合；没给出的手保持张开。手指每 2 ms 最多向目标移动 0.25 rad |
| 辅助函数 | `to_command` 把 Action 转成上游的 `(token, hands)` |
| 保持 | `hold()` 把 SONIC 的站立 token（手按站姿）设为保持指令；`idle_step` 在保持指令下走一步，所以 `idle` 策略复现上游的 `--smoke-test` |
| `joint_pos`、`joint_vel` | 43 维：29 个身体关节，然后左手、右手（thumb 0-2、index 0-1、middle 0-1），`JOINTS` 顺序。模型要别的顺序（比如 GR00T 的 index-middle-thumb）自己重排 |
| `base_orientation` | 骨盆四元数 `[x, y, z, w]` |
| `base_angular_velocity` | 自由关节的角速度（骨盆坐标系） |
| `base_position` | 骨盆位置，世界坐标系（`base_frame="world"`） |
| `extra` | `projected_gravity`：骨盆坐标系下的重力方向，decoder 读的就是它 |
| 图像 | `head_camera_left`，672x376 RGB，来自标定过的头部相机，渲染时刻就是观测描述的状态 |
| 指令 | 任务标注的指令 |
| 控制 | 50 Hz；每步跑场景自己的物理子步（时间步 0.5 ms，已发布的场景每步 40 个）；`now()` 是仿真时间，含预热 |

上游模型每 5 步（GR00T）或 10 步（WB-WAM）推理一次，中间执行动作块；hiBench 的策略自己决定推理间隔。

## 选项

`hibench run locoman -o key=value`：

| 选项 | 默认 | 含义 |
|---|---|---|
| `trials` | 20 | 每个任务的场景数，从 `scene_00` 起 |
| `max_steps` | 每个任务自己的 | 所有任务统一的步数预算 |
| `root` | `$LOCOMAN_ROOT` | LocoMan 代码检出 |
| `assets` | `$LOCOMAN_ASSETS`，否则 `root` | 放 `data/`、`mujoco/`、`sonic/` 的目录 |
| `onnx_threads` | 1 | SONIC decoder 线程数（上游默认） |

## 环境

`locoman` extra 固定了评测客户端的依赖（`eval/requirements.txt`）：MuJoCo 3.2.0、NumPy 1.26.4、
onnxruntime 1.18.1。请用单独的 Python 3.11 环境；它不能和 `locomanilab`（MuJoCo 3.3.1、NumPy 2）共用。

```bash
git clone https://github.com/zhutengjie/LocoMan.git
git -C LocoMan checkout 1ccfdde
pip install <hiRobot>                       # 见 README 的 Quick start
pip install -e '<hiBench checkout>[locoman]'
hf download Zhutengjie/LocoMan --repo-type dataset --local-dir <assets> \
  --include 'data/eval_tasks_six_categories/*' --include 'mujoco/*' --include 'sonic/*'
```

资源约 3.9 GB：场景 94 MB，MuJoCo 模型 3.7 GB（3.4 万个文件），SONIC v1.1 导出 200 MB。
场景 XML 用相对路径引用模型，所以 `data/` 和 `mujoco/` 要放在同一目录下。不需要模型 checkpoint。
无显示器时用 `MUJOCO_GL=egl` 渲染。

## 冒烟运行

```bash
LOCOMAN_ROOT=/path/to/LocoMan LOCOMAN_ASSETS=/path/to/assets \
  hibench run locoman --policy idle --tasks 2 -o trials=1
```

任务 2 是 `Upper-Body-Manipulation/task3`（"Open the top drawer."，650 步），也是上游的默认任务。
`idle` 在 SONIC 的站立 token 下站着，和上游 `--smoke-test` 一样，不会成功。

## LocoMan 和 LocoManiLab

两个独立项目，都用 G1 和 SONIC v1.1 的 64 维 token：

| | `locoman` | `locomanilab` |
|---|---|---|
| 上游 | LocoMan（上海交大、港大等） | LocoManiLab（Gamma-Robot） |
| 仿真器 | 纯 MuJoCo 3.2.0，LocoMan 自己的场景和评测循环 | robosuite / RoboCasa，MuJoCo 3.3.1 |
| 任务 | 36 个，每个 20 个固定场景 | 234 个，每个是一个 `(env, scene)`，带种子扰动 |
| 控制器 | 只有 SONIC v1.1 | SONIC、HEFT 或 AMO |
| 手 | 二值开合 | 14 个手指位置目标 |
| 相机 | 672x376 标定头部相机 | 320x240 第一人称视角 |
| 分数 | 成功率，加按顺序的子任务 `progress` | 成功率，加 `genuine` |

## 状态

- 用假的上游做测试（`tests/test_locoman.py`）：任务表和时限、GR00T 种子公式及其反推、动作转换、
  重置 / 步进 / 判定循环，以及通过评测器的完整运行。
- 和上游对齐：在 `Upper-Body-Manipulation/task3` 的 `scene_00` 上，`idle` 策略和上游 `--smoke-test`
  在预热后以及 650 个控制步的每一步之后，MuJoCo 积分状态逐位相同，两边都在时限处结束。
  `idle` 跑这个任务的 20 个场景，每次都在 650 步时限处结束，没有成功，也没有报错。
- 还没有模型基线。LocoMan README 里的排行榜（GR00T N1.7、WB-WAM 等）需要把这些模型接到 hiBench，
  这里没有复现。
