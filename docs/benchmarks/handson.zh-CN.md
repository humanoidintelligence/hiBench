# HandsOn

[English](./handson.md) | 简体中文

评测集：`handson`。[HandsOn](https://github.com/TsinghuaC3I/HandsOn)：固定底座上的两条
ROKAE AR5 机械臂（各 7 个关节）和两只 Wuji Hand 1 灵巧手（各 20 个关节），运行在
Isaac Sim 5.1 / Isaac Lab v2.3.2 上。共 66 个任务：Core-50 和 Transfer-16。

> [!WARNING]
> **尚未在 Isaac Sim 中跑过。** 目前只用假后端测过。

## 协议

协议按 HandsOn 冻结的排行榜协议 `handson-eval-v1`（HandsOn `c2d39af`：
`leaderboard/README.md`、`handson/handson/evaluation/leaderboard.py` 和 `native.py`）
以及 HandsOn 论文（arXiv 2610.26765）。

- **任务：** 66 个。Core-50（`t01`..`t50`）有示教数据。Transfer-16（`eval_*`）只用于
  评测：6 个组合任务、3 个可变形物体任务、7 个泛化任务。
- **试验次数：** `multi_task` 赛道每个 Core 任务 100 次、每个 Transfer 任务 50 次，
  共 5,800 次。`zero_shot` 赛道取每个任务的前 10 次（`-o trials=10`）。
- **种子：** 任务的第 `k` 次试验用 HandsOn 的公开种子
  `sha256(["handson-eval-v1", "public", task, k])`。种子决定任务设定、复位布局、
  相机扰动、目标和指令。hiBench 在全部 66 x 100 个种子上复现了 HandsOn 的
  `PUBLIC_UNIVERSE_SHA256`。
- **步数预算：** 每个任务取 `budgets.json` 里冻结的 3xP75 预算，30 Hz 下 222 到
  7,200 个控制步。它替换 env 原生的时间上限，与 HandsOn 的评测器一致。
- **结束：** 原生判定器报告 `info["succeed"]`，或 env terminate / truncate 时结束（`t11_line_up_blocks` 还会因 `c12_direct_hand_contact` 标志结束）。
- **得分：** Core-50 和 Transfer-16 各自的任务宏平均成功率。HandsOn 的 Overall 是
  `(50 x Core + 16 x Transfer) / 66`。汇总按 `suite`（`core` / `transfer`）和
  `category` 分组。

每个 HandsOn env 自己启动一个 Isaac Sim app，关闭这个 app 会结束进程。每个进程只跑一个
任务（`--tasks N`），再用 `hibench merge` 合并结果；同一进程跑第二个任务会报错。该任务的
各次试验复用同一个 app，驱动在解释器退出时关闭它。HandsOn 自己的评测器每次试验都起一个新
进程。本驱动在 `connect` 里构建 env 并同步步进，所有仿真器调用都在策略的线程上。

Kit 的 Vulkan 渲染器按物理 GPU 编号，不看 `CUDA_VISIBLE_DEVICES`。若未设置
`HANDSON_ISAACSIM_RENDERER_GPU`，驱动把它设为 `CUDA_VISIBLE_DEVICES` 里的第一块 GPU；
不设的话 Kit 找不到设备，会卡在错误对话框上。

### 与 HandsOn 评测器的差别

驱动步进的是 HandsOn 进程内的 EEF52 env
（`CONFIG_MAPPING[task]().get_environment(policy_mode=True, ...)`），它和
`python -m handson.evaluation` 用同一套 EEF52 编解码和原生成功判定器。那个评测器还做了
以下几件本驱动不做的事：

- 第一个动作之前，把场景稳定到录制原点（`task_contracts.initialize`）。
- 应用冻结的逐任务设定和求解器上限（`setting_runtime`）。
- 按种子从语言库绑定指令。本驱动显示每个任务的规范指令。
- 写出逐试验的回执和视频。

因此本驱动的分数不能作为排行榜提交。

## 接口

| | |
|---|---|
| 控制 | 30 Hz，世界坐标系下的绝对命令。不做增量、裁剪或缩放 |
| `CARTESIAN` | `ee_targets["right_hand"]` / `["left_hand"]`：手掌位姿 `[x, y, z, qx, qy, qz, qw]`（m），世界坐标系。`joint_target` 配 `joint_names` 设置 40 个手指关节（rad，`right_finger{1-5}_joint{1-4}`，然后是左手）；没给的手指保持测量值。机械臂关节由 HandsOn 自己的控制器求解 |
| 状态 | `ee_poses`：两只手掌的测量位姿。`joint_pos`：40 个手指关节。`extra["eef52_state"]`：HandsOn 原始的 52 维状态（右 26 再左 26；每侧是 xyz、旋转向量、20 个手指） |
| 图像 | `images["front"]`（854x480）、`["wrist_left"]` 和 `["wrist_right"]`（848x480）：HandsOn 的三个策略视角 |

## 选项

`hibench run handson -o key=value`：

| 选项 | 默认值 | 含义 |
|---|---|---|
| `split` | `all` | `all`（66）、`core`（50）或 `transfer`（16） |
| `trials` | core 100 / transfer 50 | 每个任务的试验次数，不超过计划数 |
| `max_steps` | 每个任务的 3xP75 | 步数预算 |
| `cameras` | `front,wrist_left,wrist_right` | 逗号分隔的视角 |
| `device` | `cuda:0` | Isaac Sim 设备 |

## 环境

`hibench setup` 不会建这个环境。按下面的步骤手动搭建，之后
`hibench setup handson --check --name <env>` 会报告缺什么（见[安装套件](README.zh-CN.md#安装套件)）。

Python 3.11，Isaac Sim 5.1.0.0 和 Isaac Lab v2.3.2，单独一个环境。pip 无法从 hiBench
解析这些依赖，所以没有 extra。环境这样搭：

1. 安装 torch 2.7.0（CUDA 12.8），并从 `https://pypi.nvidia.com` 安装
   `isaacsim[all,extscache]==5.1.0`。
2. 克隆 [Isaac Lab](https://github.com/isaac-sim/IsaacLab) 的 `v2.3.2`，运行
   `./isaaclab.sh --install none`。
3. 克隆 HandsOn 的 `c2d39af`，运行 `pip install -c
   requirements/simulator-constraints.txt -e ./handson`。机器人和场景资产随仓库提供。
4. 在同一环境中安装 hiRobot 和 hiBench。

下载量约为 13 GB 的 wheel，加上 6.5 GB 的 HandsOn 仓库。

## 冒烟测试

```bash
hibench run handson --policy idle --tasks 0 -o trials=1 -o max_steps=20
```

## 状态

- 有假后端测试（`tests/test_handson.py`）。
- 在一块 RTX 4090 上跑通真实仿真冒烟：t01、idle 策略、3 步预算，以 `max_steps` 结束。驱动每步都
  渲染三个路径追踪视图，约 2.9 s；物理约 30 ms。
- 还没有经 hiBench 跑出的模型基线。在 HandsOn 排行榜上（Core-50 / Transfer-16 任务宏平均
  成功率），最好的训练策略 OpenWAM 得 29.1% / 0.4%。最好的提示式智能体 GPT-6.2 Astra
  （`move_eef`）得 9.2% / 3.1%。

任务表、预算和公开种子来自 HandsOn（MIT License，Copyright (c) 2026 HandsOn
contributors）。
