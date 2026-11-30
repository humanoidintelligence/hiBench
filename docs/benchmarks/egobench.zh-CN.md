# EgoBench

[English](./egobench.md) | 简体中文

基准：`egobench`。即 [Ego Humanoid Manipulation Benchmark](https://github.com/quincy-u/Ego_Humanoid_Manipulation_Benchmark)：
一台带两只 Inspire 灵巧手的 Unitree H1 站在桌前，运行于 Isaac Lab 1.2 / Isaac Sim 4.2。

> [!WARNING]
> **尚未在 Isaac Sim 中运行过。** IK 路径、关节顺序和观测的键都未经验证；该套件只针对假后端测试过。

## 协议

评测协议沿用 EgoVLA 的评测（`human_plan/ego_bench_eval/`，EgoVLA `09645b9`）和 EgoVLA 论文
（arXiv 2507.12440，第 5 节）。

- **任务：** 12 个，7 个短时程、5 个长时程。
- **背景：** 5 个房间 x 5 张桌子。`seen` 为房间 1-3 配桌子 1（演示数据的背景），3 个起始姿态 x 每个重复 3 次：
  每个任务 27 次 rollout。`unseen` 为其余 22 个背景，3 个起始姿态 x 1：每个任务 66 次 rollout。
- **场景：** 物体摆放来自 EgoVLA 按任务打乱的 `randomize_idx` 列表（前 100 个用于训练）。起始姿态是固定演示
  的第一帧，在预算之外用 100 个预热 tick 到达。
- **步数预算：** 按任务设定，30 Hz 下 300 到 900 步（EgoVLA `TASK_MAX_HORIZON`）。
- **结束：** 环境一报告成功，episode 即结束。

一个 hiBench 任务是某个 EgoBench 任务在某个背景下的组合，因为场景的纹理在构建时就固定了。所以 `seen` 有 36 个
任务、每个 9 次试验，`unseen` 有 264 个任务、每个 3 次试验。每个任务带有 `task`、`room`、`table` 和 `horizon`
标签；汇总按 `task` 和 `horizon` 分组。Isaac Sim 每个进程只启动一个 app，在其中重建场景很脆弱，所以每个进程
只运行少量任务（`--tasks`），再用 `hibench merge` 合并结果。

## 接口

| | |
|---|---|
| 控制 | 30 Hz。腿和躯干保持在 0 |
| `CARTESIAN` | `ee_targets["left_hand"]` / `["right_hand"]`：`L_hand_base_link` / `R_hand_base_link` 在机器人基座坐标系中的位姿 `[x, y, z, qx, qy, qz, qw]`。手臂关节由差分 IK 求解（左 `dls`，右 `pinv`，与 EgoVLA 一致）；手部关节按名字随动作一起传递 |
| `POSITION` | 全部 38 个手臂和手部关节，按 embodiment 顺序 |
| 状态 | `ee_poses` 在基座坐标系中（即骨盆，在此场景中固定）；`base_position` / `base_orientation` 给出基座在环境坐标系中的位姿；`extra` 携带 EgoVLA 的 policy 在该坐标系中读取的内容（指尖、手腕位姿）；`subtasks` 为最新的子任务标志 |
| 图像 | `images["main"]` / `depth["main"]`：EgoVLA 使用的头部高度相机（1280x720，fx = fy = 488.67）。眼部和手腕相机需要显式开启 |

## 选项

`hibench run egobench -o key=value`：

| 选项 | 默认值 | 含义 |
|---|---|---|
| `split` | `seen` | `seen` 或 `unseen` |
| `trials` | 该划分的值（9 或 3） | 每个背景的 rollout 数，不超过该值 |
| `max_steps` | 各任务自己的 | 步数预算 |
| `cameras` | `main` | 逗号分隔：`main`、`left_eye`、`right_eye`、`left_wrist`、`right_wrist` |
| `device` | `cuda:0` | 仿真设备 |

## 环境

Python 3.10，配 Isaac Sim 4.2.0 和 Isaac Lab 1.2.0（更新的版本会改变物理），放在单独的环境中。pip 无法从
hiBench 解析这些依赖，所以没有 extra。

1. 安装 CUDA 11.8 版的 torch 2.4.0 / torchvision 0.19.0，然后从 `https://pypi.nvidia.com` 安装
   `isaacsim[all]==4.2.0.2` 和对应的 `isaacsim-extscache-*` 包。
2. 克隆 `v1.2.0` 的 [Isaac Lab](https://github.com/isaac-sim/IsaacLab)，对其 `omni.isaac.lab`、
   `omni.isaac.lab_assets` 和 `omni.isaac.lab_tasks` 扩展执行 `pip install -e`。把该基准的 `source/apps/*.kit`
   复制到 Isaac Lab 的 `source/apps/`。
3. 把该基准的资产（[EgoVLA/Assets](https://huggingface.co/datasets/EgoVLA/Assets) 数据集）下载到
   `source/extensions/humanoid.tasks/humanoid/tasks/data`。
4. 上游的 `base_env.py`（`4489a67`）使用了 `PhysxCfg` 却没有导入它：把它的导入改为
   `from omni.isaac.lab.sim import SimulationCfg, PhysxCfg`。
5. 对该基准的 `humanoid.tasks` 扩展、hiRobot 和 hiBench 执行 `pip install -e`。

下载内容有数 GB。

## 冒烟测试

```bash
hibench run egobench --policy idle --tasks 0 -o trials=1 -o max_steps=20
```

## 状态

- 针对假后端的测试（`tests/test_egobench.py`）。
- 尚未在真实仿真器中运行（下载没有完成）。
- 尚无模型基线。

起始姿态由 EgoVLA 生成（MIT 许可证，Copyright (c) 2025 The EgoVLA Project Developers）。
