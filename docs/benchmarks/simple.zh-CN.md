# SIMPLE G1

[English](./simple.md) | 简体中文

基准：`simple`。[SIMPLE](https://github.com/USC-PSI-Lab/SIMPLE) 的 12 个全身 Teleop 任务：一台带灵巧手的
Unitree G1，MuJoCo 物理，Isaac Sim 图像。机器人自己保持平衡：SIMPLE 的解耦全身控制器（SONIC RL 下半身加上
插值的上半身）把每个控制步的一条命令转换为关节目标。

## 协议

评测协议沿用 SIMPLE 的 `eval-decoupled-wbc` 客户端（SIMPLE `5d6c6a8`，
`src/simple/cli/eval_decoupled_wbc.py` 带 `--data-format=lerobot`，即 `scripts/launch_psi0_eval_pair.sh`
启动它的方式）。

- **任务：** 12 个，每次运行一个 DR 等级（`-o level=`，默认 `dr-level-0`）。汇总按 `level` 分组。SIMPLE 的
  5 个 `*MP-v0` 任务（AMO 下半身）不包含在内：它们的动作格式不同。
- **试验：** 试验 `k` 回放该等级评测数据（[SIMPLE-eval](https://huggingface.co/datasets/USC-PSI-Lab/SIMPLE-eval)）
  中的第 `k` 个 episode，它固定了整个场景；每个任务 10 次。
- **复位：** WBC 把上半身驱动到默认姿态，最多 300 个控制步，直到机器人稳定。这些步不计数；步数记为
  `stabilize_steps` 指标。
- **步数预算：** 任务的 `max_episode_steps`（800、1000 或 1200；CloseDoor 为 450）个 50 Hz 控制步。
- **成功：** 任一步上 SIMPLE 的 `check_success`（任务奖励 >= 阈值）成立；episode 在该步结束。阈值默认为每个
  任务自己的阈值，即上游 CLI 在未给出 `--success-criteria` 时使用的值。

未复现的部分：上游在成功后多跑的 50 步（只为录视频；结果在这些步之前取得）以及它按墙钟控制节奏的做法。驱动给
WBC 的是仿真时间（`ticks * 0.02 s`）而不是 `time.monotonic()`，所以插值在每一步看到的恰好是一个控制周期，也不会
有任何 sleep。SIMPLE 没有跌倒检查，hiBench 也没有。

## 接口

一步是一个带 `parts` 的 `Action`：

| | |
|---|---|
| `parts["upper"]` | `POSITION`：31 个关节位置（rad）：腰（yaw、roll、pitch）、左臂、右臂、左手、右手 |
| `parts["base"]` | `BASE_VELOCITY`：`[vx, vy, wz]`，机体坐标系下的 m/s。WBC 不接受偏航角速度（它转向 `target_yaw`），所以 `wz` 不使用 |
| `extra`（必需） | `base_height`（m，站立时 0.74）；`target_yaw`（rad，`Observation.base_orientation` 的世界坐标系）；`turning`（SIMPLE 的标志：`abs(turning) >= 0.1` 时 WBC 转向 `target_yaw`） |
| 辅助函数 | `make_action` 构建一个动作；`psi0_to_action` 转换 Psi0 的 36 维动作，`action_to_psi0` 反向转换 |
| 保持 | 普通的 43 关节 `POSITION` 动作表示"站立保持这个姿态"：基座以当前朝向和上一次的基座高度静止站立。`idle` policy 发送的就是这种动作 |
| `joint_pos` | SIMPLE 的 `joint_qpos`，43 个关节；基座位姿和速度来自自由关节；`extra["base_height_command"]` 为上一次命令的基座高度 |
| 图像 | `head_stereo_left` / `head_stereo_right`，640x360 RGB |
| 控制 | 50 Hz（4 个 5 ms 的 MuJoCo 步） |

## 选项

`hibench run simple -o key=value`：

| 选项 | 默认值 | 含义 |
|---|---|---|
| `level` | `dr-level-0` | `dr-level-0`、`dr-level-1`、`dr-level-2` 或 `dr-level-hard` |
| `success` | `task` | 任务自己的阈值，或所有任务统一使用的一个数值，同上游的 `--success-criteria` |
| `trials` | 10 | 每个任务的 episode 数，即该等级的全部评测数据 |
| `max_steps` | 各任务自己的 | 覆盖所有任务的预算 |
| `isaac_render` | `on-query` | `on-query` 只在 policy 读取观测时渲染 Isaac（同启动脚本）；`always` 每步都渲染。两者给 policy 的图像相同 |
| `sim_mode` | `mujoco_isaac` | `mujoco_isaac`（已发表的设置）或 `mujoco`（MuJoCo 图像，不是已发表的设置） |
| `data_dir` | `<SIMPLE>/data/SIMPLE-eval` | 评测数据根目录。缺少的元数据会自动下载（几百 KB） |

## 环境

SIMPLE 没有 extra：它在 SIMPLE 自己的 uv 环境中运行（Isaac Sim 4.5，MuJoCo 3.3，Python 3.10），hiBench 和
hiRobot 在该环境内运行。

1. 连同子模块克隆 SIMPLE，按其 README 的 uv 设置操作
   （`uv sync --all-groups --index-strategy unsafe-best-match`）。
2. 用 SIMPLE 的 `scripts/install_curobo.sh` 安装 cuRobo：SIMPLE 的 G1 机器人在每种仿真模式下都会导入它。按你的
   GPU 设置 `TORCH_CUDA_ARCH_LIST`。
3. 把 hiBench 和 hiRobot 加到该环境的路径上，例如通过 `PYTHONPATH=<hiBench>/src:<hiRobot>/src`。

SIMPLE 在首次使用时下载场景和机器人资产；网络较慢时，请在首次运行前先下载好。Isaac Sim 每个进程启动一次，关闭它
会结束进程，所以驱动把关闭留给解释器退出时处理：每个进程运行一个任务（`--tasks N`）。

## 冒烟测试

在 SIMPLE 的 checkout 中运行：

```bash
PYTHONPATH=/path/to/hiBench/src:/path/to/hiRobot/src MUJOCO_GL=egl OMNI_KIT_ACCEPT_EULA=YES \
  .venv/bin/python -m hibench.cli run simple --policy idle --tasks 0 --trials 2 --max-steps 20
```

## 状态

- 针对假环境的测试（`tests/test_simple.py`）。
- `idle` 冒烟测试已在真实仿真器中通过（任务 0，2 次 20 步的试验，`stabilize_steps` 125，每个进程约 40 s，
  其中 Isaac 启动 11 s，RTX 4090）。
- 尚无模型基线。
