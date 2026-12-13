# BEHAVIOR

[English](./behavior.md) | 简体中文

套件：`behavior`。[BEHAVIOR Challenge 2026](https://behavior.stanford.edu/challenge/) 的 100 个家务活动（B100），
来自 [BEHAVIOR-1K](https://github.com/StanfordVL/BEHAVIOR-1K) 的 `fe66cc745`（tag v3.9.4）：Galaxea R1Pro
（全向底盘、4 关节躯干、两条 7 自由度手臂，各带平行夹爪）在完整的房屋场景里作业，OmniGibson 跑在 Isaac Sim 5.1 上，30 Hz。
活动很长（人类示范平均 63 到 869 秒），按 BDDL 目标判定。

## 协议

协议遵循挑战赛自己的评测器 `omnigibson/eval/eval.py` 和 `omnigibson/eval/evaluator.py`（`BatchedEvaluator`），
说明见 [`docs/challenge/evaluation.md`](https://github.com/StanfordVL/BEHAVIOR-1K/blob/fe66cc745/docs/challenge/evaluation.md)。
driver 在进程内构造这个评测器（一个环境），一次走一个动作，所以实例加载、静置、控制器、观测、成功判定和指标都是上游自己的代码。

- **任务：** 100 个 B100 活动，每个一个 hiBench 任务，按上游的任务编号排序。每个任务带有它的场景模型标签。
- **实例：** 每个任务有 40 个测试实例，id 301 到 340。`public_test` 的第 `i` 个是实例 `301 + i`（共 20 个），
  `hidden_test` 的第 `i` 个是 `321 + i`（共 20 个）。默认是 `public_test` 的 0 到 9（id 301 到 310），即挑战赛的自评集。
- **试验：** 每个实例一次 rollout。第 `k` 次试验跑实例 `instances[k]`，所以一个任务的试验次数等于实例数。
- **步数预算：** 用上游的：任务人类示范平均长度的 1.5 倍（30 Hz 步数），取自数据集的 `task.jsonl`。env 自己截断 episode。
  `-o max_steps=` 可以覆盖它，和 `eval.py --max-steps` 一样。
- **观测：** `RGBDFullResWrapper`，即官方 RGB-D 赛道（头部 720x720，腕部 480x480）。`-o wrapper=default` 改用
  `DefaultWrapper` 的 224x224 RGB。
- **结束：** BDDL 目标达成，或 env 截断时结束。
- **指标：** 主分是成功率（BDDL 目标）。上游的 `TaskMetric` 和 `AgentMetric` 另给出 `q_score`（部分成功：新满足的目标谓词
  占比的最大值）、`normalized_time`（人类步数 / 实际步数）和 `normalized_distance`（人类底盘移动距离 / 实际距离）。

未复现：

- **墙钟预算。** 挑战赛把 policy 查询时间计入一个 `max_steps` 秒的预算，超时的 rollout 判失败。hiBench 只数仿真步数，
  所以慢的 policy 在这里不会因此失败。
- **隐藏测试实例。** 需要主办方的 `hidden_test` 任务实例，它们不公开；`-o mode=hidden_test` 只能在装了这些实例的地方跑。

## 接口

| | |
|---|---|
| 动作 | `BASE_VELOCITY`：`base_velocity` 为 `[vx, vy, wz]`（m/s、m/s、rad/s，机体坐标系），另可通过 `joint_names` / `joint_target` 给 18 个躯干和手臂关节中的任意几个；或 `POSITION`：按 embodiment 顺序给全部 18 个。躯干和手臂目标是绝对关节位置（rad）。没给的关节保持上一个目标；动作不带底盘速度时底盘停下。底盘控制器在 0.75 m/s 和 1 rad/s 处截断 |
| 夹爪 | `gripper["left"]` / `["right"]`：开合度 `[0, 1]`（0 闭合，1 张开），映射到平滑夹爪控制器的 `[-1, 1]`。`-o gripper=raw` 直接传 env 的值。没给的夹爪保持上一个指令 |
| `joint_pos` / `joint_vel` | 18 个关节：`torso_joint1-4`、`left_arm_joint1-7`、`right_arm_joint1-7` |
| `ee_poses` | `left` / `right` 末端位姿，位置 + 四元数（xyzw），机器人底座坐标系 |
| `gripper` | 由指关节（0 到 0.05 m）测得的开合度 `[0, 1]` |
| `base_position` / `base_orientation` | 机器人在世界坐标系中的位姿（四元数 xyzw） |
| 图像 / 深度 | `head`、`left_wrist`、`right_wrist`；RGB，`rgbd` wrapper 下另有以米为单位的线性深度 |
| `extra["obs"]` | 上游展平后的观测字典（`robot_r1::proprio`、`robot_r1::cam_rel_poses`、`task_id`、各相机键），和它的 websocket 服务发给 policy 的完全一样，所以用 BEHAVIOR 数据训练的模型可以原样读到自己的输入 |
| 指令 | 取自上游 `task_data.json` 的任务指令。100 个任务里只有 50 个有指令，其余用显示名（见 `tasks.json` 的 `instruction_source`） |
| `hold()` / `idle_step()` | 走一个 tick，保持上一个关节和夹爪目标，底盘不动 |
| `now()` | reset 以来的 tick 数 / 30 Hz |

## 种子

episode 种子就是任务实例 id。每个实例开始前，driver 用评测种子 0 重新设置 Python、NumPy 和 Torch 的随机种子，
所以一次 rollout 不依赖它之前跑过的 rollout。`eval.py` 每个进程只设一次。

## 选项

`hibench run behavior -o key=value`：

| 选项 | 默认 | 含义 |
|---|---|---|
| `instances` | `0-9` | 实例编号，逗号分隔，可写区间（`0,3,5-7`） |
| `mode` | `public_test` | `public_test`、`hidden_test` 或 `train`（`train` 的编号就是实例 id） |
| `max_steps` | 上游各任务的值 | 所有任务统一的步数预算 |
| `wrapper` | `rgbd` | `rgbd`（`RGBDFullResWrapper`）或 `default`（`DefaultWrapper`） |
| `gripper` | `openness` | `openness`（hiRobot 的 `[0, 1]`）或 `raw`（env 的 `[-1, 1]`） |
| `task_names` | 全部 100 个 | 逗号分隔的要保留的活动名；`--tasks` 照常按 id 选 |

## 环境

`hibench setup` 不会建这个环境。按下面的步骤手动搭建，之后
`hibench setup behavior --check --name <env>` 会报告缺什么（见[安装套件](README.zh-CN.md#安装套件)）。

Python 3.11，独立环境，按 BEHAVIOR-1K 在 `fe66cc745` 的 `setup.sh --omnigibson --bddl --joylo --eval` 安装：

- torch 2.7.0（CUDA 12.8 wheel），numpy < 2；
- 从 BEHAVIOR-1K 检出以可编辑方式安装 `bddl3` 和 `OmniGibson[eval]`（该提交下 OmniGibson 声明的版本是 3.9.3）；
- Isaac Sim 5.1.0（从 `pypi.nvidia.com` 装 `isaacsim[all,extscache]==5.1.0`），并做 `setup.sh` 对其预打包依赖的清理；
- `joylo` 和 `torch-cluster`；
- 最后装 hiRobot 和本 hiBench。

设置 `OMNI_KIT_ACCEPT_EULA=YES` 以接受 Isaac Sim EULA。运行需要三个数据集，按 `setup.sh --dataset` 的方式下载到
`$OMNIGIBSON_DATA_PATH`：机器人资产、BEHAVIOR-1K 资产（全部场景和物体）、2026 挑战赛任务实例。BEHAVIOR-1K 资产需要先同意
[BEHAVIOR Dataset ToS](https://behavior.stanford.edu/)。示范数据和原始数据不需要。

Isaac Sim 每个进程只能启动一次，而 OmniGibson 关闭时会结束进程，所以每个进程只跑一个任务（`--tasks N`）；env 在解释器退出时关闭。

## 冒烟运行

```bash
OMNI_KIT_ACCEPT_EULA=YES hibench run behavior --policy idle --tasks 0 -o instances=0 -o max_steps=20
```

## 状态

- 有针对假评测器后端的测试（`tests/test_behavior.py`）。
- `idle` 冒烟运行已在真实仿真器中通过（`turning_on_radio`，实例 301 和 302，各 20 步；在一块 RTX 4090 上，
  Isaac Sim 启动和场景加载要 1.5 到 4 分钟，之后每个 episode 约 1 秒）。两个 episode 都给出了 `q_score`、
  `normalized_time` 和 `normalized_distance`。机器人几乎不动时，`normalized_distance`（人类距离 / 实际移动距离）会非常大。
- 主机的 inotify 监视上限（`fs.inotify.max_user_watches`）较低时，Isaac Sim 会打印大量
  `Failed to create change watch ... errno=28` 错误，不影响运行。
- 还没有模型基线。
