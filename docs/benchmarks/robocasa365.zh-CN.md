# RoboCasa365

[English](./robocasa365.md) | 简体中文

套件：`robocasa365`。[RoboCasa365](https://github.com/robocasa/robocasa)（RoboCasa
v0.2 的 v1 后继版）的 50 个 `target50` 任务：单臂 Franka Panda 架在 Omron 移动底盘上
（`PandaOmron`），在程序化生成的厨房里作业（robosuite 1.5），20 Hz。

## 协议

协议遵循 RoboCasa365 自己的 eval，即 `openpi` fork 的 [`examples/robocasa/main.py`](https://github.com/robocasa-benchmark/openpi/blob/main/examples/robocasa/main.py)，用
`gym.make("robocasa/<Task>", split=...)` 构造 env。

- **任务：** 50 个 `target50` 任务（`robocasa` 的 `TARGET_TASKS`），每个对应一个 hiBench
  任务，顺序为 `atomic_seen`（18）、`composite_seen`（16）、`composite_unseen`（16）。汇总
  按 `split` 分组。
- **划分：** `pretrain`（eval 默认）：不留 held-out 的厨房布局与物体实例。
- **轮次：** 每任务 50 次。第 `k` 次用种子 `k`（见"种子"）。
- **步数预算：** 任务的注册表 horizon（`get_task_horizon`，20 Hz 下 450–4350 控制步）。
  env 自身不终止（`ignore_done`），所以 episode 跑到 horizon，或跑到第一步报成功为止。
- **结束：** env 一报成功（`env._check_success()`）即结束。
- **指标：** 仅成功率（RoboCasa365 报各划分成功率及其均值）。`sim_fault` 指标在仿真失稳时为 1。
- **仿真失稳：** 若 `env.step` 抛异常（MuJoCo 失稳），该 episode 判失败，`sim_fault` 置 1，
  下一次 reset 重建 env。

## 接口

| | |
|---|---|
| 动作 | `CARTESIAN_DELTA`：`ee_targets["eef"]` 是手臂 6 维 delta 位姿 `[dx, dy, dz, dax, day, daz]`（基座系 OSC_POSE delta）；`gripper["eef"]` 是开合度 `[0, 1]`（0 闭 1 开）；`base_velocity` 是 `[vx, vy, wz]`（Omron 底盘 twist）；`extra["torso"]` 是躯干高度指令；`extra["control_mode"]` 是 robosuite 底盘/手臂开关（>= 0.5 选底盘）。后三者默认 0 |
| `joint_pos` | 16 维 openpi 本体状态：`end_effector_position_relative`(3) + `rotation_relative`(4, xyzw) + `base_position`(3) + `base_rotation`(4, xyzw) + `gripper_qpos`(2)，原样喂给模型。也放在 `extra["state"]` |
| `ee_poses["eef"]` | 基座系手臂位姿，位置 + 四元数（xyzw） |
| `base_position` / `base_orientation` | 世界系底盘位姿（四元数 xyzw） |
| 图像 | `agentview_left`、`agentview_right`、`wrist`（robot0_eye_in_hand），256x256 RGB，不翻转（openpi 循环在模型侧旋转 180 度） |
| 指令 | env 原样给出（`annotation.human.task_description`）；也在 `extra["lang"]` |
| `hold()` / `idle_step()` | 两者都走一拍：手臂零 delta、底盘零 twist、沿用上一次夹爪指令（机器人保持不动） |
| `now()` | reset 以来的拍数 / 20 Hz |

## 种子

无论运行怎样排序、分片或续跑，第 `k` 次都构造同一场景：driver 每 episode 用
`gym.make(..., seed=k)` 新建 env。因为厨房布局和物体实例在 env 构造时从 robosuite 的
per-env 生成器抽取，单靠 `env.reset(seed=k)` 不能重新定住（见
已验证）。

这与 openpi eval 不同：后者只在开头把 `np.random` 播一次种（`seed=7`），之后按顺序 reset，
场景依赖运行顺序，分片或续跑无法复现。

## 选项

`hibench run robocasa365 -o key=value`：

| 选项 | 默认 | 含义 |
|---|---|---|
| `task_names` | 全部 50 | 逗号分隔的任务名子集；`--tasks` 照常按 id 选 |
| `trials` | 50 | 每任务 episode 数 |
| `max_steps` | 各任务 horizon | 对所有任务用同一步数预算，覆盖注册表 horizon |
| `split` | `pretrain` | `pretrain`、`target` 或 `all`（robocasa 的划分类型） |
| `gripper` | `openness` | `openness`（hiRobot `[0, 1]`）或 `raw`（env 原值） |
| `resolution` | 256 | 相机边长 |

## 环境

Python 3.11，独立环境。
`robocasa365` extra 的版本钉死为已测环境所用：

- robosuite 固定在 `5ce6643f`（master，声明 1.5.2）；
- robocasa 固定在 `e1e5355`（main，声明 1.0.1），`--no-deps` 安装（其 setup.py 还拉 lerobot
  和 tianshou，是 env 从不 import 的数据集工具），运行期依赖在 extra 里单列；
- numpy 2.2.5、numba 0.61.2、scipy 1.15.3、mujoco 3.3.1、gymnasium。

`hibench install robocasa365` 会完成这些步骤（见[安装套件](README.zh-CN.md#安装套件)）：

- 把 robosuite 和 robocasa 克隆到 `$HIBENCH_HOME/src`，以 editable 方式安装；
- 写 robocasa 的私有 macros 文件；
- 下载厨房资产：压缩包 11 GB，解压后 24 GB，放在 robocasa 的检出里。

可以先用 `hibench install robocasa365 --dry-run` 看要执行哪些步骤。`hibench fetch robocasa365` 只重跑下载。

手动安装：先从检出目录装 `5ce6643f` 的 robosuite 和 `e1e5355` 的 robocasa（`pip install -e`，robocasa 加
`--no-deps`），再装 hiRobot 并 `pip install -e '.[robocasa365]'`。extra 只固定 PyPI 上的包。任务还需 robocasa 的厨房资产（约 11 GB；
`python -m robocasa.scripts.download_kitchen_assets --type all`）。

## 冒烟运行

```bash
MUJOCO_GL=egl hibench run robocasa365 --policy idle --trials 1 --tasks 6 -o max_steps=20
```

## 状态

- 对 fake env 的测试（`tests/test_robocasa365.py`）；一个实跑冒烟测试在未装 robocasa 时跳过。
- `idle` 冒烟运行已在真仿真里通过（OpenDrawer，2 个 episode 各 3 步；单 episode 约 1 秒加
  建场景）。
- 暂无模型基线。
