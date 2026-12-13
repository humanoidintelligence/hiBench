# Meta-World MT50

[English](./metaworld.md) | 简体中文

基准：`metaworld`。[Meta-World](https://github.com/Farama-Foundation/Metaworld) MT50：一台使用 mocap
末端执行器的 Sawyer 机械臂，50 个带语言指令的桌面任务（Meta-World 3.1，mujoco 3.3）。

## 协议

评测协议遵循 starVLA 的 MT50 评测客户端（`examples/simBenchmarks/MetaWorld/eval_files/eval_metaworld.py`），
VLA 论文按难度分档报告 Meta-World 结果时用的就是这套设置。Evo-1
（`MetaWorld_evaluation/mt50_evo1_client_prompt.py`）和 FabriVLA（arXiv 2607.08575）使用相同的种子、预算和
episode 数。

- **任务：** 50 个 MT50 任务，按 Meta-World 的 MT50 顺序排列，标注 Seo et al. 2022 的难度档（28 easy、11
  medium、6 hard、5 very hard）。指令取自 starVLA。
- **试验：** 每个任务 10 次。试验 `k` 得到的目标与 starVLA 在种子 4042 下第 `k` 个 episode 的目标相同：驱动重放
  `np.random.default_rng(4042)` 的第 `k + 1` 次目标抽取，与 `make_vec("Meta-World/MT50", seed=4042)`
  的抽取方式一致，所以无论之前运行过什么，episode `k` 都能对上。
- **重置：** 每次重置后发送 1 个零动作，与 starVLA 为稳定而发送的一个相同。它不算 episode 步数。
- **步数预算：** 400。Meta-World 自身在 500 步截断。
- **结束：** Meta-World 一报告成功，episode 就结束。

论文的主要数值是四个难度档成功率的平均。汇总按 `bucket` 分组；`groups()["bucket"]` 给出每档合并计算的成功率，与
starVLA 的算法一致。

## 接口

| | |
|---|---|
| 动作 | `CARTESIAN_DELTA`：`ee_targets["hand"]` = `[dx, dy, dz]`（或 6 个值，旋转部分为零；手不能旋转），使用 Meta-World 的单位，每轴 `[-1, 1]`，1 = 每步 1 cm 的 mocap 移动；超出范围的值会被截断。`gripper["hand"]` 给出动作的第四个分量 |
| 夹爪 | `openness`（默认）：hiRobot 的 `[0, 1]`（0 闭合），以 `1 - 2g` 发送。`raw`：Meta-World 自己的 `[-1, 1]`（+1 闭合），原样透传 |
| `joint_pos` | Sawyer 机械臂的 7 个关节（`right_j0` .. `right_j6`） |
| 其他状态 | `ee_poses["hand"]`，格式为 `[x, y, z, qx, qy, qz, qw]`；`gripper["hand"]` 为手指间距（0 闭合，1 张开）；`extra["state"]` 为完整的 39 维 Meta-World 观测。LeRobot 给 policy 的是 `state[:4]`，Evo-1 是 `state[:8]` |
| 图像 | `corner2`，480x480，旋转 180 度，与 starVLA 和 LeRobot 的输入一致。starVLA 的中心裁剪和缩放到 224 属于模型侧，归 policy 负责 |
| `hold()` / `idle_step()` | `hold()` 不发送任何东西；`idle_step()` 以零增量和上一次的夹爪指令推进一步 |
| `now()` | 自重置以来的仿真时间，控制 tick 为 80 Hz |

## 选项

`hibench run metaworld -o key=value`：

| 选项 | 默认值 | 含义 |
|---|---|---|
| `trials` | 10 | 每个任务的 episode 数 |
| `max_steps` | 400 | 步数预算 |
| `bucket` | 全部 | 只保留一个难度档：`easy`、`medium`、`hard`、`very_hard`。任务 id 仍是 MT50 的序号 |
| `gripper` | `openness` | `openness` 或 `raw`，见上文 |
| `camera` | `corner2` | 渲染到 `images` 的相机 |
| `camera_pos` | 无 | 先移动相机，例如 `[0.75,0.075,0.7]`，即 LeRobot 移动过的 `corner2` |
| `resolution` | 480 | 渲染尺寸 |
| `goal_seed` | 4042 | MT50 目标集和目标抽取的种子 |
| `settle_steps` | 1 | 重置后的零动作数 |

## 环境

使用单独的环境，已在 Python 3.11 上验证。可以用 `hibench install metaworld` 建（见[安装套件](README.zh-CN.md#安装套件)）。
手动安装：

```bash
pip install -e '.[metaworld]'     # metaworld 3.1.1, mujoco 3.3.0, gymnasium 1.4.0
```

在无显示器的 GPU 机器上用 `MUJOCO_GL=egl` 运行。

## 冒烟测试

```bash
MUJOCO_GL=egl hibench run metaworld --policy idle --trials 1 --tasks 0 -o max_steps=20
```

## 状态

- 有针对假环境的测试（`tests/test_metaworld.py`）；一个真实仿真的冒烟测试在未安装 Meta-World 时跳过。
- `idle` 冒烟测试已在真实仿真器中通过。Meta-World 自带的脚本化专家 policy 通过驱动运行，在 4 个任务上解出了
  20 个 episode 中的 20 个。
- 还没有模型基线。
