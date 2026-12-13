# Adroit

[English](./adroit.md) | 简体中文

基准：`adroit`。Gymnasium-Robotics `AdroitHand*-v1`（gymnasium-robotics 1.4.2）中的 Adroit 灵巧手任务（pen、door、hammer；
relocate 可选），它是 mj_envs / D4RL 手部操作套件（Rajeswaran et al., RSS 2018）的 MuJoCo 移植版。

## 协议

两种协议，用 `-o protocol=...` 选择。选择记录在选项中，所以两种协议的结果从不合并。

| | `dp3`（默认） | `d4rl` |
|---|---|---|
| 来源 | DP3（Ze et al., RSS 2024），`diffusion_policy_3d/env_runner/adroit_runner.py` 及其 mj_envs fork | D4RL / DAPG，`d4rl/hand_manipulation_suite`、`hand_dapg/dapg/examples/dapg.txt` |
| 任务 | pen、door、hammer（relocate 可选） | 相同 |
| 每个任务的 episode 数 | 20 | 25 |
| 每个动作的环境步数 | 2（episode 结束时提前停止） | 1 |
| 预算（按动作计） | pen 50，其他 100（mj_envs 的 TimeLimit：100 / 200 个环境步） | pen 100，其他 200 |
| 成功 | episode 最后一个环境步的 `goal_achieved` | `goal_achieved` 成立的步数超过 20（pen）或 25（其他） |
| pen 目标 | 只看朝向 | 距离和朝向（Gymnasium 的） |
| door 目标 | 打开超过 1.4 rad | Gymnasium 的阈值 |
| 相机 | door / hammer 用 DP3 的 `top`，pen 用它的 `vil_camera` 位置，84x84 带深度 | Gymnasium 的 `vil_camera` |

在 `dp3` 中，笔掉落会结束 episode，和 mj_envs 的 `pen_v0` 一样。DP3 不给每个 episode 设种子（一个环境，reset 20 次）；这里
试验 `k` 用种子 `k` reset，所以分数只能和 DP3 的做统计上的比较，不能逐个 episode 比较。

判定结果来自驱动的 `episode_success()`，而不是锁存的成功：两份参考代码都把每个 episode 跑到结束，所以 episode 不会在成功时
停止。`goal_steps` 指标统计目标达成的环境步数（DP3 的 `mean_n_goal_achieved`）。

## 接口

| | |
|---|---|
| 本体 | Adroit（Shadow 式）灵巧手，24 个手腕和手指关节，装在一个 0（pen）、2（hammer）、4（door）或 6（relocate）自由度的臂上 |
| 动作 | `POSITION`：绝对关节目标，单位弧度（臂的滑动关节为米），按执行器顺序（`qpos[:nu]`）。驱动把目标 `q` 映射为环境的归一化动作 `(q - act_mean) / act_rng`，裁剪到 `[-1, 1]`。没有夹爪：手指就是关节 |
| `joint_pos` / `joint_vel` | 被驱动的关节。DP3 的 24 维 `agent_pos` 是 `joint_pos[n_arm:]` |
| `extra` | `state`（Gymnasium 的状态向量，D4RL / DAPG policy 读的就是它）、完整的 `qpos` / `qvel`、`act_mean` / `act_rng`（供输出归一化动作的模型使用）、`goal_achieved`、`n_goal_achieved` |
| 图像 | 每个声明的相机，外加以米为单位的 `depth`，行从上到下。`camera_info` 给出生成点云所需的内参和位姿；DP3 的裁剪和变换在模型侧 |
| `now()` | reset 以来的仿真秒数（每个环境步 `frame_skip` 5 x 2 ms） |

## 选项

`hibench run adroit -o key=value`：

| 选项 | 默认值 | 含义 |
|---|---|---|
| `protocol` | `dp3` | `dp3` 或 `d4rl` |
| `task_names` | pen、door、hammer | 任务名列表；也可以加 `relocate` |
| `trials` | 协议的值 | 每个任务的 episode 数 |
| `max_steps` | 协议的值 | 预算，按动作计 |
| `cameras` | 协议的值 | 相机列表；`[]` 表示不要相机 |
| `resolution` | 84 | 渲染尺寸 |
| `depth` | true | 同时渲染深度 |

## 环境

`hibench setup adroit` 会建好这个环境、下载资源，最后跑一个很短的 `idle` 回合，
见[安装套件](README.zh-CN.md#安装套件)。本节下面是手动搭建的步骤。

它自己的环境，已用 Python 3.11 验证：

```bash
pip install -e '.[adroit]'     # gymnasium-robotics 1.4.2, gymnasium 1.4.0, mujoco 4.0.1
```

驱动默认在 `connect` 中设置 `MUJOCO_GL=egl`。Gymnasium-Robotics 会打印一条警告，说 v1 的稠密奖励在 1.2.1 中变了；它只影响
奖励，而 hiBench 不对奖励计分。

## 冒烟测试

```bash
MUJOCO_GL=egl hibench run adroit --policy idle --trials 1 --tasks 0 -o max_steps=20
```

## 状态

- 对着假环境的测试（`tests/test_adroit.py`）；真实仿真器上的测试（冒烟测试、关节表对照模型）在没装 gymnasium-robotics 时
  跳过。
- `idle` 冒烟测试已在真实仿真器中通过（3 个任务，每个 2 次试验，全部 `ended=max_steps`，每个 episode 约 0.3 s）。预算是对照
  mj_envs 的 TimeLimit 测出来的。
- 还没有模型基线。
