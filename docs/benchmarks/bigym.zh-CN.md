# BiGym 2.0

[English](./bigym.md) | 简体中文

Benchmark：`bigym`。[BiGym 2.0](https://github.com/swirl-uk/BiGym2)（[论文](https://arxiv.org/abs/2610.07594)）
的 20 个 benchmark 任务：Unitree G1（Dex1 夹爪）在 MuJoCo 里做家务类移动操作。机器人自己保持平衡：
BiGym 冻结的 GR00T-WBC 下半身（腿和腰）在环境内部运行，每个控制步把底盘指令转成腿部目标。
协议按 BiGym 2.0 冻结的评测协议（commit `db8c137` 的 `bigym/loco/eval/protocol.py` 和 `eval/runner.py`）。

- [协议](#协议)
- [接口](#接口)
- [选项](#选项)
- [环境](#环境)
- [已发表的数字](#已发表的数字)
- [状态](#状态)

## 协议

- **任务：** 20 个，即 `bigym/loco/tasks.py` 里 `data_derived` 的条目：每个任务都有 60 条公开示范。
  BiGym 另外还注册了 20 个任务，它们的预算是原版 BiGym 留下的占位值，不属于 benchmark，没有收录。
  每个任务都用官方配置运行（`bigym.loco.make(task)`）。有 6 个任务是在躯干俯仰指令出现之前录的，
  没有俯仰槽位；汇总按 `torso_pitch` 分组。
- **试次：** 每个任务 100 次。第 `i` 次用种子 `620000 + i` 重置（`EVAL_SEED_BASE`）。
  `dishwasher_close` 无论种子是多少都重置到同一个固定状态，与上游一致。
- **重置：** BiGym 先用它的保持动作让机器人稳定 200 个控制步，再恢复控制器的标准状态，
  所以一个 episode 只由它的种子决定。这些步不计入预算。
- **步数预算：** 任务的 `episode_length` / 10 个 50 Hz 控制步，从 700（`reach_target_multi_modal`、
  `reach_target_dual`）到 8750（`stack_blocks`）。
- **成功：** BiGym 的 `is_success`：任务成功并保持 1 s，且机器人从未摔倒。任务成功（或任务的失败条件）
  会结束 episode；摔倒不会，与上游一致。
- **指标 `fell`：** 这个 episode 里控制器的摔倒锁存被触发过就是 1（越低越好）。

论文给学习型策略打分时，取最后五个 checkpoint 和三次训练的平均。这一步聚合在策略那边做；
本套件一次评测一个 checkpoint。

## 接口

每一步是一个带 `parts` 的 `Action`，用物理单位。driver 把它映射成 BiGym 的原始外层动作，
再用 BiGym 自己的 `normalize_action`、按 `wholebody_action_layout()` 的上下界归一化到 `[-1, 1]`。
超出上下界的值按边界处理，与 BiGym 自带的 agent 工具一致。

| | |
|---|---|
| `parts["upper"]` | `POSITION`：`joint_target` = 14 个手臂关节的绝对弧度（左臂、右臂；肩 pitch / roll / yaw、肘、腕 roll / pitch / yaw）；`gripper` = `{"left", "right"}` 张开度（0 闭合，1 张开）。BiGym 的夹爪指令是闭合度，所以 driver 发送 `1 - g` |
| `parts["base"]` | `BASE_VELOCITY`：`[vx, vy, wz]`，机体坐标系 m/s 和 rad/s，各自在 `[-1, 1]` 内 |
| `extra` | `base_height`（m，`[0.4, 1.0]`，站立 0.74），必填；`torso_pitch`（rad，`[-0.2, 0.8]`，正值前倾），只在有俯仰槽位的 14 个任务上填，另外 6 个不能有 |
| 检查 | 缺少、多余或形状不对的字段会抛 `ValueError`；不做任何猜测 |
| 辅助函数 | `make_action` 构造动作，`bigym_command` 检查并拆开动作 |
| 保持 | 只含 14 个关节的普通 `POSITION` 动作表示"站着保持这些手臂目标"：底盘速度为零，沿用上一次的高度、俯仰和夹爪。`idle` 策略发的就是它，`hold()` 用当前手臂关节发同样的动作 |
| `joint_pos`、`joint_vel` | 14 个手臂关节；`gripper` = 张开度；`base_position` = 骨盆 `[x, y, z]` |
| `extra`（观测） | `low_dim_obs`（BiGym 的原始 50 或 56 维向量，也就是论文里学习型策略拿到的）；`base_yaw`；`finger_pos`（4）；`waist_pos`（3，只在俯仰任务上有，BiGym 只在那里观测腰部）；`base_height_command` 和 `torso_pitch_command`（上一次的指令） |
| 图像 | `head`、`right_wrist`、`left_wrist`，84x84 RGB |
| 指令 | BiGym `task_instructions.yaml` 里的任务句子 |
| 控制 | 50 Hz（10 个 2 ms 物理步；编译出的时间步是 1 ms 时，BiGym 把步数加倍以保持 50 Hz） |

论文里的 coding-agent 赛道（由 LLM 对着 BiGym 的工具服务器写一个冻结的控制程序）不在本套件里。

## 选项

`hibench run bigym -o key=value`：

| 选项 | 默认值 | 含义 |
|---|---|---|
| `trials` | 100 | 每个任务的 episode 数 |
| `max_steps` | 各任务自己的 | 覆盖所有任务的预算 |
| `resolution` | 84 | 相机边长（像素）。其他值就是 BiGym 的 `camera_shape` 覆盖，BiGym 认为它会影响结果；论文里的 pi0.5 用的是 224x224 |

## 环境

`hibench setup bigym` 会建好这个环境、下载资源，最后跑一个很短的 `idle` 回合，
见[安装套件](README.zh-CN.md#安装套件)。本节下面是手动搭建的步骤。

BiGym 不在 PyPI 上，所以没有 extra。给它单独建一个 Python 3.12 的环境（官方结果用的版本）：

```bash
git clone https://github.com/swirl-uk/BiGym2.git && git -C BiGym2 checkout db8c137
(cd BiGym2 && uv export --frozen --no-dev --no-hashes --no-emit-project \
  --format requirements-txt) > bigym-requirements.txt
pip install -r bigym-requirements.txt    # BiGym uv.lock 固定的版本：MuJoCo 3.8.1、onnxruntime 1.28.0
pip install --no-deps -e BiGym2
pip install <hiRobot>                    # 见 README 的快速开始
pip install --no-deps -e .               # 在 hiBench 仓库目录下
```

wheel 约 0.5 GB；GR00T-WBC 策略权重随 BiGym 仓库一起提供。无显示器渲染用 `MUJOCO_GL=egl`。

## 冒烟测试

```bash
MUJOCO_GL=egl hibench run bigym --policy idle --tasks 0 -o trials=1 -o max_steps=20
```

## 已发表的数字

[BiGym 2.0 论文](https://arxiv.org/abs/2610.07594) Table II：20 个任务中 9 个的成功率（%）。
学习型策略按上面的协议（种子 620000 到 620099）评测，用三路 84x84 视角、本体感知和冻结的 GR00T-WBC。
ACT、DP、CQN-AS、DrQ-v2+ 和 DEAS：三次训练的均值 +- 标准误，每次取最后五个 checkpoint 的平均。
pi0.5：每个任务一次训练，最后五个 checkpoint 各 50 个 episode 合并计算。Opus 5.5 和 Astra：
strict 接口下的 coding agent，三次会话，每个冻结程序跑 100 个 episode。

| 任务 | pi0.5 | ACT | DP | CQN-AS | DrQ-v2+ | DEAS | Opus 5.5 | Astra |
|---|---|---|---|---|---|---|---|---|
| `pick_box` | 19 | 61 +- 4 | 10 +- 3 | 48 +- 2 | 0 +- 0 | 14 +- 3 | 71 +- 16 | 54 +- 22 |
| `reach_target_multi_modal` | 90 | 81 +- 1 | 84 +- 1 | 19 +- 16 | 0 +- 0 | 79 +- 2 | 100 +- 0 | 89 +- 7 |
| `reach_target_dual` | 58 | 30 +- 0 | 27 +- 0 | 3 +- 1 | 0 +- 0 | 34 +- 1 | 78 +- 10 | 89 +- 7 |
| `drawer_top_close` | 100 | 100 +- 0 | 100 +- 0 | 100 +- 0 | 99 +- 0 | 100 +- 0 | 100 +- 0 | 99 +- 1 |
| `drawer_top_open` | 99 | 92 +- 0 | 98 +- 0 | 89 +- 2 | 0 +- 0 | 79 +- 4 | 99 +- 1 | 99 +- 1 |
| `move_plate` | 65 | 60 +- 1 | 62 +- 4 | 48 +- 3 | 0 +- 0 | 27 +- 3 | 20 +- 2 | 14 +- 11 |
| `move_two_plates` | 68 | 39 +- 0 | 18 +- 4 | 21 +- 3 | 0 +- 0 | 2 +- 1 | 15 +- 4 | 16 +- 11 |
| `dishwasher_close` | 79 | 93 +- 5 | 51 +- 2 | 78 +- 1 | 0 +- 0 | 27 +- 3 | 33 +- 33 | 100 +- 0 |
| `dishwasher_load_cups` | 92 | 56 +- 3 | 51 +- 0 | 47 +- 7 | 0 +- 0 | 6 +- 2 | 28 +- 27 | 21 +- 4 |
| 平均 | 75 | 68 | 56 | 50 | 11 | 41 | 61 | 65 |

## 状态

- 有针对假环境的测试（`tests/test_bigym.py`）；装了 BiGym 且设置了 `MUJOCO_GL` 时会跑真实仿真测试。
- `idle` 冒烟测试已在真实仿真里通过（任务 0，1 次试验 20 步，RTX 4090）。在 `flip_cup` 上站立保持
  100 步不倒，同一个种子两次重置得到逐位相同的观测和图像。
- 还没有模型基线。
