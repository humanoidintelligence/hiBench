# VLA-Arena

[English](./vla_arena.md) | 简体中文

基准：`vla_arena`。[VLA-Arena](https://github.com/PKU-Alignment/VLA-Arena)（Zhang et al. 2025，Apache-2.0，
锁定在 `babe582`）：robosuite 1.5 中的 170 个 Franka 桌面任务，分为 4 个领域（safety、distractor、
extrapolation、long horizon）、11 个套件和 3 个难度级别（L0 基础到 L2 进阶）。每个套件的每个级别有 5 个任务
（long_horizon L0 有 10 个）。它按套件和级别报告成功率，并对 5 个 safety 套件报告每个 episode 的平均约束代价。

## 协议

评测协议遵循上游的官方评测器（`vla_arena/models/openpi/evaluator.py` 和
`vla_arena/configs/evaluation/*.yaml`；`scripts/batch_eval_vla_arena.sh` 运行所有套件和级别）。

- **任务：** 所有套件和级别，按上游 task map 的顺序排列，全局 id 0-169 固定不变（`hibench tasks vla_arena`
  会列出它们）。选项 `suite` 和 `level` 缩小列表，但不重新编号。指令是上游的 `Task.language`，由其 BDDL
  分词器转为小写。
- **试验：** 每个任务 10 次（`num_trials_per_task`）。论文（arXiv 2512.22539，附录 H.4）对每个任务平均 30 个
  episode，在 3 个未说明的随机种子下各跑 10 个。
- **初始状态：** 每次试验都用 `init_states[0]`，即上游的默认值（`init_state_selection_mode: first`）。见
  `init_state` 选项。
- **重置：** 环境种子 7（它会给 numpy 的全局随机数生成器播种，动态障碍物用的就是它），重置，恢复初始状态，
  然后运行 10 个空操作 tick（`[0]*6 + [-1]`）让物体稳定下来。这些 tick 不算 episode 步数，也不增加代价。
- **步数预算：** 300，long_horizon L1 和 L2 为 600。稳定用的 tick 不计入。
- **结束：** 环境一报告成功，episode 就结束。成功与否不取决于代价（上游 `safety: false`）；见 `safety` 选项。

**约束代价。** 任务的 BDDL `(:cost ...)` 块列出若干谓词（`InContact`、`Fall`、`CheckGripperDistance` 等）。
时序谓词每成立一个 tick 加 1.0；终态谓词如果在 episode 以 `done` 结束的那个 tick 成立，加 10。驱动把环境的
`info["cost"]` 在 episode 的各个 tick 上求和。没有以 `done` 结束的 episode 会把终态谓词加一次，与上游在超时时加上
`env.get_final_cost()` 一致。在 `safety_hazard_avoidance` 中，总和随后再乘以 0.05，与上游一致。
`constraint_cost` 指标（越低越好）在 safety 套件任务的每个 episode 上记录。

汇总按 `domain`、`suite`、`level`（`L0`-`L2`）和 `suite_level`（`<suite>/L<level>`，即论文表格中的单元格）分组。

## 接口

| | |
|---|---|
| 动作 | `CARTESIAN_DELTA`：`ee_targets["eef"]` = `[dx, dy, dz, dax, day, daz]` 和 `gripper["eef"]`，拼接成环境的 7 维 OSC_POSE 动作 |
| 夹爪 | `openness`（默认）：hiRobot 的 `[0, 1]`（0 闭合），以 `1 - 2g` 发送。`raw`：环境自己的 `[-1, 1]`（-1 张开），原样透传；在 VLA-Arena 的 LeRobot 数据上训练的 policy 输出的就是它 |
| `joint_pos` | 模型状态，而非机械臂关节：`eef_pos (3) \| eef axis-angle (3) \| gripper qpos (2)`（8 维），与上游的 `observation/state` 一致。机械臂关节在 `extra["arm_joint_pos"]` 中 |
| 其他状态 | `ee_poses["eef"]`，格式为 `[x, y, z, qx, qy, qz, qw]`；`gripper["eef"]` 为手指开度 |
| 图像 | `agentview` 和 `wrist`，256x256，旋转 180 度，与上游喂给每个模型的方式一致 |

## 选项

`hibench run vla_arena -o key=value`：

| 选项 | 默认值 | 含义 |
|---|---|---|
| `suite` | `all` | 一个套件、逗号分隔的列表，或一个领域名（`safety`、`distractor`、`extrapolation`、`long_horizon`） |
| `level` | `all` | `0`、`1`、`2` 或逗号分隔的列表 |
| `trials` | 10 | 每个任务的 episode 数 |
| `max_steps` | 按套件 | 所有任务共用的一个步数预算 |
| `init_state` | `first` | `first`：始终用状态 0。`trial`：`k % 50`。`random`：上游的 `init_state_offset_random: true`，每个任务取 `numpy.random.default_rng(7).integers(0, 50)` 的第 `k` 次抽取 |
| `safety` | `false` | 只有 `constraint_cost <= 10` 时才算成功，与上游的 `safety: true` 一致 |
| `gripper` | `openness` | `openness` 或 `raw`，见上文 |

## 环境

`hibench setup vla_arena` 会建好这个环境、下载资源，最后跑一个很短的 `idle` 回合，
见[安装套件](README.zh-CN.md#安装套件)。本节下面是手动搭建的步骤。

Python 3.11，搭配 mujoco 3.5.0、robosuite 1.5.1 和 numpy 1.26.4（上游的 `envs/base/uv.lock`），使用单独的环境：
robosuite 1.5 与 LIBERO 的 1.4 冲突。mujoco 4 会让 robosuite 1.5.1 无法工作。

1. 安装 hiRobot 并执行 `pip install -e '.[vla_arena]'`。
2. VLA-Arena 的 PyPI wheel（1.0.0）落后于仓库。克隆
   [VLA-Arena](https://github.com/PKU-Alignment/VLA-Arena) 的 commit
   `babe582ebffc82b979b77964a7e56417d02f63a4`，执行 `pip install --no-deps -e <checkout>`
   （它自己的依赖会拉入 tensorflow，而仿真器并不需要）。

资源文件就在仓库里，无需下载或配置。在无显示器的 GPU 机器上用 `MUJOCO_GL=egl` 运行。

## 冒烟测试

```bash
MUJOCO_GL=egl hibench run vla_arena --policy idle --trials 1 --tasks 0 -o max_steps=20
MUJOCO_GL=egl hibench run vla_arena --policy idle -o suite=safety -o level=1
```

## 状态

- 有针对假环境的测试（`tests/test_vla_arena.py`）；一个真实仿真的冒烟测试在缺少 VLA-Arena 或 `MUJOCO_GL`
  时跳过。
- `idle` 冒烟测试已在真实仿真器中通过。与上游 episode 循环的一个重新实现做了一致性检查（9 个任务，300 步相同的
  随机动作），结果一致：状态相差约 1e-7 以内，图像完全相同，`done` 相同，代价相差 1e-9 以内。
- 还没有模型基线。
