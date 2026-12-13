# LIBERO-Mem

[English](./libero_mem.md) | 简体中文

基准：`libero_mem`。[LIBERO-Mem](https://github.com/libero-mem/libero-mem) 的 10 个任务
（[arXiv 2511.11478](https://arxiv.org/abs/2511.11478)）：LIBERO 厨房场景里依赖记忆的操作任务，当前画面看不出任务做到了哪一步
（碗已经放回去几次、奶油奶酪放进了哪个篮子）。LIBERO-Mem 的 robosuite 1.4.1 分支中的 Franka Panda，OSC_POSE 控制器，20 Hz。

`vla_eval -o suite=libero_mem` 用 vla-evaluation-harness 的协议跑同样的任务，见[两套协议](#两套协议)。

## 任务

| ID | 任务 | 记忆 | 子目标 | 步数预算 |
|---|---|---|---|---|
| 0 | pick up the bowl and place it back on the plate | OM | 1 | 200 |
| 1 | lift the bottle and put it down on the plate | OM | 1 | 290 |
| 2 | lift the bowl and place it back on the plate 3 times | OS | 3 | 320 |
| 3 | pick up the bottle and put it down the plate 3 times | OS | 3 | 370 |
| 4 | lift the bowl and place it back on the plate 5 times | OS | 5 | 450 |
| 5 | pick up the bowl and place it on the plate 7 times | OS | 7 | 655 |
| 6 | swap the 2 bowls on their plates using the empty plate | OR | 3 | 480 |
| 7 | rotate the 3 bowls on their plates from left to right using the empty plate | OR | 4 | 675 |
| 8 | put the cream cheese in the nearest basket and place that basket in the center | OO | 2 | 390 |
| 9 | put the cream cheese in the nearest basket and place the empty basket in the center | OO | 2 | 390 |

记忆维度按论文的分法：OM 物体运动，OS 物体序列，OR 物体关系，OO 物体遮挡。每个任务的 `memory` 标签记着它，结果按它分组。

## 评测协议

评测协议遵循 LIBERO-Mem 自己的评测脚本，commit `0eee0defa4024e51511b6e15a79f30e9620209de` 的
`scripts/mem_6_run_evaluation_env_pred.py`，论文把它称为官方评测器和步数预算。

- **试验：** 每个任务 20 次。`split=seen`（默认）的试验 `k` 从初始状态 `k` 开始（演示 1-20，在训练数据里）；
  `split=unseen` 从初始状态 `100 + k` 开始（演示 101-120，留出）。论文的表格用 seen 划分。
- **重置：** 用种子 0 重新播种环境，重置，恢复初始状态，清空子目标跟踪器，然后运行 20 个空操作 tick
  （`[0]*6 + [-1]`，夹爪张开）让物体稳定下来。这些 tick 不算 episode 步数。
- **步数预算：** 任务自己的值（见上表），稳定用的 tick 不计入。
- **目标：** LIBERO-Mem 的 BDDL 目标是子目标上的 `Sequence` 和 `Or` 节点，在线跟踪。每个动作之前，driver 用当前状态推进跟踪器。
  一个子目标在连续 16 个 tick 不成立之后、又连续成立 6 个 tick，才算完成。所有子目标完成后，最终状态必须一直成立；
  不成立超过 5 个 tick，episode 标为 overshot，不能再成功。
- **结束：** episode 跑满步数预算，不在第一次成功时停下。
- **成功：** 最后一个动作之后目标成立，和评测脚本读 `done` 一样。
- **`tiered_success`**（越高越好）：任务的有序子目标中完成的比例，成功时为 1.0。论文把它和任务成功率一起报告。

### 与 LIBERO-Mem 评测的差异

- **步数预算。** 上游运行 `max(budget, len(demo) + 20)` 个动作，`demo` 是这个初始状态录下的演示（去掉开头的空操作）。
  这里只用固定的预算表，不依赖演示数据。在 seen 和 unseen 共 400 个 episode 中，有 5 个的演示更长
  （unseen 的任务 2，seen 的任务 3、5、7、9 各一个），长 3 到 12 步；其余 episode 的预算和上游相同。
- **夹爪。** 上游的 policy 循环自己把夹爪二值化（`sign(2g - 1)`）。这里由 policy 发送自己的值，见"接口"。
- **环境构建。** 上游构建任务环境时带深度和分割相机（用于标注）和 reward shaping。driver 用 LIBERO-Mem 的
  `OffScreenRenderEnv`，只带两个 RGB 相机。driver 保留了上游 `DeterministicInitWrapper` 的那一步：每次重置后从模型 XML
  重建仿真。没有这一步，在上游能成功的演示回放会失败。
- **Overshoot 标志。** 上游的 `reset_subgoal_progress` 不清除上一个 episode 在同一环境上留下的 overshoot 标志。
  driver 每次重置都清除它，所以每个 episode 的起点都一样。

### 两套协议

| | `libero_mem` | `vla_eval -o suite=libero_mem` |
|---|---|---|
| 遵循 | LIBERO-Mem 的评测脚本 | vla-evaluation-harness `b04a26b` |
| 试验 | 20 次，seen（0-19）或 unseen（100-119）初始状态 | 50 次，初始状态 0-49 |
| 环境种子，稳定 tick | 0，20 | 7，10 |
| 步数预算 | 按任务，200-675 | 1000 |
| 结束 | 跑满预算，看最后是否成功 | 第一次成功 |
| 图像 | 上下翻转 | 旋转 180 度 |
| `tiered_success` | 有 | 没有 |

要和 LIBERO-Mem 论文比较，用 `libero_mem`。

## 接口

同 [LIBERO](libero.zh-CN.md#接口)，图像除外。

| | |
|---|---|
| 动作 | `CARTESIAN_DELTA`：`ee_targets["eef"]` = `[dx, dy, dz, dax, day, daz]` 和 `gripper["eef"]` |
| 夹爪 | `openness`（默认）：`[0, 1]`，0 闭合，以 `1 - 2g` 发出。`raw`：LIBERO 的 `[-1, 1]`，-1 张开，原样透传 |
| `joint_pos` | `eef_pos (3) \| eef axis-angle (3) \| gripper qpos (2)`（8 维）；机械臂关节在 `extra["arm_joint_pos"]` 中 |
| 图像 | `agentview` 和 `wrist`，256x256，上下翻转（`[::-1]`）：上游先旋转 180 度再左右翻转，和 LIBERO-Mem 训练数据存帧的方式一致。`image_flip=rot180` 给出 LIBERO 的旋转 |

## 选项

`hibench run libero_mem -o key=value`：

| 选项 | 默认值 | 含义 |
|---|---|---|
| `split` | `seen` | `seen` 或 `unseen` 初始状态 |
| `trials` | 20 | 每个任务的 episode 数，1-20 |
| `max_steps` | 任务自己的值 | 步数预算 |
| `gripper` | `openness` | `openness` 或 `raw` |
| `image_flip` | `vflip` | `vflip`（LIBERO-Mem 的）或 `rot180`（LIBERO 的） |

## 环境

`hibench setup libero_mem` 会建好这个环境、下载资源，最后跑一个很短的 `idle` 回合，
见[安装套件](README.zh-CN.md#安装套件)。本节下面是手动搭建的步骤。

LIBERO-Mem 自带 robosuite 和 robomimic 的分支，所以它需要单独的环境（不能用 `libero` 的环境）。

1. 创建一个 Python 3.11 环境，安装 hiRobot 和 CPU 版 torch。
2. 在 hiBench 检出目录中执行 `pip install -e '.[libero_mem]'`。
3. 克隆 LIBERO-Mem 的 commit `0eee0defa4024e51511b6e15a79f30e9620209de`。用 `pip install --no-deps -e` 安装
   `thirdparty/robomimic` 和 `thirdparty/robosuite`，再用
   `pip install --no-deps --config-settings editable_mode=compat -e <checkout>` 安装检出目录。
4. 写 `$LIBERO_CONFIG_PATH/config.yaml`，让 `benchmark_root`、`bddl_files`、`init_states`、`datasets` 和 `assets`
   指向 `<checkout>/libero/libero`。
5. 生成初始状态。上游只给 4 个任务提供了 `.pruned_init` 文件。评测恢复的是
   [LIBERO-Mem-Raw](https://huggingface.co/datasets/libero-mem/LIBERO-Mem-Raw) 演示（410 MB，公开）中每个 episode 的
   `init_state`。下载 10 个 `<task>_demo.hdf5` 文件，把每个任务的 120 个初始状态按演示顺序写到
   `<init_states>/libero_mem/<task>.pruned_init`：

   ```python
   import h5py, numpy as np, torch
   with h5py.File(f"{raw_dir}/{task}_demo.hdf5") as f:
       keys = sorted(f["data"], key=lambda k: int(k.split("_")[-1]))
       states = np.stack([f["data"][k]["init_state"][()] for k in keys]).astype(np.float64)
   torch.save(states, f"{init_states}/libero_mem/{task}.pruned_init")
   ```

   `<checkout>/scripts/__init_data` 里有的 4 个任务，生成的文件和上游的相同。

在无显示器的 GPU 机器上用 `MUJOCO_GL=egl` 运行。

## 冒烟测试

```bash
LIBERO_CONFIG_PATH=/path/to/config MUJOCO_GL=egl \
  hibench run libero_mem --policy idle --trials 1 --tasks 0 -o max_steps=20
```

## 状态

- 有针对假环境的测试（`tests/test_libero_mem.py`）；一个真实仿真的冒烟测试在未安装 LIBERO-Mem 时跳过。
- `idle` 冒烟测试已在真实仿真器中通过。
- 回放每个任务前 3 个 seen 初始状态录下的演示，10 个任务的任务成功都和 LIBERO-Mem 自己的评测循环相同
  （两边都是 30 个中成功 26 个；任务 2 和 7 的演示在上游也不能全部回放成功）。
- 还没有模型基线。

LIBERO-Mem 采用 MIT 许可证，Copyright (c) 2023 Lifelong Robot Learning。
