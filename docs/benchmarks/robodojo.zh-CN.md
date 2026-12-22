# RoboDojo

[English](./robodojo.md) | 简体中文

基准：`robodojo`。[RoboDojo](https://github.com/RoboDojo-Benchmark/RoboDojo) 的仿真任务，在 Isaac Sim 5.1
中使用两台 ARX X5 机械臂。评测协议沿用 RoboDojo 自己的评测（commit `c3af1ac` 的 `scripts/eval_policy.sh` 和
`src/eval_client/main.py`），每个进程一个环境，与 `deploy.yml` 中没有 `eval_batch` 的 policy 一致。

- [协议](#协议)
- [接口](#接口)
- [环境](#环境)
- [状态](#状态)

## 协议

- **任务：** 54 个。其中 42 个是 RoboDojo 五个能力维度的任务（`scripts/internal/task_inventory.py`，来自
  [任务列表](https://robodojo-benchmark.com/doc/sim-tasks/)）：泛化 12、记忆 6、精度 8、长程 8、开放 8。12 个泛化
  任务各自后面跟着它的 `_random` 变体（换桌面、地面、背景和物体）。汇总按 `dimension` 分组。
- **试验：** 任务的 `eval_nums`（`task/RoboDojo/config/_task.yml`）。每个泛化任务和它的 `_random` 变体各 25 次，
  RoboDojo 排行榜把两者合成一个 50 个 episode 的得分；其余每个任务 50 次。
- **Episode：** 试验 `k` 运行 RoboDojo 的第 `k` 个评测布局
  （`Assets/Eval_Layout/RoboDojo/arx_x5/<seed>/<task>_<k>.json`）。与 RoboDojo 的评测一样，场景不稳定或无效的布局
  会被跳过，改用下一个，所以后面的试验会按跳过的数量顺延。RoboDojo 为每个 50 次试验的任务提供 55 个布局，为每个
  25 次试验的任务提供 30 个。
- **布局集：** `seed` 为 0、1 或 2。RoboDojo 排行榜三个都跑并取平均，所以完整结果需要跑三次。
- **步数预算：** 任务的 `step_lim`，200 到 1900 次 `take_action` 调用，25 Hz。
- **结束：** 任务的成功检查一通过即结束，或到达预算时结束。
- **指标 `score`：** RoboDojo 每个 episode 的得分，0 到 100：成功为 100，否则为该任务子目标的部分得分。其均值即
  RoboDojo 的 `score`；成功率即 RoboDojo 的 `success_rate`。

RoboDojo 的评测还会为铰接物体任务运行一个 PhysX 日志监视器，丢弃它标记的 episode。hiBench 不运行它，所以这样的
episode 以错误结束。

选项（`hibench run robodojo -o key=value`）：

| 选项 | 默认值 | 含义 |
|---|---|---|
| `seed` | 0 | 评测布局集：0、1 或 2 |
| `trials` | 各任务的 `eval_nums` | 每个任务的 episode 数 |
| `max_steps` | 各任务的 `step_lim` | 所有任务统一使用的步数预算 |
| `root` | `$ROBODOJO_ROOT` | RoboDojo 的 checkout |
| `cartesian` | `false` | `true`：手臂还接受 `CARTESIAN` / `CARTESIAN_DELTA` 末端目标，由 RoboDojo 的 cuRobo IK 求解（见接口）。关闭时是 RoboDojo 公布的动作空间。这个选项属于运行的 spec，所以这样的运行不会和标准运行合并统计 |

```bash
ROBODOJO_ROOT=/path/to/RoboDojo OMNI_KIT_ACCEPT_EULA=YES \
  hibench run robodojo --policy idle --trials 1 --tasks 0 -o max_steps=20
```

## 接口

| | |
|---|---|
| 动作 | `POSITION`：`joint_target` 包含 12 个手臂关节（先左 `joint1-6`，再右）；`gripper["left"]` / `gripper["right"]` 为开合度，已是 hiRobot 的约定（`[0, 1]`，0 为闭合），原样传递。缺少的夹爪保持上一次指令的值；两个夹爪初始为张开 |
| 末端控制（`-o cartesian=true`） | `CARTESIAN`：`ee_targets["left"]` / `["right"]` 为 `ee_poses` 坐标系下的 `[x, y, z, qx, qy, qz, qw]`。`CARTESIAN_DELTA`：`[dx, dy, dz, dax, day, daz]`（在该坐标系下施加的轴角旋转），加到该臂上一次的目标上；`reset`、`hold()` 和 `POSITION` 动作之后，目标从测得的位姿重新开始。每只被指定的手臂由 RoboDojo 的 cuRobo IK（`robot_manager.solve_ik`）解出 6 个关节，再作为一次 `POSITION` 步发出；没指定的手臂保持上一次的关节指令。IK 无解时 `send_action` 抛出 `ValueError`，写明手臂和目标，不发送任何动作。此时 hiRobot 的 MCP 工具会列出 `move_to_pose` |
| 步 | 一次 `send_action` 即一次 RoboDojo 的 `take_action`：关节和夹爪在 10 个物理步（0.04 s）内插值到目标，然后运行任务的检查 |
| 图像 | `cam_head`、`cam_left_wrist`、`cam_right_wrist`（480x640 RGB）。渲染较慢，所以只在 policy 请求观测时才渲染 |
| 状态 | `joint_pos` 为 12 个手臂关节，`gripper` 为两个开合度，`ee_poses` 为环境坐标系中 `link6` 的位姿，格式为 `[x, y, z, qx, qy, qz, qw]`，`extra["qpos"]` 为 14 维 `[left 6, left gripper, right 6, right gripper]`（左臂 6 个关节、左夹爪、右臂 6 个关节、右夹爪）。不提供 RoboDojo 的 `extra_info["detailed_instruction"]`：它的末尾是任务的评分细则，而 policy 看不到任何计分数据 |
| 指令 | 由环境按 episode 抽取；与语言相关的任务会填入颜色、类别或目标物体 |
| 复位 | 关闭上一个场景，在下一个布局上重新启动仿真，与 RoboDojo 的评测循环一致；稳定场景的步数不计入 episode 的步数 |
| `hold()` / `idle_step()` | 发送当前的手臂关节和上一次的夹爪值（一次 `take_action`，所以 RoboDojo 也会计数） |
| `now()` | 物理步数 x 0.004 s |

## 环境

`hibench setup` 不会建这个环境。按下面的步骤手动搭建，之后
`hibench setup robodojo --check --name <env>` 会报告缺什么（见[安装套件](README.zh-CN.md#安装套件)）。其中
`task-assets` 一项数出有多少任务的评测布局，以及布局用到的物体、房间、材质和背景都在 `$ROBODOJO_ROOT/Assets` 下；
`hibench describe robodojo` 给出每个任务的 `assets`。

Python 3.11，Isaac Sim 5.1，CUDA 12.8 版 torch，以及 RoboDojo 自己的 Isaac Lab 和 cuRobo 分支。Isaac Sim 需要
RTX GPU。

1. 克隆 commit `c3af1ac6ad7302c0c09d17f4b050fd3a5c68c921` 的 RoboDojo 及其子模块（`third_party/IsaacLab`、
   `third_party/curobo`、`XPolicyLab`）。
2. 在一个全新的 Python 3.11 环境中，按 RoboDojo 的 `scripts/install.sh` 操作：从 cu128 索引安装 torch 2.7.0 /
   torchvision 0.22.0，从 `pypi.nvidia.com` 安装 `isaacsim[all,extscache]==5.1.0`，安装 Isaac Lab 分支（在
   `third_party/IsaacLab` 中运行 `./isaaclab.sh --install none`），以及 cuRobo 分支（在 `third_party/curobo` 中运行
   `pip install -e ".[cu12]" --no-build-isolation`）。
3. 安装 hiRobot，然后 `pip install -e '.[robodojo]'`，它会重新应用 RoboDojo 运行时固定的版本。
4. 从 [RoboDojo 数据集](https://huggingface.co/datasets/RoboDojo-Benchmark/RoboDojo) 把资产下载到 checkout 的
   `Assets/` 中（全部任务约 41 GB），例如
   `huggingface-cli download RoboDojo-Benchmark/RoboDojo --repo-type dataset --local-dir <checkout>`。
   然后在 checkout 中运行 `python utils/update_embodiment_config_path.py`。数据集只提供机器人的 `*_tmp.yml`
   模板，这个脚本会写出规划器配置（`Assets/Robots/<robot>/curobo.yml`），并填入 checkout 的绝对路径。checkout
   移动后需重新运行。
5. 用 `-o root=` 或 `$ROBODOJO_ROOT` 指向该 checkout，并设置 `OMNI_KIT_ACCEPT_EULA=YES`。

Isaac Sim 每个进程只允许一个仿真应用。驱动以无头模式启动它并开启相机，带上 RoboDojo 的 Kit 扩展和零延迟渲染设置，
在解释器退出时关闭它。RoboDojo 从 checkout 中导入自己的包，所以驱动在连接期间把 checkout 加入 `sys.path`，并把
工作目录切换到该 checkout。

## 状态

- 针对假环境的测试（`tests/test_robodojo.py`）；没有 checkout 时，真实仿真的冒烟测试会跳过。
- `idle` 冒烟测试已在真实仿真器中通过（`stack_bowls`，2 次试验，每次 5 步，布局集 0，RTX 4090；
  含 Isaac Sim 启动约 90 s）。
- 尚无模型基线。

RoboDojo 采用 MIT 许可证，Copyright (c) 2026 RoboDojo Contributors。
