# RoboTwin 2.0 与 DOMINO

[English](./robotwin.md) | 简体中文

基准：`robotwin` 和 `domino`。两者都运行在同一个驱动上，驱动的是 SAPIEN 中的双臂 aloha-agilex 机器人。

- [RoboTwin 2.0](#robotwin-20)
- [DOMINO](#domino)
- [接口](#接口)
- [环境](#环境)
- [状态](#状态)

## RoboTwin 2.0

[RoboTwin 2.0](https://github.com/RoboTwin-Platform/RoboTwin) 的 50 个双臂任务。评测协议沿用 RoboTwin
自己的评测（commit `ea8b2112` 的 `scripts/eval_policy_xpolicylab.py`，`eval_remote_policy`），RoboTwin 2.0
排行榜的数值即来自它。

- **任务：** `env_cfg/eval/all_tasks.yml` 中的 50 个任务，顺序与该文件一致。
- **设置：** `easy` 运行任务配置 `demo_clean`（整洁桌面，见过的指令）。`hard` 运行 `demo_randomized`
  （杂乱桌面，随机背景、光照和桌面高度，未见过的指令）；多数论文以 Hard 为主要结果。汇总按 `setting` 分组。
- **试验：** 每个任务 100 次。试验 `k` 运行从 100000 起、RoboTwin 专家（`play_once`）能解出的第 `k` 个种子。
  RoboTwin 在评测时运行专家来找出这些种子；hiBench 读取 vla-evaluation-harness 附带的列表
  （`src/vla_eval/benchmarks/robotwin/expert_seeds/`，Apache-2.0），每个种子带有 RoboTwin 为它抽取的
  见过与未见过的指令。驱动在 connect 时对照 checkout 检查这些列表的指纹（解析后的配置加上该任务的代码）。
- **步数预算：** 任务的 `step_lim`（`_eval_step_limit.yml`，400 到 1700 次 `take_action` 调用）。
- **结束：** RoboTwin 一报告成功，episode 即结束。

RoboTwin 的评测会跳过在第一个动作之前场景就已损坏的种子，转到下一个。hiBench 的种子列表是固定的，所以这样的
episode 判为失败。

选项（`hibench run robotwin -o key=value`）：

| 选项 | 默认值 | 含义 |
|---|---|---|
| `setting` | `easy` | `easy` 或 `hard` |
| `trials` | 100 | 每个任务的 episode 数，最多 100 |
| `max_steps` | 各任务自己的 | 所有任务统一使用的步数预算 |
| `root` | `$ROBOTWIN_ROOT` | RoboTwin 的 checkout |

末端执行器动作（RoboTwin 的 `take_action(..., "ee")`，16 维，由 CuRobo 规划）尚未提供；RoboTwin 发表的数值
使用关节动作。

```bash
ROBOTWIN_ROOT=/path/to/RoboTwin hibench run robotwin --policy idle --trials 1 --tasks 0 -o max_steps=20
```

## DOMINO

[DOMINO](https://github.com/H-EmbodVis/DOMINO) 是 RoboTwin 2.0 的动态物体分支（Apache-2.0）：35 个任务，
目标物体在桌面上移动。评测协议沿用 DOMINO 的固定 episode 评测（commit `9c94f2d3` 的 `script/eval_policy.py`，
带 `--episode_manifest`）。

- **任务：** `envs/*.py` 中的 35 个任务，按名字排序（DOMINO 没有评测任务列表）。
- **设置：** `easy` 运行 `demo_clean_dynamic`，`hard` 运行 `demo_random_dynamic`（杂乱桌面，随机背景、
  光照和桌面高度）。两者都使用动态等级 1 和系数 0.1，与附带的配置一致。
- **Episode：** 试验 `k` 是该任务 episode manifest 的第 `k` 项：`script/screen_episodes.py` 从 100000 起
  保留的专家能解出的种子，并带有移动物体保存下来的运动。DOMINO 默认的在线模式在评测时重新运行专家，可能接受
  其他种子（它的规划器是随机的）；manifest 把种子固定下来。
- **指令：** `unseen`，与 DOMINO 一样按 episode 抽取（DOMINO 的每个 policy 配置都设置
  `instruction_type: unseen`）。
- **试验：** 每个任务 100 次；条目更少的 manifest 会被拒绝。
- **步数预算：** 任务的 `step_lim`，与 RoboTwin 相同。
- **结束：** 成功时；移动物体在被抓住之前离开桌面时（判为失败）；或达到预算时。带抬起阈值的任务，如果成功时
  没有抬起，则判为失败。
- **指标：** `manipulation_score` 和 `route_completion`（0-100，DOMINO 的 `EvalMetricsTracker`）：路线完成度，
  物体离开过桌面时乘以 0.5，每碰到一个杂物乘以 0.8。

DOMINO 每次 policy 调用检查一次结束条件，一次调用可能包含多个动作。hiBench 看不到 policy 调用，在每个动作之后
检查；当 policy 每次调用只发送一个动作时，两者一致。

hiBench 不附带 manifest：它们是保存了仿真器 RNG 状态的 pickle 文件，与 DOMINO 的 checkout 绑定。先在 DOMINO
的 checkout 中生成它们：

```bash
python script/screen_episodes.py --task_name adjust_bottle --task_config demo_clean_dynamic --seed 0
```

这会写出 `eval_manifest/<task>/<config>/seed0.pkl` 和一份 `.json` 摘要。只有使用相同 checkout 和相同
manifest 的运行才可以比较。

选项（`hibench run domino -o key=value`）：

| 选项 | 默认值 | 含义 |
|---|---|---|
| `setting` | `easy` | `easy` 或 `hard` |
| `trials` | 100 | 每个任务的 episode 数 |
| `max_steps` | 各任务自己的 | 所有任务统一使用的步数预算 |
| `instruction` | `unseen` | `unseen` 或 `seen` |
| `root` | `$DOMINO_ROOT` | DOMINO 的 checkout |
| `manifest_dir` | `<root>/eval_manifest` | manifest 所在的位置 |
| `manifest_seed` | 0 | 筛选 manifest 时使用的 `--seed` |

```bash
DOMINO_ROOT=/path/to/DOMINO hibench run domino --policy idle --tasks 0 -o max_steps=20
```

## 接口

两个基准相同。

| | |
|---|---|
| 动作 | `POSITION`：`joint_target` 包含 12 个手臂关节（先左 `fl_joint1-6`，再右 `fr_joint1-6`）；`gripper["left"]` / `gripper["right"]` 为开合度，已是 hiRobot 的约定（`[0, 1]`，0 为闭合），原样传递。缺少的夹爪保持当前值 |
| 步 | 一次 `send_action` 即一次 `take_action(qpos, "qpos")`：RoboTwin 以 250 Hz 规划一条到目标的时间最优路径，并步进物理直到两臂都到达（规划失败时步进 50 个物理步）。一步覆盖的仿真时间长短不一；`step_lim` 计的是这些调用 |
| 图像 | `head_camera`、`left_camera`、`right_camera`（240x320，光线追踪），即 RoboTwin 评测发送的相机。渲染需要数秒，所以只在 policy 请求观测时才渲染 |
| 状态 | `joint_pos` 为 12 个手臂关节，`gripper` 为两个开合度，`ee_poses` 转换为 `[x, y, z, qx, qy, qz, qw]`，`extra["qpos"]` 为 RoboTwin 的 14 维 `joint_action.vector`（左 6 + 夹爪，右 6 + 夹爪） |
| 复位 | `setup_demo` 构建场景并让其稳定（2500 个物理步）；这些不计入 episode 的步数 |
| `hold()` / `idle_step()` | 发送当前的关节目标和夹爪值（一次 `take_action`，所以 RoboTwin 也会计数） |
| `now()` | 物理步数 x 1/250 s |

## 环境

`hibench setup` 不会建这个环境。按下面的步骤手动搭建，之后
`hibench setup robotwin --check --name <env>` 会报告缺什么（见[安装套件](README.zh-CN.md#安装套件)）。

RoboTwin 和 DOMINO 共用一个环境：Python 3.10，SAPIEN 3.0.0b1，加上 `robotwin` extra 中固定的版本。

1. 克隆 commit `ea8b21121ebb3cd201ff5b3fe361944ac94eda3f` 的 [RoboTwin](https://github.com/RoboTwin-Platform/RoboTwin)，
   按其 `scripts/_install.sh` 的步骤操作：sapien 和 mplib 的补丁，以及从源码构建 CuRobo v0.7.8。下载它的资产。
2. 安装 hiRobot，然后 `pip install -e '.[robotwin]'`。setuptools 需保持在 70 以下，因为 sapien 会导入
   `pkg_resources`。
3. 用 `-o root=` 或 `$ROBOTWIN_ROOT` 指向 RoboTwin 的 checkout。
4. 对于 DOMINO：克隆 `9c94f2d3` 的 [DOMINO](https://github.com/H-EmbodVis/DOMINO)，把 RoboTwin 的资产链接
   进去，用 `$DOMINO_ROOT` 指向它，并按上文筛选 manifest。

RoboTwin 按相对于其 checkout 的路径读取配置和资产，所以驱动在连接期间把工作目录切换到该 checkout。

## 状态

- 针对假环境的测试（`tests/test_robotwin.py`、`tests/test_domino.py`）；没有 checkout 时，真实仿真的冒烟测试会
  跳过。
- `idle` 冒烟测试已在真实仿真器中通过：RoboTwin Easy 和 Hard，以及使用本地筛选的 manifest 的 DOMINO。
- 尚无模型基线。

RoboTwin 采用 MIT 许可证，Copyright (c) 2025 Tianxing Chen。DOMINO 采用 Apache-2.0 许可证。
