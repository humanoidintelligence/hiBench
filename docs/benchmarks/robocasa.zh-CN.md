# RoboCasa GR-1

[English](./robocasa.md) | 简体中文

基准：`robocasa`。24 个 [RoboCasa GR-1 tabletop](https://github.com/robocasa/robocasa-gr1-tabletop-tasks)
任务：一台带手臂、腰部和灵巧手的 Fourier GR-1（robosuite 1.5），20 Hz。

## 协议

评测协议遵循 NVIDIA 的 GR00T RoboCasa 评测，已发表的 GR00T 数值就出自它（Isaac-GR00T
`examples/RoboCasa/README.md`：`--max_episode_steps 720 --n_episodes 50`；循环在
`gr00t/eval/simulation.py` 中）。

- **任务：** 24 个 `gr1_unified/*_GR1ArmsAndWaistFourierHands_Env` 任务，6 个 `pnp_close` 和 18 个
  `posttrain`。汇总按 `category` 分组。
- **试验：** 每个任务 50 次。试验 `k` 使用环境种子 `k`（见 `seed_mode`）。
- **步数预算：** 20 Hz 下 720 个环境步（36 s）。不使用环境自身的 horizon（1000）。
- **结束：** 环境一报告成功（`reward > 0`），episode 就结束。
- **仿真故障：** 如果 `env.step` 抛出异常（MuJoCo 不稳定、robosuite 的 `SimulationError`），episode
  以失败结束，`sim_fault` 指标为 1，下一次重置会重建环境。

GR00T 的评测使用 16 步的动作块，每次查询执行其中 8 步。在这里这是 policy 的事，不归基准管。

## 接口

| | |
|---|---|
| 动作 | `POSITION`：`joint_target` 存放 29 个绝对关节位置，按 GR00T 的分组顺序：左臂 7、右臂 7、左手 6、右手 6、腰部 3。手也是关节目标，所以没有 `Action.gripper` |
| `joint_pos` | 同样的 29 个关节，顺序相同，所以这个向量可以原样交给 GR00T 模型 |
| 图像 | `ego_view`，256x256 RGB，GR00T 的输入；不翻转 |
| 指令 | 与环境给出的一致，为 `"unlocked_waist: " + lang`；GR00T 训练时带着这个前缀。`extra["lang"]` 存放不带前缀的句子 |
| `hold()` / `idle_step()` | `hold()` 把测得的姿态设为 `idle_step()` 重复的指令；`idle_step()` 在上一条指令下推进一个 tick |
| `now()` | 自重置以来的 tick 数 / 20 Hz |

## 选项

`hibench run robocasa -o key=value`：

| 选项 | 默认值 | 含义 |
|---|---|---|
| `task_names` | 全部 24 个 | 要保留的任务名，逗号分隔；`--tasks` 照常按 id 选择 |
| `trials` | 50 | 每个任务的 episode 数 |
| `max_steps` | 720 | 步数预算 |
| `seed_mode` | `trial` | `trial`：只由试验种子决定场景。`groot`：GR00T 评测的播种方式，见下文 |

默认情况下，无论运行如何排序、拆分或续跑，试验 `k` 都会构建相同的场景：驱动在 `env.reset` 之前把
robosuite 自己的随机数生成器重置为 `default_rng(k)`，因为单靠 `env.reset(seed=k)`，场景生成器仍沿用构建时的状态继续运行。
`-o seed_mode=groot` 改用 GR00T 评测的播种方式（在构建环境时播种一次）。只在与已发表的 GR00T
数值比较时使用它：此时每个 episode 的场景取决于运行顺序，所以拆分或续跑的运行无法复现它。两种模式的结果不能合并。

`GrootRoboCasaEnv.reset` 还会给全局 `np.random` 播种，所以并行的 worker 必须是不同的进程。

## 环境

`hibench setup robocasa` 会建好这个环境、下载资源，最后跑一个很短的 `idle` 回合，
见[安装套件](README.zh-CN.md#安装套件)。本节下面是手动搭建的步骤。

Python 3.10，使用单独的环境。`robocasa` extra 中锁定的版本就是测试过的环境的版本：

- robocasa（robocasa-gr1-tabletop-tasks），commit `4840e671`；
- robosuite，commit `a071383d`（不是 v1.5.1 tag），在
  `robosuite/examples/third_party_controller/mink_controller.py` 中有一行本地修改：
  `from mink.exceptions import TargetNotSet`
  （[robocasa-gr1-tabletop-tasks issue #2](https://github.com/robocasa/robocasa-gr1-tabletop-tasks/issues/2)）。
  pip 无法应用这个修改，所以要手动修补检出目录；
- mujoco 3.2.6、numpy 1.26.4、gymnasium 1.0.0、mink 1.1.0、numba 0.58.1。

按 robocasa-gr1-tabletop-tasks 的 README 安装它，把 robosuite 检出到 `a071383d` 并打上补丁，然后安装
hiRobot 并执行 `pip install -e '.[robocasa]'`。extra 只固定上面那些 PyPI 上的包，robocasa 和 robosuite 用检出目录里的。
这些任务还需要 robocasa 的资源文件
（`python robocasa/scripts/download_tabletop_assets.py -y`）。

## 冒烟测试

```bash
MUJOCO_GL=egl hibench run robocasa --policy idle --trials 1 --tasks 0 -o max_steps=20
```

## 状态

- 有针对假环境的测试（`tests/test_robocasa.py`）；一个真实仿真的冒烟测试在未安装 robocasa 时跳过。
- `idle` 冒烟测试已在真实仿真器中通过（任务 0、1 和 21，20 步，每个 episode 约 0.3 到 0.4 s）。
- 还没有模型基线。
