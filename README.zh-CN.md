# hiBench: A Unified Benchmark Layer for Evaluating Robot Policies

<div align="center">

<img src="assets/hi_logo.jpg" width="100" alt="Hi logo">

**Author:** [The Humanoid Intelligence Team](https://humanoidintelligence.github.io)

[OpenMOSS Group](https://openmoss.ai) / [Shanghai Innovation Institute](https://www.sii.edu.cn/) / [Fudan University](https://www.fudan.edu.cn/en/)

[English](./README.md) | **简体中文** · **文档：** [基准](docs/benchmarks/README.zh-CN.md) · [API 参考](docs/api.zh-CN.md) · [更新日志](CHANGELOG.zh-CN.md) · [贡献指南](CONTRIBUTING.zh-CN.md)

<!-- gallery:start -->
<table>
  <tr>
    <td align="center"><a href="docs/benchmarks/libero.zh-CN.md#libero-系列"><img src="assets/benchmarks/libero.jpg" width="150" alt="LIBERO series: LIBERO, LIBERO-Plus, LIBERO-PRO, VLA-Arena"><br><sub><b>LIBERO series</b></sub></a></td>
    <td align="center"><a href="docs/benchmarks/vla_eval.zh-CN.md#robocasa"><img src="assets/benchmarks/robocasa_panda.jpg" width="150" alt="RoboCasa series: RoboCasa v0.2 (PandaOmron), RoboCasa GR-1, RoboCasa365"><br><sub><b>RoboCasa series</b></sub></a></td>
    <td align="center"><a href="docs/benchmarks/robotwin.zh-CN.md"><img src="assets/benchmarks/robotwin.jpg" width="150" alt="RoboTwin 2.0 series: RoboTwin 2.0, DOMINO"><br><sub><b>RoboTwin 2.0 series</b></sub></a></td>
    <td align="center"><a href="docs/benchmarks/robodojo.zh-CN.md"><img src="assets/benchmarks/robodojo.jpg" width="150" alt="RoboDojo"><br><sub><b>RoboDojo</b></sub></a></td>
    <td align="center"><a href="docs/benchmarks/vla_eval.zh-CN.md"><img src="assets/benchmarks/vla_eval.jpg" width="150" alt="vla-evaluation-harness"><br><sub><b>vla-evaluation-harness</b></sub></a></td>
  </tr>
  <tr>
    <td align="center"><a href="docs/benchmarks/handson.zh-CN.md"><img src="assets/benchmarks/handson.jpg" width="150" alt="HandsOn: bimanual ROKAE AR5 arms with Wuji dexterous hands"><br><sub><b>HandsOn</b></sub></a></td>
    <td align="center"><a href="docs/benchmarks/egobench.zh-CN.md"><img src="assets/benchmarks/egobench.jpg" width="150" alt="EgoBench"><br><sub><b>EgoBench</b></sub></a></td>
    <td align="center"><a href="docs/benchmarks/simple.zh-CN.md"><img src="assets/benchmarks/simple.jpg" width="150" alt="SIMPLE G1"><br><sub><b>SIMPLE G1</b></sub></a></td>
    <td align="center"><a href="docs/benchmarks/locomanilab.zh-CN.md"><img src="assets/benchmarks/locomanilab.jpg" width="150" alt="LocoManiLab: Unitree G1 loco-manipulation under a whole-body controller"><br><sub><b>LocoManiLab</b></sub></a></td>
    <td align="center"><a href="docs/benchmarks/vln_ce.zh-CN.md"><img src="assets/benchmarks/vln_ce.jpg" width="150" alt="VLN-CE"><br><sub><b>VLN-CE</b></sub></a></td>
  </tr>
</table>
<!-- gallery:end -->

</div>

<!-- toc -->

<details>
<summary><b>目录</b></summary>

- [简介](#简介)
- [支持的基准](#支持的基准)
- [快速开始](#快速开始)
  - [不用仿真器](#不用仿真器)
  - [在 Python 中使用](#在-python-中使用)
  - [在仿真器套件上运行](#在仿真器套件上运行)
  - [长时间运行：续跑和拆分](#长时间运行续跑和拆分)
- [架构](#架构)
- [仓库结构](#仓库结构)
- [编写 policy](#编写-policy)
- [添加新基准](#添加新基准)
- [联系方式](#联系方式)
- [引用](#引用)
- [致谢](#致谢)
- [许可证](#许可证)

</details>

<!-- /toc -->

## 简介

hiBench 在仿真和真机上评测一个机器人系统，给出能在不同系统、不同运行之间比较的分数。一个基准套件按它已发表的评测代码
固定任务、试验次数、每次试验的种子，以及步数和时间预算。hiBench 交给被评测系统的是一个普通的
[hiRobot](https://github.com/humanoidintelligence/hiRobot) `Robot`，它包着仿真场景（或系统自己的真机）。这个机器人执行
评测协议并记分，其余一切由系统自己决定。

- **基准掌管协议。** `Benchmark` 列出任务，把每个任务的场景构建成一个仿真的 hiRobot 驱动，并选定每次试验的种子和预算。
- **评测器掌管分数。** 系统驱动的机器人是一个 `Evaluator`。它强制使用协议的种子、计步、锁存成功，并在 episode 结束后拒绝
  命令。系统对自己这个 episode 的说法记录在判定结果旁边，从不计分。
- **系统是一个插件。** `Policy` 在交给它的机器人上跑一个 episode。它看到的是一个普通的 `hirobot.Robot`，没有任何基准 API，
  所以为真机写的 policy 不用改就能在基准上跑。其他包里的 policy 通过 entry point 注册；hiBench 唯一的依赖是 hiRobot。
- **结果可以合并、可以检验。** 每次运行在每个 episode 结束时写一行 JSON，所以崩溃的运行能从停下的地方续跑。拆分一个套件的
  多个 worker 合并成一份汇总，来自不同运行的部分会被拒绝。每个成功率都附带 95% 置信区间。
- **仿真和真机，同一种结果格式。** 真机套件使用系统自己的机器人，用墙钟时间限制 episode，并由基准的 `judge`（例如一名
  操作员）给出判定，所以两者产出同样的汇总文件。

hiBench 为 agent 和人形机器人而建。被评测的系统可以是每步发一个动作的 VLA 模型，也可以是观察、规划、调用技能和工具、一个
决策要花很多个控制周期的 LLM agent；两者按同样的方式计分。套件以人形任务为主（全身控制、移动操作、灵巧手），也覆盖标准的
机械臂基准。

> [!NOTE]
> **配套项目。** [hiRobot](https://github.com/humanoidintelligence/hiRobot)（机器人接口）、
> [hiWBC](https://github.com/humanoidintelligence/hiWBC)（全身控制）、[hiVLA](https://github.com/humanoidintelligence/hiVLA)
> （VLA 模型服务）和 [hiAgent](https://github.com/humanoidintelligence/hiAgent)（把各种 agent 放在同一个接口后面，工具走
> MCP）共同组成机器人系统。hiBench 是这个系统的考场和裁判。它只建立在 hiRobot 的 `Robot` 接口约定之上，其他项目都不依赖它。

> [!WARNING]
> **状态：早期开发阶段。** API 不稳定，可能会变。内置的 `reach` 套件和 `idle` policy 用来检验各项接口约定。仿真器套件能在
> 仿真中运行，但还没有模型基线；面向 hiVLA 和 hiAgent 的 policy 正在添加。
>
> **真机安全。** 软件控制的机器人可能伤人，也可能损坏自己。在硬件上运行前，请仔细阅读本仓库，以及 hiRobot 中你的机器人的
> [设置指南](https://github.com/humanoidintelligence/hiRobot/tree/main/docs/setup)。
> 先在仿真中调试到能用，再一步步转到真机：先只读，再把机器人吊在龙门架上用低增益运行，急停开关放在手边，机器人够得着的
> 范围内不要有人。

## 支持的基准

| 名称 | 类型 | 套件 | 指南 |
| --- | --- | --- | --- |
| `reach` | 玩具 | 无依赖的测试用玩具套件 | [reach.zh-CN.md](docs/benchmarks/reach.zh-CN.md) |
| `metaworld` | 单臂 | Meta-World MT50（Sawyer，50 个任务） | [metaworld.zh-CN.md](docs/benchmarks/metaworld.zh-CN.md) |
| `libero` | 单臂 | LIBERO spatial / object / goal / 10 / 90（Franka） | [libero.zh-CN.md](docs/benchmarks/libero.zh-CN.md) |
| `libero_plus` | 单臂 | LIBERO-Plus，4 个套件约 1 万个扰动变体（经 `vla_eval`） | [vla_eval.zh-CN.md](docs/benchmarks/vla_eval.zh-CN.md) |
| `libero_pro` | 单臂 | LIBERO-PRO，物体替换 / OOD 套件，10 个任务 x 50（经 `vla_eval`） | [vla_eval.zh-CN.md](docs/benchmarks/vla_eval.zh-CN.md) |
| `libero_mem` | 单臂 | LIBERO-Mem，10 个依赖记忆的任务 x 50（经 `vla_eval`） | [vla_eval.zh-CN.md](docs/benchmarks/vla_eval.zh-CN.md) |
| `vla_arena` | 单臂 | VLA-Arena，170 个 Franka 任务（11 个子套件 x 3 个难度） | [vla_arena.zh-CN.md](docs/benchmarks/vla_arena.zh-CN.md) |
| `robotwin` | 双臂 | RoboTwin 2.0，50 个双臂任务，Easy / Hard | [robotwin.zh-CN.md](docs/benchmarks/robotwin.zh-CN.md) |
| `domino` | 双臂 | DOMINO，基于 RoboTwin 2.0 的 35 个动态物体任务 | [robotwin.zh-CN.md#domino](docs/benchmarks/robotwin.zh-CN.md#domino) |
| `robodojo` | 双臂 | RoboDojo，5 个能力维度的 54 个双臂任务（2 x ARX X5） | [robodojo.zh-CN.md](docs/benchmarks/robodojo.zh-CN.md) |
| `adroit` | 灵巧手 | Adroit 灵巧手：pen、door、hammer | [adroit.zh-CN.md](docs/benchmarks/adroit.zh-CN.md) |
| `handson` | 双臂灵巧手 | HandsOn，66 个双臂灵巧操作任务，Core-50 + Transfer-16（ROKAE AR5 + Wuji 灵巧手） | [handson.zh-CN.md](docs/benchmarks/handson.zh-CN.md) |
| `robocasa` | 人形 | RoboCasa GR-1 桌面任务，24 个（Fourier GR-1） | [robocasa.zh-CN.md](docs/benchmarks/robocasa.zh-CN.md) |
| `simple` | 人形 | SIMPLE G1 全身 Teleop，12 个任务 | [simple.zh-CN.md](docs/benchmarks/simple.zh-CN.md) |
| `egobench` | 人形 | EgoBench，12 个任务（Unitree H1 + Inspire 手） | [egobench.zh-CN.md](docs/benchmarks/egobench.zh-CN.md) |
| `bigym` | 人形 | BiGym 2.0，20 个移动操作任务（Unitree G1 + GR00T-WBC 下半身） | [bigym.zh-CN.md](docs/benchmarks/bigym.zh-CN.md) |
| `locomanilab` | 人形 | LocoManiLab，234 个移动操作任务（Unitree G1 + SONIC / HEFT / AMO 全身控制器） | [locomanilab.zh-CN.md](docs/benchmarks/locomanilab.zh-CN.md) |
| `robocasa365` | 移动操作臂 | RoboCasa365 target50，50 个移动操作厨房任务（PandaOmron） | [robocasa365.zh-CN.md](docs/benchmarks/robocasa365.zh-CN.md) |
| `vln_ce` | 导航 | VLN-CE R2R / RxR 导航 | [vln_ce.zh-CN.md](docs/benchmarks/vln_ce.zh-CN.md) |
| `vla_eval` | 单臂、移动操作臂 | vla-evaluation-harness 的仿真器：SimplerEnv、LIBERO 系列、RoboCasa v0.2（PandaOmron）、CALVIN | [vla_eval.zh-CN.md](docs/benchmarks/vla_eval.zh-CN.md) |

每个套件都有针对假仿真器的测试，还没有任何套件有模型基线。
BiGym 2.0 的页面列出了论文在 9 个任务上发表的成功率（[Table II](docs/benchmarks/bigym.zh-CN.md#已发表的数字)），可以拿来对照。
[docs/benchmarks/](docs/benchmarks/README.zh-CN.md) 中有每个套件的状态、它们共用的安装步骤，以及所有套件通用的选项。

## 快速开始

hiBench 需要 Python 3.9 或更高版本。核心依赖 numpy 和 hiRobot 0.0.9 或更高版本（`Evaluator.idle_step()` 需要）。
hiRobot 不在 PyPI 上，先从它的仓库安装。

```bash
pip install 'hirobot @ git+https://github.com/humanoidintelligence/hiRobot.git'
git clone https://github.com/humanoidintelligence/hiBench.git && cd hiBench
pip install -e .                 # 核心：接口约定、runner、CLI、reach 套件
# extras：每个仿真器套件一个（见 docs/benchmarks/）· dev（pytest、ruff）
pip install -e '.[dev]' && python -m pytest   # 不需要仿真器、GPU 或网络
```

### 不用仿真器

内置的 `reach` 套件除核心外什么都不需要。列出基准、policy，以及一个基准的任务：

```bash
hibench list                       # reach
hibench policies                   # idle
hibench tasks reach -o trials=2
```

在一个基准上运行一个 policy。`-o` 设置基准选项，`-p` 设置 policy 选项。`idle` policy 保持初始姿态，所以每个 episode 都会
用完步数预算；不用模型就能用它检查一个套件的接线。

```bash
hibench run reach --policy idle -o max_steps=10 --out run.json
```

它为每个 episode 打印一行（`task 0 trial 0 seed=0 success=False ended=max_steps steps=10 ...`），然后打印每个任务的成功率
及其 95% 区间，以及套件的微平均和宏平均。

### 在 Python 中使用

```python
from hibench import Policy, make_benchmark, run_benchmark
from hirobot import Action, ControlMode

def act(obs, episode):
    return Action(mode=ControlMode.POSITION, joint_target=obs.extra["goal"])

result = run_benchmark(make_benchmark("reach", trials=3), Policy(act=act))
print(f"{result.success_rate:.0%} over {result.num_episodes} episodes")   # 100% over 9 episodes
```

### 在仿真器套件上运行

各仿真器的 SDK 互相冲突（robosuite 版本、固定的 Python 版本），所以每个仿真器套件是一个以套件命名的 extra，和 hiRobot、
hiBench 一起装进它自己的环境。导入 hiBench 或列出基准都不需要仿真器：套件只在构建场景时才导入 SDK。套件页面列出了它的环境，
之后同样的 `idle` 检查就能在它上面跑：

```bash
pip install -e '.[metaworld]'      # 在该套件自己的环境中
MUJOCO_GL=egl hibench run metaworld --policy idle --trials 1 --tasks 0 -o max_steps=20
```

### 长时间运行：续跑和拆分

每次运行在每个 episode 结束时追加一行 JSON，写到 `--out run.json` 旁边的 `run.episodes.jsonl`（或 `--episodes PATH`）。
崩溃后，用 `--resume` 重新运行同一条命令：它检查日志是否来自同一次运行，并跳过已经记录的 episode。不加 `--resume` 重跑时会
停下来，不会覆盖日志。

`--tasks` 接受 id 和范围（`0,3,5-9`），所以多个 worker 可以各跑套件的一部分。`hibench merge` 合并它们的汇总，并拒绝选项、
policy 或协议版本不同的部分：

```bash
hibench run reach --policy idle -o max_steps=10 --tasks 0-1 --out w0.json
hibench run reach --policy idle -o max_steps=10 --tasks 2 --out w1.json
hibench merge w0.json w1.json --wall-s 60 --out summary.json
```

单独一部分报告 `partial (2/3 tasks complete)` 而不是平均值；合并后的汇总才有套件的平均值。episode 日志的格式和合并规则见
[docs/api.zh-CN.md](docs/api.zh-CN.md#episode-日志与续跑)。

## 架构

![hiBench architecture. Inside hiBench: a Benchmark (tasks, trials, seeds, step and time budgets, make_robot, judge, version) builds an env driver per task, one hiRobot Robot per suite, listed by embodiment: the toy reach, single arm (metaworld, libero, vla_arena), dual arm (robotwin, domino, robodojo), hand (adroit), humanoid (robocasa, simple, egobench), navigation (vln_ce) and the bridge vla_eval for SimplerEnv and the LIBERO family, over their simulators. run_benchmark wraps the driver in an Evaluator, a hiRobot Layer that forces the seed, counts steps, times the episode, latches success and ends the episode. The Evaluator and judge give the verdict, which goes into a SuiteResult, the episode log and the JSON summary that hibench merge combines. On the other side, the system under evaluation: a Policy that drives the Evaluator as a plain Robot, for example a VLA policy talking to hiVLA over the network, or a planned agent policy on hiAgent; for real-robot suites the policy supplies its own robot. The policy's SelfReport is recorded, never scored.](assets/architecture.png)

hiBench 位于它所评测的机器人系统之外。`Benchmark` 为每个任务构建一个仿真的 hiRobot 驱动。`run_benchmark` 把它包进一个
`Evaluator`，交给 `Policy`，后者把它当作普通的 `Robot` 来驱动。判定结果来自评测器和基准的 `judge`，写进 `SuiteResult`、
episode 日志和 JSON 汇总。hiBench 从不导入 hiWBC、hiVLA 或 hiAgent，有一个测试检查 `import hibench` 不加载任何模型客户端。
包装其中某个项目的 policy 放在它自己的模块里，只在运行时才导入它。

| 概念 | 职责 |
| --- | --- |
| `Task` | 套件中的一个任务：id、名称、指令、步数和时间预算、试验次数、汇总标签。 |
| `Benchmark` | 评测协议：`tasks()`、`make_robot(task)`、`episode_seed`、`max_steps`、`max_wall_s`、`judge`、它声明和测量的指标（`metrics()`、`episode_metrics`），以及它的 `version`。真机套件设 `provides_robot = False`。[详情](docs/api.zh-CN.md#benchmark)。 |
| `Evaluator` | 交给 policy 的机器人，是环境驱动之上的一个 `hirobot.Layer`。强制使用种子，episode 中途拒绝第二次 reset，计算动作和 idle 步数，锁存成功，报告 `done`，并在 episode 结束后用 `EpisodeOver` 拒绝命令。[详情](docs/api.zh-CN.md#evaluator)。 |
| `Policy` | 被评测的系统：`rollout(robot, episode)` 运行一个 episode，可以返回一个 `SelfReport`，它只被记录、从不计分。真机套件中由 `robot()` 提供它自己的机器人。[详情](docs/api.zh-CN.md#policy)。 |
| `run_benchmark` | 运行选定的任务和试验，返回 `SuiteResult`：每个任务一个评测器，每次试验依次 `begin`、`rollout`、`finish`、`judge`。可以从 episode 日志续跑；设了 `continue_on_error` 时，把抛出异常的 policy 记为 `ended = "error"`。[详情](docs/api.zh-CN.md#run_benchmark)。 |
| `SuiteResult` | 每个任务和每个 episode 的结果；套件和每个标签分组的微平均、宏平均及其 95% 区间，有部分没跑完时为 `None`；以及标识这次运行的 `meta`。`merge` 合并拆分同一次运行的多个 worker。[详情](docs/api.zh-CN.md#结果)。 |

policy 在它自己的线程上驱动评测器。robosuite 等仿真器把 GL 上下文绑定到创建场景的线程，所以评测器把 connect、reset、step 和
disconnect 留给 policy，自己只做检查。

## 仓库结构

<details>
<summary><b>展开目录树</b></summary>

```
hiBench/
├── src/hibench/
│   ├── types.py        # Task / Episode / SelfReport / EpisodeRecord / TaskResult / SuiteResult
│   ├── benchmark.py    # Benchmark 接口约定
│   ├── evaluator.py    # Evaluator、EpisodeOver、ProtocolError
│   ├── policy.py       # Policy 接口约定及其默认的 act 循环
│   ├── policies.py     # IdlePolicy（idle）
│   ├── registry.py     # 基准和 policy 注册表，entry point 发现
│   ├── runner.py       # run_benchmark、运行的 spec / meta、任务 id 解析
│   ├── episodes.py     # 每个 episode 一行的 JSONL 日志，续跑
│   ├── stats.py        # Wilson 和分层置信区间
│   ├── cli.py          # hibench list / policies / tasks / run / merge
│   └── benchmarks/
│       ├── reach.py    # 无依赖的测试套件
│       ├── metaworld/  # Meta-World MT50
│       ├── libero/     # LIBERO（5 个子套件，Franka，robosuite 1.4）
│       ├── vla_arena/  # VLA-Arena（170 个 Franka 任务，11 个子套件 x 3 个难度）
│       ├── robotwin/   # RoboTwin 2.0（50 个双臂任务，Easy / Hard）和 DOMINO（35 个动态任务）
│       ├── robodojo/   # RoboDojo（54 个双臂任务，Isaac Sim 5.1）
│       ├── adroit/     # Adroit 灵巧手（DP3 / D4RL 协议）
│       ├── handson/    # HandsOn（66 个双臂灵巧操作任务，Isaac Sim 5.1）
│       ├── robocasa/   # RoboCasa GR-1 桌面任务（24 个）
│       ├── simple/     # SIMPLE G1 全身 Teleop（12 个任务）
│       ├── egobench/   # EgoBench（Unitree H1 + Inspire 手，Isaac Lab）
│       ├── bigym/      # BiGym 2.0（Unitree G1，20 个任务，MuJoCo）
│       ├── locomanilab/ # LocoManiLab（Unitree G1，234 个任务，robosuite + WBC）
│       ├── robocasa365/ # RoboCasa365 target50（50 个 PandaOmron 厨房任务）
│       ├── vln_ce/     # VLN-CE（R2R-CE、RxR-CE），habitat-sim 0.1.7
│       └── vla_eval/   # 接到 vla-evaluation-harness 仿真器的桥
├── docs/               # API 参考，每个基准套件一篇页面
└── tests/              # pytest 测试集；不需要仿真器、GPU 或网络
```

</details>

## 编写 policy

1. **继承 `Policy`**，实现 `act(observation, episode) -> Action`，或者把 `act=` 传给 `Policy`。默认的
   `rollout(robot, episode)` 先 connect、reset，然后每个观测发一个动作，直到 `robot.done`（或某条命令抛出 `EpisodeOver`），
   最后 disconnect；它不控制节奏，所以面向真机的 policy 要自己控制节奏。不是逐步出动作的系统（agent、真机栈）改为覆盖
   `rollout`。把 `robot` 当作任意一个 hiRobot 机器人；`episode` 带有指令、种子和预算。
2. **每个任务的驱动调用都在同一个线程上**：调用 `rollout` 的线程，或 policy 自己持有的一个线程。
3. **在你的包中注册它**：
   ```toml
   [project.entry-points."hibench.policies"]
   mypolicy = "mypkg.bench:MyPolicy"
   ```
   `hibench run -p key=value` 给的选项作为关键字参数传入。它们被记为这次运行的身份，所以把标识模型的东西（checkpoint
   路径或哈希）作为一个选项。

episode 期间机器人允许和拒绝什么，见 API 参考中的 [Policy](docs/api.zh-CN.md#policy) 和
[Evaluator](docs/api.zh-CN.md#evaluator)。

## 添加新基准

> [!TIP]
> **欢迎提交 pull request。** 一个新套件、一个对照已发表数值检查过的移植，或对某个协议的修正，都让机器人评测离"分数能在
> 论文之间比较"更近一步。提交 pull request 前，请阅读 [CONTRIBUTING.zh-CN.md](CONTRIBUTING.zh-CN.md)：每类改动需要什么。

一个套件就是一个描述场景的 hiRobot 驱动，加一个描述协议的 `Benchmark` 子类，按名称注册，仿真器 SDK 作为 extra，并有一个
不需要它也能跑的测试。[docs/benchmarks/](docs/benchmarks/README.zh-CN.md#添加基准) 中有具体步骤、各套件共用的选项名，以及
怎样对照已发表的数值检查一个套件；API 参考中的 [Benchmark](docs/api.zh-CN.md#benchmark) 列出了所有钩子。

## 联系方式

- [Peng Li](https://artpli.github.io)：pengli.ds [at] gmail.com

## 引用

如果你在研究中使用了 hiBench，请引用：

```bibtex
@misc{hibench,
  title  = {hiBench: A Unified Benchmark Layer for Evaluating Robot Policies},
  author = {Li, Peng and Zhang, Yifei and Qiu, Xipeng},
  year   = {2026},
  url    = {https://github.com/humanoidintelligence/hiBench}
}
```

报告某个套件上的分数时，也请引用该套件自己的论文。

## 致谢

每个套件的协议都遵循它已发表数值所出自的评测代码，[docs/benchmarks/](docs/benchmarks/README.zh-CN.md) 下的页面写明了仓库和
提交：[Meta-World](https://github.com/Farama-Foundation/Metaworld) 配 starVLA 的 MT50 客户端、
[LIBERO](https://github.com/Lifelong-Robot-Learning/LIBERO) 配 openpi 的客户端、
[VLA-Arena](https://github.com/PKU-Alignment/VLA-Arena)、[RoboTwin 2.0](https://github.com/RoboTwin-Platform/RoboTwin)、
[DOMINO](https://github.com/H-EmbodVis/DOMINO)、
[RoboDojo](https://github.com/RoboDojo-Benchmark/RoboDojo)、Adroit 配 DP3 的 runner 和 D4RL、
[HandsOn](https://github.com/TsinghuaC3I/HandsOn)配其 `handson-eval-v1` 协议、
[RoboCasa GR-1 桌面任务](https://github.com/robocasa/robocasa-gr1-tabletop-tasks)配 GR00T 的评测、
[SIMPLE](https://github.com/USC-PSI-Lab/SIMPLE)、
[Ego Humanoid Manipulation Benchmark](https://github.com/quincy-u/Ego_Humanoid_Manipulation_Benchmark) 配 EgoVLA 的评测、
[BiGym 2.0](https://github.com/swirl-uk/BiGym2)、
[LocoManiLab](https://github.com/Gamma-Robot/LocoManiLab)、
[RoboCasa365](https://github.com/robocasa/robocasa)、[VLN-CE](https://github.com/jacobkrantz/VLN-CE) 和
[vla-evaluation-harness](https://github.com/allenai/vla-evaluation-harness)。VLA-Arena 的任务表由 VLA-Arena（Apache-2.0）
生成，RoboDojo 的任务表由 RoboDojo（MIT，Copyright (c) 2026 RoboDojo Contributors）生成，Meta-World 的指令来自 starVLA（MIT），EgoBench 的初始姿态来自 EgoVLA（MIT，Copyright (c) 2025 The EgoVLA Project
Developers），HandsOn 的任务表、预算和公开评测种子来自 HandsOn（MIT，TsinghuaC3I）。上方图集中的 EgoBench 图块裁自 EgoVLA 的预告图（同一许可证）。RoboCasa 系列图块渲染自
[RoboCasa](https://github.com/robocasa/robocasa) v0.2 的场景和物体（资产为 CC BY 4.0，the RoboCasa Team）。LocoManiLab 图块中是
[MolmoSpaces](https://huggingface.co/datasets/allenai/molmospaces) 转换的 [AI2-THOR](https://ai2thor.allenai.org/) iTHOR FloorPlan13 厨房（CC BY 4.0，Allen Institute for AI）。HandsOn 图块中的积木是
HandsOn 随附的 [CurlyFryWhy](https://sketchfab.com/CurlyFryWhy) 的作品
"[Old Fashioned Wooden Blocks](https://sketchfab.com/3d-models/old-fashioned-wooden-blocks-8331752cf38243638b0681f5ea230c28)"，以 [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) 授权。

## 许可证

hiBench 以 [Apache License 2.0](LICENSE) 发布。每个基准保留其仿真器和资源文件自己的许可证，hiBench 不分发它们。
