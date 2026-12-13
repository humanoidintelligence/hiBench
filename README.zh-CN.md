# 👋 hiBench：评测机器人策略的统一基准层

<div align="center">

**作者：**[人形智能小组](https://humanoidintelligence.github.io)

[OpenMOSS](https://openmoss.ai) / [上海创智学院](https://www.sii.edu.cn/) / [复旦大学](https://www.fudan.edu.cn/)

[English](./README.md) | **简体中文** · **文档：** [基准](docs/benchmarks/README.zh-CN.md) · [入门](docs/getting_started.zh-CN.md) · [架构](docs/architecture.zh-CN.md) · [API 参考](docs/api.zh-CN.md) · [更新日志](CHANGELOG.zh-CN.md) · [贡献指南](CONTRIBUTING.zh-CN.md)

**配套项目：** [hiRobot](https://github.com/humanoidintelligence/hiRobot) · [hiWBC](https://github.com/humanoidintelligence/hiWBC) · [hiVLA](https://github.com/humanoidintelligence/hiVLA) · [hiAgent](https://github.com/humanoidintelligence/hiAgent)

<!-- gallery:start -->
<table>
  <tr>
    <td align="center"><a href="docs/benchmarks/libero.zh-CN.md#libero-系列"><img src="assets/benchmarks/libero.jpg" width="150" alt="LIBERO series: LIBERO, LIBERO-Plus, LIBERO-PRO, VLA-Arena"><br><sub><b>LIBERO series</b></sub></a></td>
    <td align="center"><a href="docs/benchmarks/vla_eval.zh-CN.md#robocasa"><img src="assets/benchmarks/robocasa_panda.jpg" width="150" alt="RoboCasa series: RoboCasa v0.2 (PandaOmron), RoboCasa GR-1, RoboCasa365"><br><sub><b>RoboCasa series</b></sub></a></td>
    <td align="center"><a href="docs/benchmarks/robotwin.zh-CN.md"><img src="assets/benchmarks/robotwin.jpg" width="150" alt="RoboTwin series: RoboTwin 2.0, DOMINO"><br><sub><b>RoboTwin series</b></sub></a></td>
    <td align="center"><a href="docs/benchmarks/robodojo.zh-CN.md"><img src="assets/benchmarks/robodojo.jpg" width="150" alt="RoboDojo"><br><sub><b>RoboDojo</b></sub></a></td>
    <td align="center"><a href="docs/benchmarks/behavior.zh-CN.md"><img src="assets/benchmarks/behavior.jpg" width="150" alt="BEHAVIOR-1K: Galaxea R1Pro household tasks"><br><sub><b>BEHAVIOR</b></sub></a></td>
  </tr>
  <tr>
    <td align="center"><a href="docs/benchmarks/handson.zh-CN.md"><img src="assets/benchmarks/handson.jpg" width="150" alt="HandsOn: bimanual ROKAE AR5 arms with Wuji dexterous hands"><br><sub><b>HandsOn</b></sub></a></td>
    <td align="center"><a href="docs/benchmarks/simple.zh-CN.md"><img src="assets/benchmarks/simple.jpg" width="150" alt="SIMPLE"><br><sub><b>SIMPLE</b></sub></a></td>
    <td align="center"><a href="docs/benchmarks/locomanilab.zh-CN.md"><img src="assets/benchmarks/locomanilab.jpg" width="150" alt="LocoManiLab: Unitree G1 loco-manipulation under a whole-body controller"><br><sub><b>LocoManiLab</b></sub></a></td>
    <td align="center"><a href="docs/benchmarks/humanoiddojo.zh-CN.md"><img src="assets/benchmarks/humanoiddojo.jpg" width="150" alt="HumanoidDojo: Unitree G1 loco-manipulation in four scenes"><br><sub><b>HumanoidDojo</b></sub></a></td>
    <td align="center"><a href="docs/benchmarks/README.zh-CN.md#套件"><img src="assets/benchmarks/more.jpg" width="150" alt="全部基准"><br><sub><b>查看全部 →</b></sub></a></td>
  </tr>
</table>
<!-- gallery:end -->

</div>

<!-- toc -->

<details>
<summary><b>目录</b></summary>

- [简介](#简介)
- [架构](#架构)
- [统一接口](#统一接口)
- [支持的基准](#支持的基准)
- [仓库结构](#仓库结构)
- [快速开始](#快速开始)
- [下一步](#下一步)
- [联系方式](#联系方式)
- [引用](#引用)
- [致谢](#致谢)
- [许可证](#许可证)

</details>

<!-- /toc -->

## 简介

hiBench 按每个基准已发表的协议，评测一个机器人系统（**VLA 模型或 LLM agent，在仿真或真机上**），给出能在不同系统、不同运行
之间比较的分数。被评测的系统驱动一个普通的 [hiRobot](https://github.com/humanoidintelligence/hiRobot) `Robot`；这个机器人
执行评测协议并记分。

- **一个评测层，多种基准**：不只机械臂，也有人形机器人。人形全身控制和移动操作套件（RoboCasa GR-1、SIMPLE、EgoBench、
  BiGym、LocoManiLab、LocoMan、HumanoidDojo）和单臂、双臂、灵巧手、移动操作、导航套件放在一起，每个都按它已发表的评测
  代码的协议运行。
- **策略和评测隔离**：policy 看到的是没有任何基准 API 的普通 `hirobot.Robot`，所以为真机写的代码不用改就能在基准上跑。
  这个机器人是一个 `Evaluator`，它强制使用种子、计步、锁存成功，并在 episode 结束后拒绝命令；判定由基准给出，系统对自己
  的说法只记录，从不计分。方法可以在自己的环境里作为服务运行，hiBench 只依赖 hiRobot。
- **原生 Agent 友好**：一个 `Policy` 跑完整个 episode，所以观察、规划、调用技能的 LLM agent，和每步发一个动作的 VLA 按
  同样的方式计分。
- **一键配置**：`hibench setup <suite>` 检查机器（GPU 和驱动、EGL / OSMesa / Vulkan、磁盘），建套件的 conda 环境，下载资源，
  最后跑一个很短的 `idle` 回合；`--check` 只报告缺什么。

> [!WARNING]
> **状态：早期开发阶段。** API 不稳定，可能会变。仿真器套件能在仿真中运行，但还没有模型基线。hiVLA 和 hiAgent 通过
> 它们仓库里的胶水脚本接入，目前各自只在 LIBERO 上跑过几个回合（agent 还没有成功的回合）。
>
> **真机安全。** 软件控制的机器人可能伤人，也可能损坏自己。在硬件上运行前，请仔细阅读本仓库，以及 hiRobot 中你的机器人的
> [设置指南](https://github.com/humanoidintelligence/hiRobot/tree/main/docs/setup)。
> 先在仿真中调试到能用，再一步步转到真机：先只读，再把机器人吊在龙门架上用低增益运行，急停开关放在手边，机器人够得着的
> 范围内不要有人。

## 架构

![hiBench architecture. Inside hiBench: a Benchmark (tasks, trials, seeds, step and time budgets, make_robot, judge, version) builds an env driver per task, one hiRobot Robot per suite, listed by embodiment: the toy reach, single arm (metaworld, libero, vla_arena, libero_plus, libero_pro, libero_mem), dual arm (robotwin, domino, robodojo), hand (adroit, handson), humanoid (robocasa, simple, egobench, bigym, locomanilab, locoman, humanoiddojo), mobile manipulation (robocasa365, behavior), navigation (vln_ce) and the bridge vla_eval for SimplerEnv and the LIBERO family, over their simulators. run_benchmark wraps the driver in an Evaluator, a hiRobot Layer that forces the seed, counts steps, times the episode, latches success and ends the episode. The Evaluator and judge give the verdict, which goes into a SuiteResult, the episode log and the JSON summary that hibench merge combines. On the other side, the system under evaluation: a Policy named by --policy file.py:Class that drives the Evaluator as a plain Robot, for example hiVLA's or hiAgent's glue script talking over the network to hivla serve or hiagent serve in the method's own environment; for real-robot suites the policy supplies its own robot. The policy's SelfReport is recorded, never scored.](assets/architecture.png)

`Benchmark` 为每个任务构建一个 hiRobot 驱动；`run_benchmark` 把它包进 `Evaluator`，`Policy` 把它当作普通的 `Robot`
驱动，判定由它和基准的 `judge` 给出。详见[架构](docs/architecture.zh-CN.md)。

## 统一接口

所有套件接同一种 policy，输出同一种结果格式，所以换 benchmark 只要换套件名。

| 组成 | 是什么 | 详见 |
|---|---|---|
| `Policy` | 被评测的系统。每步出一个动作的，给出 `act(observation, episode) -> Action`；要自己驱动整个 episode 的（agent、真机栈），覆盖 `rollout(robot, episode)`。它驱动的是普通的 `hirobot.Robot` | [API：Policy](docs/api.zh-CN.md#policy) |
| `--policy` | 注册名（`idle`）、`path/to/file.py:Class` 或 `pkg.module:Class`。在自己环境里运行的方法（hiVLA、hiAgent）是其仓库 `examples/benchmark/hibench_policy.py` 里的胶水脚本，连到它的服务（`-p endpoint=...`） | [方法在自己的环境里运行](docs/getting_started.zh-CN.md#方法在自己的环境里运行) |
| `hibench run <suite>` / `run_benchmark` | 按套件的协议跑每个任务的试验。`-o` 设置套件选项，`-p` 设置 policy 选项；`--tasks`、`--trials` 取一部分 | [API：CLI](docs/api.zh-CN.md#cli) |
| 结果 | `--out X.json` 写汇总：每个任务的成功率及 95% 区间、微平均和宏平均、报告分组、套件指标，以及这次运行是怎么产生的。`X.episodes.jsonl` 每个 episode 一行，供 `--resume` 续跑；`hibench merge` 合并多个 worker | [API：结果](docs/api.zh-CN.md#结果) |

## 支持的基准

| 类别 | 套件 |
|---|---|
| 玩具 | `reach`（无依赖） |
| 单臂 | `metaworld` · `libero` · `libero_plus` · `libero_pro` · `libero_mem` · `vla_arena` |
| 双臂 | `robotwin` · `domino` · `robodojo` |
| 灵巧手 | `adroit` · `handson` |
| 人形 | `robocasa` · `simple` · `egobench` · `bigym` · `locomanilab` · `locoman` · `humanoiddojo` |
| 移动操作 | `robocasa365` · `behavior` |
| 导航 | `vln_ce` |
| 桥接 | `vla_eval`：SimplerEnv、LIBERO、RoboCasa v0.2、CALVIN |

还没有套件有模型基线。每个套件的协议、extra、安装步骤和状态见[基准](docs/benchmarks/README.zh-CN.md)里它自己的页面。

## 仓库结构

<details>
<summary><b>展开目录树</b></summary>

```
hiBench/
├── src/hibench/
│   ├── types.py        # Task / Episode / SelfReport / EpisodeRecord / TaskResult / SuiteResult
│   ├── benchmark.py    # Benchmark 接口约定
│   ├── evaluator.py    # Evaluator、EpisodeOver、ProtocolError
│   ├── policy.py       # Policy 接口约定、默认的 act 循环、内置的 idle policy
│   ├── registry.py     # 基准和 policy 注册表，entry point 发现
│   ├── runner.py       # run_benchmark、运行的 spec / meta、任务 id 解析
│   ├── episodes.py     # 每个 episode 一行的 JSONL 日志，续跑
│   ├── stats.py        # Wilson 和分层置信区间
│   ├── cli.py          # hibench list / policies / tasks / run / merge / install / fetch / status / setup
│   ├── setup/          # hibench install / fetch / status / setup，读每个套件的 install.toml
│   └── benchmarks/
│       ├── reach.py    # 无依赖的测试套件
│       ├── metaworld/  # Meta-World MT50
│       ├── libero/     # LIBERO（5 个子套件，Franka，robosuite 1.4）
│       ├── libero_mem/ # LIBERO-Mem（10 个依赖记忆的 Franka 任务）
│       ├── libero_plus/ # LIBERO-Plus（10,030 个扰动变体，复用 LIBERO 驱动）
│       ├── libero_pro/ # LIBERO-PRO（扰动后的 LIBERO 套件，复用 LIBERO 驱动）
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
│       ├── locoman/    # LocoMan（Unitree G1，36 个任务，SONIC v1.1，MuJoCo）
│       ├── humanoiddojo/ # HumanoidDojo Main（Unitree G1，40 个任务，SONIC，MuJoCo + Isaac 渲染）
│       ├── robocasa365/ # RoboCasa365 target50（50 个 PandaOmron 厨房任务）
│       ├── behavior/   # BEHAVIOR Challenge 2026（100 个家务活动，R1Pro，Isaac Sim 5.1）
│       ├── vln_ce/     # VLN-CE（R2R-CE、RxR-CE），habitat-sim 0.1.7
│       └── vla_eval/   # 接到 vla-evaluation-harness 仿真器的桥
├── docs/
│   ├── getting_started.md  # README 之后：长时间运行、编写 policy、方法在自己的环境里运行
│   ├── architecture.md     # 分层、核心概念和这棵目录树
│   ├── api.md              # 公开 API 参考
│   └── benchmarks/         # 套件表、共用的安装步骤、每个套件一篇页面
├── examples/           # 复制就能跑的例子：一个 policy、方法仓库胶水模板、拆分加合并
└── tests/              # pytest 测试集；不需要仿真器、GPU 或网络
```

</details>

## 快速开始

**安装。** hiBench 需要 Python 3.9 或更高版本，以及 hiRobot 0.0.16 或更高版本；hiRobot 不在 PyPI 上，先从它的仓库安装。

```bash
pip install 'hirobot @ git+https://github.com/humanoidintelligence/hiRobot.git'
git clone https://github.com/humanoidintelligence/hiBench.git && cd hiBench
pip install -e .                 # 核心：接口约定、runner、CLI、reach 套件
# extras：每个仿真器套件一个（见 docs/benchmarks/）· dev（pytest、ruff）
pip install -e '.[dev]' && python -m pytest   # 不需要仿真器、GPU 或网络
```

仿真器套件用 `hibench setup <suite>`：检查机器、建套件的环境，最后跑一个很短的 `idle` 回合；`--check` 只报告缺什么
（[安装套件](docs/benchmarks/README.zh-CN.md#安装套件)）。

**不用仿真器。** 内置的 `reach` 套件除核心外什么都不需要。列出基准、policy，以及一个基准的任务：

```bash
hibench list                       # reach
hibench policies                   # idle
hibench tasks reach -o trials=2
```

在一个基准上运行一个 policy。`idle` policy 保持初始姿态，所以每个 episode 都会用完步数预算；不用模型就能用它检查一个
套件的接线。

```bash
hibench run reach --policy idle -o max_steps=10 --out run.json
```

它为每个 episode 打印一行，然后打印每个任务的成功率及其 95% 区间，以及套件的微平均和宏平均。

**在 Python 中使用。**

```python
from hibench import Policy, make_benchmark, run_benchmark
from hirobot import Action, ControlMode

def act(obs, episode):
    return Action(mode=ControlMode.POSITION, joint_target=obs.extra["goal"])

result = run_benchmark(make_benchmark("reach", trials=3), Policy(act=act))
print(f"{result.success_rate:.0%} over {result.num_episodes} episodes")   # 100% over 9 episodes
```

**在仿真器套件上运行。** 各仿真器的 SDK 互相冲突，所以每个仿真器套件有自己的环境，装 hiRobot、hiBench 和以套件命名的
extra；套件只在构建场景时才导入 SDK。有安装清单（`src/hibench/benchmarks/<suite>/install.toml`）的套件可以用 `hibench install <suite>` 建好这个环境；
其余套件的步骤见[安装套件](docs/benchmarks/README.zh-CN.md#安装套件)和套件自己的页面。之后同样的 `idle` 检查就能在它上面跑：

```bash
pip install -e '.[metaworld]'      # 在该套件自己的环境中
MUJOCO_GL=egl hibench run metaworld --policy idle --trials 1 --tasks 0 -o max_steps=20
```

## 下一步

| 想做什么 | 看哪篇 |
|---|---|
| 每个类和调用 | [API 参考](docs/api.zh-CN.md) |
| 选一个套件，装好它的仿真器 | [基准](docs/benchmarks/README.zh-CN.md) |
| 评测你自己的系统 | [入门](docs/getting_started.zh-CN.md#编写-policy) |
| 续跑长时间运行、拆给多个 worker | [入门](docs/getting_started.zh-CN.md#长时间运行续跑和拆分) |
| 从一个能跑的文件开始 | [例子](examples/README.md) |
| 添加一个基准套件 | [基准](docs/benchmarks/README.zh-CN.md#添加基准)、[贡献指南](CONTRIBUTING.zh-CN.md) |

## 联系方式

- [Peng Li](https://artpli.github.io)：pengli.ds [at] gmail.com
- [Xipeng Qiu](https://xpqiu.github.io)：xpqiu [at] fudan.edu.cn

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
[HumanoidDojo](https://github.com/HumanoidDojo/HumanoidDojo-Benchmark)、
[RoboCasa365](https://github.com/robocasa/robocasa)、[BEHAVIOR-1K](https://github.com/StanfordVL/BEHAVIOR-1K)、
[VLN-CE](https://github.com/jacobkrantz/VLN-CE) 和
[vla-evaluation-harness](https://github.com/allenai/vla-evaluation-harness)。VLA-Arena 的任务表由 VLA-Arena（Apache-2.0）
生成，RoboDojo 的任务表由 RoboDojo（MIT，Copyright (c) 2026 RoboDojo Contributors）生成，Meta-World 的指令来自 starVLA（MIT），EgoBench 的初始姿态来自 EgoVLA（MIT，Copyright (c) 2025 The EgoVLA Project
Developers），HandsOn 的任务表、预算和公开评测种子来自 HandsOn（MIT，TsinghuaC3I）。RoboCasa 系列图块渲染自
[RoboCasa](https://github.com/robocasa/robocasa) v0.2 的场景和物体（资产为 CC BY 4.0，the RoboCasa Team）。LocoManiLab 图块中是
[MolmoSpaces](https://huggingface.co/datasets/allenai/molmospaces) 转换的 [AI2-THOR](https://ai2thor.allenai.org/) iTHOR FloorPlan13 厨房（CC BY 4.0，Allen Institute for AI）。HandsOn 图块中的积木是
HandsOn 随附的 [CurlyFryWhy](https://sketchfab.com/CurlyFryWhy) 的作品
"[Old Fashioned Wooden Blocks](https://sketchfab.com/3d-models/old-fashioned-wooden-blocks-8331752cf38243638b0681f5ea230c28)"，以 [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) 授权。BEHAVIOR 图块渲染自
[BEHAVIOR-1K](https://behavior.stanford.edu/) 的场景和物体，属于 BEHAVIOR Data Bundle（Stanford Vision and Learning Group，
按 BEHAVIOR Dataset EULA 只用于非商业学术研究），这里只是截图，hiBench 不再分发这些数据。HumanoidDojo 图块渲染自
HumanoidDojo 的 Apartment 场景（场景包为 Apache-2.0，其中的第三方资产各按自己的许可证）和 Unitree G1（BSD-3-Clause），这里只是截图，hiBench 不再分发这些资产。

## 许可证

hiBench 以 [Apache License 2.0](LICENSE) 发布。每个基准保留其仿真器和资源文件自己的许可证，hiBench 不分发它们。
