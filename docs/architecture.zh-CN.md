# 架构

[English](./architecture.md) | **简体中文**

![hiBench architecture. Inside hiBench: a Benchmark (tasks, trials, seeds, step and time budgets, make_robot, judge, version) builds an env driver per task, one hiRobot Robot per suite, listed by embodiment: the toy reach, single arm (metaworld, libero, vla_arena, libero_plus, libero_pro, libero_mem), dual arm (robotwin, domino, robodojo), hand (adroit, handson), humanoid (robocasa, simple, egobench, bigym, locomanilab, locoman, humanoiddojo), mobile manipulation (robocasa365, behavior), navigation (vln_ce) and the bridge vla_eval for SimplerEnv and the LIBERO family, over their simulators. run_benchmark wraps the driver in an Evaluator, a hiRobot Layer that forces the seed, counts steps, times the episode, latches success and ends the episode. The Evaluator and judge give the verdict, which goes into a SuiteResult, the episode log and the JSON summary that hibench merge combines. On the other side, the system under evaluation: a Policy named by --policy file.py:Class that drives the Evaluator as a plain Robot, for example hiVLA's or hiAgent's glue script talking over the network to hivla serve or hiagent serve in the method's own environment; for real-robot suites the policy supplies its own robot. The policy's SelfReport is recorded, never scored.](../assets/architecture.png)

[hiRobot](https://github.com/humanoidintelligence/hiRobot)（机器人接口）、
[hiWBC](https://github.com/humanoidintelligence/hiWBC)（全身控制）、[hiVLA](https://github.com/humanoidintelligence/hiVLA)
（VLA 模型服务）和 [hiAgent](https://github.com/humanoidintelligence/hiAgent)（把各种 agent 放在同一个接口后面，工具走
MCP）共同组成机器人系统。hiBench 是这个系统的考场和裁判。它只建立在 hiRobot 的 `Robot` 接口约定之上，其他项目都不依赖它。

hiBench 为 agent 和人形机器人而建。被评测的系统可以是每步发一个动作的 VLA 模型，也可以是观察、规划、调用技能和工具、一个
决策要花很多个控制周期的 LLM agent；两者按同样的方式计分。套件以人形任务为主（全身控制、移动操作、灵巧手），也覆盖标准的
机械臂基准。

hiBench 位于它所评测的机器人系统之外。`Benchmark` 为每个任务构建一个仿真的 hiRobot 驱动。`run_benchmark` 把它包进一个
`Evaluator`，交给 `Policy`，后者把它当作普通的 `Robot` 来驱动。判定结果来自评测器和基准的 `judge`，写进 `SuiteResult`、
episode 日志和 JSON 汇总。policy 看到的是普通的 `hirobot.Robot`，看不到任何计分数据：评测器把 `reward` 报成 `None`，
藏起驱动的得分、进度和子目标标志，驱动也不把评分细则放进 `Observation.extra`。`judge` 通过 `scoring_view` 读这些被藏起的数据。hiBench 从不导入 hiWBC、hiVLA 或 hiAgent，有一个测试检查 `import hibench` 不加载任何模型客户端。
包装其中某个项目的 policy 放在它自己的模块里，只在运行时才导入它。

| 概念 | 职责 |
| --- | --- |
| `Task` | 套件中的一个任务：id、名称、指令、步数和时间预算、试验次数、汇总标签。 |
| `Benchmark` | 评测协议：`tasks()`、`make_robot(task)`、`episode_seed`、`max_steps`、`max_wall_s`、`judge`、它声明和测量的指标（`metrics()`、`episode_metrics`），以及它的 `version`。真机套件设 `provides_robot = False`。[详情](api.zh-CN.md#benchmark)。 |
| `Evaluator` | 交给 policy 的机器人，是环境驱动之上的一个 `hirobot.Layer`。强制使用种子，episode 中途拒绝第二次 reset，计算动作和 idle 步数，锁存成功，报告 `done`，并在 episode 结束后用 `EpisodeOver` 拒绝命令。藏起计分数据（`reward` 和 `SCORING_ATTRS` 里的名字）。[详情](api.zh-CN.md#evaluator)。 |
| `Policy` | 被评测的系统：`rollout(robot, episode)` 运行一个 episode，可以返回一个 `SelfReport`，它只被记录、从不计分。真机套件中由 `robot()` 提供它自己的机器人。[详情](api.zh-CN.md#policy)。 |
| `run_benchmark` | 运行选定的任务和试验，返回 `SuiteResult`：每个任务一个评测器，每次试验依次 `begin`、`rollout`、`finish`、`judge`。可以从 episode 日志续跑；设了 `continue_on_error` 时，把抛出异常的 policy 记为 `ended = "error"`。[详情](api.zh-CN.md#run_benchmark)。 |
| `SuiteResult` | 每个任务和每个 episode 的结果；套件和每个标签分组的微平均、宏平均及其 95% 区间，有部分没跑完时为 `None`；以及标识这次运行的 `meta`。`merge` 合并拆分同一次运行的多个 worker。[详情](api.zh-CN.md#结果)。 |

policy 在它自己的线程上驱动评测器。robosuite 等仿真器把 GL 上下文绑定到创建场景的线程，所以评测器把 connect、reset、step 和
disconnect 留给 policy，自己只做检查。

## 仓库结构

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
