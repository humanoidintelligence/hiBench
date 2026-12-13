# hiBench：评测机器人策略的统一基准层

[English](./index.md) | **简体中文** · [GitHub](https://github.com/humanoidintelligence/hiBench) · [更新日志](../CHANGELOG.zh-CN.md)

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

![hiBench 架构：Benchmark 为每个任务构建一个驱动，run_benchmark 把它包进 Evaluator（一个 hiRobot Layer，强制种子、计步、计时、锁存成功）；被评测的 Policy 把 Evaluator 当作普通 Robot 驱动，判定由 Evaluator 和基准的 judge 给出，写进结果。](../assets/architecture.png)

`Benchmark` 为每个任务构建一个 hiRobot 驱动；`run_benchmark` 把它包进 `Evaluator`，`Policy` 把它当作普通的 `Robot`
驱动，判定由它和基准的 `judge` 给出。详见[架构](architecture.zh-CN.md)。

> [!WARNING]
> **状态：早期开发阶段。** API 不稳定，可能会变。仿真器套件能在仿真中运行，但还没有模型基线。hiVLA 和 hiAgent 通过
> 它们仓库里的胶水脚本接入，目前各自只在 LIBERO 上跑过几个回合（agent 还没有成功的回合）。
>
> **真机安全。** 软件控制的机器人可能伤人，也可能损坏自己。在硬件上运行前，请仔细阅读本仓库，以及 hiRobot 中你的机器人的
> [设置指南](https://github.com/humanoidintelligence/hiRobot/tree/main/docs/setup)。
> 先在仿真中调试到能用，再一步步转到真机：先只读，再把机器人吊在龙门架上用低增益运行，急停开关放在手边，机器人够得着的
> 范围内不要有人。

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

还没有套件有模型基线。每个套件的协议、extra、安装步骤和状态见[基准](benchmarks/README.zh-CN.md)里它自己的页面。

## 安装

hiBench 需要 Python 3.9 或更高版本，以及 hiRobot 0.0.16 或更高版本；hiRobot 不在 PyPI 上，先从它的仓库安装。

```bash
pip install 'hirobot @ git+https://github.com/humanoidintelligence/hiRobot.git'
git clone https://github.com/humanoidintelligence/hiBench.git && cd hiBench
pip install -e .                 # 核心：接口约定、runner、CLI、reach 套件
# extras：每个仿真器套件一个（见 docs/benchmarks/）· dev（pytest、ruff）
pip install -e '.[dev]' && python -m pytest   # 不需要仿真器、GPU 或网络
```

仿真器套件用 `hibench setup <suite>`：检查机器、建套件的环境，最后跑一个很短的 `idle` 回合；`--check` 只报告缺什么
（[安装套件](benchmarks/README.zh-CN.md#安装套件)）。

## 快速开始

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
其余套件的步骤见[安装套件](benchmarks/README.zh-CN.md#安装套件)和套件自己的页面。之后同样的 `idle` 检查就能在它上面跑：

```bash
pip install -e '.[metaworld]'      # 在该套件自己的环境中
MUJOCO_GL=egl hibench run metaworld --policy idle --trials 1 --tasks 0 -o max_steps=20
```

[入门](getting_started.zh-CN.md)从这里接着讲。

## 页面

| 页面 | 内容 |
| --- | --- |
| [入门](getting_started.zh-CN.md) | 长时间运行（续跑、拆给多个 worker）、写一个 policy、在方法自己的环境里运行 |
| [基准](benchmarks/README.zh-CN.md) | 每个套件的协议和 extra、安装套件、通用选项、核对移植结果、添加基准；每个套件一页 |
| [架构](architecture.zh-CN.md) | Benchmark、Evaluator、Policy 和 judge，以及一次运行怎么记分 |
| [API 参考](api.zh-CN.md) | 从 `hibench` 导入的接口、CLI、结果格式 |
