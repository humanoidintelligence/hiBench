# 基准

[English](./README.md) | 简体中文

每个套件有一篇自己的页面：评测什么、评测协议及其来源的评测代码、动作和观测接口、选项、怎么搭环境、一条冒烟测试命令，以及
当前状态。本页是总览、各套件共用的步骤，以及怎么添加新套件。套件怎么构建、协议怎么执行，见
[API 参考](../api.zh-CN.md#benchmark)。

- [套件](#套件)
- [安装套件](#安装套件)
- [所有套件通用的选项](#所有套件通用的选项)
- [对照已发表的数值检查移植](#对照已发表的数值检查移植)
- [添加基准](#添加基准)

## 套件

| 名称 | 类型 | 套件 | 协议来源 | Extra | 指南 |
| --- | --- | --- | --- | --- | --- |
| `reach` | 玩具 | 无依赖的测试用玩具套件 | 无 | 无 | [reach.zh-CN.md](reach.zh-CN.md) |
| `metaworld` | 单臂 | Meta-World MT50（Sawyer，50 个任务，4 个难度档） | starVLA 的 MT50 评测：种子 4042，10 次试验，400 步 | `metaworld` | [metaworld.zh-CN.md](metaworld.zh-CN.md) |
| `libero` | 单臂 | LIBERO spatial / object / goal / 10 / 90（Franka，robosuite 1.4） | openpi 的 LIBERO 客户端：50 次试验，环境种子 7，按子套件设步数预算 | `libero` | [libero.zh-CN.md](libero.zh-CN.md) |
| `libero_plus` | 单臂 | LIBERO-Plus，4 个套件沿 7 个维度的 10,030 个扰动变体（Franka，robosuite 1.4） | LIBERO-Plus 的 README（LIBERO 的评测，每个变体 1 次试验），同 vla-eval 在 `b04a26b` 的 `libero_plus/all.yaml`：环境种子 7，按子套件设步数预算 | `libero_plus` | [libero_plus.zh-CN.md](libero_plus.zh-CN.md) |
| `libero_pro` | 单臂 | LIBERO-PRO：4 个 LIBERO 套件的物体、位置、指令、任务扰动，以及 9 个加入额外物体的套件；每个 10 个任务（原生；也可经 `vla_eval -o suite=libero_pro`） | LIBERO-PRO 的 openvla-oft 评测：每个初始状态 1 次试验（50 或 10），环境种子 7，基础套件的步数预算 | `libero_pro` | [libero_pro.zh-CN.md](libero_pro.zh-CN.md) |
| `libero_mem` | 单臂 | LIBERO-Mem，10 个依赖记忆的任务，分 4 个记忆维度（Franka，LIBERO-Mem 的 robosuite 1.4.1 分支） | LIBERO-Mem 在 `0eee0de` 的评测脚本：在 seen 或 unseen 初始状态上 20 次试验，按任务设步数预算，看最后是否成功，`tiered_success`。也可经 `vla_eval -o suite=libero_mem` 运行（vla-eval 的协议） | `libero_mem` | [libero_mem.zh-CN.md](libero_mem.zh-CN.md) |
| `vla_arena` | 单臂 | VLA-Arena，170 个 Franka 任务（11 个子套件 x 3 个难度） | VLA-Arena 的评测器：10 次试验，300 / 600 步 | `vla_arena` | [vla_arena.zh-CN.md](vla_arena.zh-CN.md) |
| `robotwin` | 双臂 | RoboTwin 2.0，50 个双臂任务，Easy / Hard（SAPIEN） | RoboTwin 在 `ea8b2112` 的评测：在专家能解的种子上跑 100 次试验 | `robotwin` | [robotwin.zh-CN.md](robotwin.zh-CN.md) |
| `domino` | 双臂 | DOMINO，基于 RoboTwin 2.0 的 35 个动态物体任务 | DOMINO 在 `9c94f2d3` 的固定 episode 评测 | `robotwin` | [robotwin.zh-CN.md](robotwin.zh-CN.md#domino) |
| `robodojo` | 双臂 | RoboDojo，5 个能力维度的 54 个双臂任务（2 x ARX X5，Isaac Sim 5.1） | RoboDojo 在 `c3af1ac` 的评测：固定评测布局上 25 / 50 次试验，按任务的步数预算，带部分得分的 `score` | `robodojo` | [robodojo.zh-CN.md](robodojo.zh-CN.md) |
| `adroit` | 灵巧手 | Adroit 灵巧手：pen、door、hammer（relocate 可选），Gymnasium-Robotics v1 | DP3 的 Adroit runner：20 次试验，每个动作 2 个环境步；`-o protocol=d4rl` 用 D4RL / DAPG 的协议 | `adroit` | [adroit.zh-CN.md](adroit.zh-CN.md) |
| `handson` | 双臂灵巧手 | HandsOn，66 个双臂灵巧操作任务，Core-50 + Transfer-16（ROKAE AR5 + Wuji 灵巧手，Isaac Sim 5.1） | HandsOn 在 `c2d39af` 的 `handson-eval-v1` 协议：Core-50 x 100 / Transfer-16 x 50，固定公开种子，3xP75 步预算，EEF52 接口 | 无（Isaac Sim） | [handson.zh-CN.md](handson.zh-CN.md) |
| `robocasa` | 人形 | RoboCasa GR-1 桌面任务，24 个（Fourier GR-1） | GR00T 的 RoboCasa 评测：50 次试验，720 步 | `robocasa` | [robocasa.zh-CN.md](robocasa.zh-CN.md) |
| `simple` | 人形 | SIMPLE G1 全身 Teleop，12 个任务（MuJoCo + Isaac Sim 4.5） | SIMPLE 的 `eval-decoupled-wbc` 客户端 | 无（SIMPLE 自己的环境） | [simple.zh-CN.md](simple.zh-CN.md) |
| `egobench` | 人形 | EgoBench，12 个任务（Unitree H1 + Inspire 手，Isaac Lab 1.2） | EgoVLA 的评测 | 无（Isaac Sim） | [egobench.zh-CN.md](egobench.zh-CN.md) |
| `bigym` | 人形 | BiGym 2.0，20 个移动操作任务（Unitree G1 + Dex1，GR00T-WBC 下半身，MuJoCo 3.8） | BiGym 2.0 在 `db8c137` 冻结的评测协议：种子 620000 起 100 次试验，按任务的步数预算，`fell` 指标 | 无（BiGym 自己的环境） | [bigym.zh-CN.md](bigym.zh-CN.md) |
| `locomanilab` | 人形 | LocoManiLab，234 个移动操作任务（Unitree G1，SONIC / HEFT / AMO WBC，robosuite，MuJoCo 3.3） | LocoManiLab 在 `306d62d` 的自带评测：每个任务用自己的试次和步数预算，`genuine` 指标 | 无（LocoManiLab 自己的环境） | [locomanilab.zh-CN.md](locomanilab.zh-CN.md) |
| `locoman` | 人形 | LocoMan，6 类共 36 个全身移动操作任务（Unitree G1 + Dex3，SONIC v1.1，MuJoCo 3.2） | LocoMan 在 `1ccfdde` 的同步 MuJoCo 评测：每个任务 20 个固定场景，任务自己的时限，按顺序的子任务 `progress` 指标 | `locoman` | [locoman.zh-CN.md](locoman.zh-CN.md) |
| `humanoiddojo` | 人形 | HumanoidDojo Main，4 个场景共 40 个移动操作任务（Unitree G1 + Dex3，GEAR-SONIC，MuJoCo 3.3 物理，Isaac Sim 5.1 渲染） | HumanoidDojo 在 `93aa863` 的 Main 评测：每个任务 20 个固定初始状态，50 Hz 下 9000 步，上游的结局规则，阶段分 `ps` 指标 | 无（用上游的环境） | [humanoiddojo.zh-CN.md](humanoiddojo.zh-CN.md) |
| `robocasa365` | 移动操作臂 | RoboCasa365 target50，50 个移动操作厨房任务（PandaOmron，robosuite 1.5） | RoboCasa365 的 openpi 评测，固定在 `e1e5355`：50 次试验，各任务自带 horizon | `robocasa365` | [robocasa365.zh-CN.md](robocasa365.zh-CN.md) |
| `behavior` | 移动操作臂 | BEHAVIOR Challenge 2026，完整房屋场景中的 100 个家务活动（B100）（Galaxea R1Pro，OmniGibson，Isaac Sim 5.1） | 挑战赛在 `fe66cc745` 的 `BatchedEvaluator`：public-test 实例 0-9，各一次 rollout，人类示范长度 1.5 倍的步数预算，`q_score` 部分成功 | 无（Isaac Sim） | [behavior.zh-CN.md](behavior.zh-CN.md) |
| `vln_ce` | 导航 | VLN-CE R2R / RxR 导航（habitat-sim 0.1.7） | VLN-CE 在 `729d141` 的评测：500 步，3 m 内算成功 | `vln_ce` | [vln_ce.zh-CN.md](vln_ce.zh-CN.md) |
| `vla_eval` | 单臂、移动操作臂 | vla-evaluation-harness 的仿真器：SimplerEnv、LIBERO 系列、RoboCasa v0.2（PandaOmron）、CALVIN | vla-eval 自己在 `b04a26b` 的 `StepBenchmark` | `vla_eval` | [vla_eval.zh-CN.md](vla_eval.zh-CN.md) |

状态：每个套件都有针对假仿真器的测试，不装仿真器也能跑。除 EgoBench（还没在 Isaac Sim 中跑过）和 `vla_eval` 下的
SimplerEnv 外，都已在真实仿真器中用 `idle` policy 通过冒烟测试。还没有任何套件有模型基线。BiGym 2.0 的页面列出了论文在 9 个任务上
发表的成功率（[Table II](bigym.zh-CN.md#已发表的数字)），可以拿来对照。

## 安装套件

各仿真器的 SDK 互相冲突：LIBERO 需要 robosuite 1.4，RoboCasa 需要 robosuite 1.5 的一个 fork，其他的各自固定 Python
版本。所以每个仿真器套件都在自己的环境里运行，环境里装着 hiRobot 和 hiBench。

### 用 `hibench setup`

推荐用 `hibench setup <suite>`。它会检查机器（GPU 和驱动、EGL / OSMesa / Vulkan、磁盘空间），建套件的 conda 环境，
把 hiRobot 和 hiBench 装进去，下载资源，最后跑一个很短的 `idle` 回合。需要先有 conda 和 git。在 hiBench 仓库目录下，
用任意一个装了 hiBench 的环境运行：

```bash
hibench setup libero            # 检查、确认、建环境、下资源、冒烟
conda activate ~/.cache/hibench/conda/libero
hibench run libero --policy idle --tasks 0 --trials 1 -o max_steps=20
```

`hibench setup` 能从头装完的套件：`metaworld`、`libero`、`libero_plus`、`libero_pro`、`libero_mem`、`vla_arena`、
`adroit`、`robocasa`、`robocasa365`、`bigym`。`handson`、`robodojo`、`behavior`、`robotwin`、`vln_ce`、`locomanilab`
（要 Isaac Sim、编译 CuRobo、从源码编 habitat-sim，或者 LocoManiLab 自己的源码）只做检查：先按套件页面建好环境，
再用 `hibench setup <suite> --check --name <env>` 看还缺什么。

报告里可选的 `mcp` 一项说套件环境里能不能 import `mcp`。只有 agent 赛道的 MCP policy（hiUI、hiAgent）要它，所以缺
`mcp` 不会让套件变成没就绪，`setup` 也不替你装：在钉死了版本的环境里（Isaac Sim 的）装它会挪动那些版本。这一项给出
`pip install` 命令；装完跑一下 `pip check`。

安装之前，`setup` 先列出要执行的命令，问你要不要执行；加 `--yes`（`-y`）就不问。stdin 不是终端（脚本、CI）
又没加 `--yes` 时，只检查，和 `--check` 一样。

常用参数：

- `--check` 只检查：报告缺什么，不做任何改动。加 `--smoke` 同时跑 `idle` 回合。
- `--yes` / `-y` 不问，直接安装。
- `--json` 以 JSON 输出报告（格式见下）。
- `--no-smoke` 跳过 `setup` 最后的 `idle` 回合。
- `--dry-run` 只打印每一步，不执行，并显示资源的大小。
- `--prefix` 或 `--name` 指定 conda 环境。指向你自己建的环境时，`setup` 只检查它。
- 不给这两个参数时，`setup` 和 `status` 也会找你自己建的环境：先看 `$HIBENCH_ENV_<SUITE>`（套件名大写，比如
  `HIBENCH_ENV_VLN_CE`），值是 conda 环境名或前缀路径；没设这个变量、`$HIBENCH_HOME/conda/<suite>` 里又没有
  Python 时，找名叫 `hibench-<suite>` 的 conda 环境（`_` 写成 `-`，比如 `hibench-libero-mem`），依次在
  `$CONDA_ENVS_PATH`、`<conda base>/envs`（由 `$CONDA_EXE` 得出）和 `~/anaconda3/envs`、`~/miniconda3/envs`、
  `~/miniforge3/envs`、`~/mambaforge/envs` 里找。找到的环境只检查、不改动：不往里装 pip 包、源码和资源，
  报告里写 `found as conda env hibench-<suite>`（或 `found as $HIBENCH_ENV_<SUITE>`）。
  `hibench install` 不找：没给 `--prefix` / `--name` 时，总是装进 `$HIBENCH_HOME/conda/<suite>`。
- `--home` 指定安装根目录。
- `--hirobot "-e ../hiRobot"` 从本地检出装 hiRobot，默认装固定的发布版本。
- `--all` 处理所有有 manifest 的套件。

`setup` 不会执行 sudo。缺系统库时，它打印安装命令。它也不会替你同意使用条款：需要你自己同意条款的数据集
（BEHAVIOR-1K、Matterport3D）是要你自己做的步骤，`setup` 会打印出该怎么做。

退出码和 `hirobot setup` 一样：0 表示所有套件都可以跑，1 表示有必需的东西缺失或失败（包括只剩要你做的步骤），
2 表示参数错（套件名不对、`--prefix` 和 `--name` 一起给）。`hibench install` 和 `hibench fetch` 也用这套退出码。

`--json` 的报告格式和 `hirobot setup`、`hiwbc.setup` 相同（`"schema": 1`）：顶层有 `tool`、`mode`（`apply`、`check`
或 `dry_run`）、`ready` 和 `targets`，每个套件一项。每个 target 有 `target`（套件名）、`kind`（`"suite"`）、`ready`
和 `items`。每个 item 有 `kind`（`system`、`env`、`model`、`data` 或 `smoke`）、`name`、`required` 和 `status`。
`status` 取 `ok`、`missing`、`installed` / `downloaded`（本次装上的）、`failed`、`blocked`（没去试，`blocked_by`
写着在等什么）、`external`、`unknown`（查不出来，不算缺）之一。可选字段：`how`（修法）、`error`（失败原因）、
`auto`（`setup` 能自己补上）、`reason`。hiBench 在每个 target 里多给 `path`（环境前缀，建没建都给）、`python`
（环境里 Python 的绝对路径，环境建好前是 `null`）和 `activate`，顶层多给 `home` 和 `system`（整台机器的情况）。
别的程序要启动某个套件，用 `<python> -m hibench.cli run <suite> ...`。

每个套件的 manifest（`src/hibench/benchmarks/<suite>/install.toml`）列出了安装步骤：

- Python 版本；
- 先装的 pip 包（例如 CPU 版 torch）；
- 上游仓库，每个固定在一个 40 位的提交上；
- hiBench 的 extra；
- 要写的配置文件（LIBERO 的 `config.yaml`）；
- 资源下载；
- 环境变量，写进 conda 环境（`MUJOCO_GL=egl`）；
- 系统需求（`[system]`）和冒烟运行（`[smoke]`）。

所有东西都放在 `$HIBENCH_HOME` 下（默认 `~/.cache/hibench`）：

- `src/<name>`：上游仓库的检出；
- `conda/<suite>`：环境；
- `config/<suite>`：生成的配置文件。

已经完成的步骤会跳过，所以重复运行是安全的，几秒钟就结束。原来的命令还能用：`hibench install` 建环境，
但不做系统检查和冒烟；`hibench fetch <suite>` 只重跑资源下载；`hibench status` 列出装了什么。

### 手动安装

其余套件，以及想自己建环境的用户，用套件的 extra，再加上套件页面列出的步骤：

```bash
python<version from its page> -m venv .venv-<suite>   # 或一个 conda 环境
source .venv-<suite>/bin/activate
pip install hirobot
pip install -e '.[<suite>]'        # 在 hiBench 仓库目录下
# 再加上套件页面列出的步骤（克隆上游仓库、下载资源）
```

policy 的模型通常跑在另一个环境里，通过网络访问（例如一个 [hiVLA](https://github.com/humanoidintelligence/hiVLA)
服务），所以套件的环境只需要 policy 的客户端。hiBench 不分发仿真器或资源文件。

用不需要模型的 `idle` policy 检查安装：

```bash
hibench run <suite> --policy idle --trials 1 --tasks 0 -o max_steps=20
```

## 所有套件通用的选项

| 选项 | 含义 |
|---|---|
| `trials` | 每个任务的 episode 数；默认取已发表协议的值 |
| `max_steps` | 每个 episode 的步数预算；默认取已发表协议的值 |

套件特有的选项（子套件、夹爪约定、相机组合等）见各自页面。`hibench tasks <suite> -o key=value` 显示某个选项选中的任务。
选项是一次运行身份的一部分：`merge` 和 `--resume` 拒绝混合选项不同的运行。

## 对照已发表的数值检查移植

套件的默认值遵循论文数值所出自的评测代码（任务集、试验次数、种子规则、预算、控制频率），页面上写明了是哪份代码。要检查
hiBench 能否复现，就用一个 policy 跑已发布的 checkpoint，再拿论文的成功率去对照这次运行的区间：

```python
import json
from hibench import SuiteResult
from hibench.stats import consistent_with

result = SuiteResult.from_dict(json.load(open("summary.json")))
print(consistent_with(result.successes, result.num_episodes, 0.9685))  # 论文的成功率
```

已发表的成功率落在这次运行的 95% Wilson 区间内时，`consistent_with` 为真。500 个 episode、成功率在 90% 附近时，这个区间约为
±2.6 个百分点，比这更小的差距不能说明两者不同。也要按任务比较（`result.tasks`）：协议上的差异常常先在少数几个任务上显现。

## 添加基准

> [!TIP]
> **欢迎提交 pull request。** 一个新套件、一个对照已发表数值检查过的移植，或对某个协议的修正，都让机器人评测离"分数能在
> 论文之间比较"更近一步。提交 pull request 前，请阅读[贡献指南](../../CONTRIBUTING.zh-CN.md)：每类改动需要什么。

一个套件就是一个描述场景的 hiRobot 驱动，加一个描述协议的 `Benchmark` 子类，按名称注册，仿真器 SDK 作为 extra，并有一个
不需要它也能跑的测试。API 参考中的 [Benchmark](../api.zh-CN.md#benchmark) 列出了所有钩子。

1. **把场景写成一个 hiRobot 驱动**：一个 `simulated = True` 的 `hirobot.Robot` 子类，在 `reset` 和 `_send_action` 里设置
   `success` / `done` / `reward`，实现 `_idle_step()` 和 `now()`（仿真时间），并让 `reset(seed)` 是确定的。参考评测客户端对
   环境做的事（环境种子、稳定步数、图像翻转、夹爪约定）放在这里；模型需要的处理（归一化、缩放、action chunk）不放这里。
   [套件构建的驱动](../api.zh-CN.md#套件构建的驱动)列出了所有钩子。
2. **继承 `Benchmark`。** 在 `tasks()` 中返回任务，在 `make_robot` 中构建驱动，在已发表协议有规定的地方覆盖
   `episode_seed` / `max_steps`。在 docstring 中写明参考的评测代码（仓库和文件），并记下各来源不一致的地方。协议改动让旧分数
   不可比时，提升 `version`。要报告成功以外的指标，在 `metrics()` 中声明，在 `episode_metrics` 中测量。把 `report_groups`
   设为汇总时按其求平均的 `Task.tags` 键，例如子套件用 `("suite",)`。
3. **注册它**：在 `hibench/benchmarks/` 中用 `@register_benchmark("<name>")`，或在另一个包中通过 `hibench.benchmarks`
   entry point 组注册。
4. **把仿真器 SDK 加为 extra**，绝不作为核心依赖；固定版本，并注明它需要自己的环境。在 `make_robot` 或驱动的 `connect`
   中导入它。
5. **不用仿真器测试它**，对着一个假环境对象：动作和观测的映射、种子到初始状态、成功和 `done`、`hold`、`idle_step`，以及一次用
   `idle` policy 的 `run_benchmark`。再加一个在真实仿真器上的冒烟测试，没装仿真器时跳过。
6. **写文档**：一篇 `docs/benchmarks/<name>.md` 页面及其中文版 `<name>.zh-CN.md`（协议及其来源、接口、选项、环境、冒烟
   测试命令、状态），并在上面的表格中加一行。
