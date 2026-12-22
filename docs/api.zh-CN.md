# hiBench API 参考

[English](./api.md) | 简体中文

本页列出 hiBench 对外开放的接口：从 `hibench` 导入的内容、基准和 policy 要实现的接口约定、一个 episode
期间评测器允许和拒绝的操作、结果和 episode 日志的格式，以及 CLI。[顶层包](#顶层包)下列出的所有内容都可以用
`from hibench import ...` 导入。

hiBench 依赖 [hiRobot](https://github.com/humanoidintelligence/hiRobot)。下文的 `Robot`、`Layer`、
`Action`、`Observation` 和 `Embodiment` 来自 hiRobot，参考文档见 hiRobot 的 `docs/api.md`。

## 目录

- [顶层包](#顶层包)
- [快速示例](#快速示例)
- [Task 和 Episode](#task-和-episode)
- [Benchmark](#benchmark)
- [Evaluator](#evaluator)
- [Policy](#policy)
- [注册表和 entry point](#注册表和-entry-point)
- [run_benchmark](#run_benchmark)
- [结果](#结果)
- [Episode 日志与续跑](#episode-日志与续跑)
- [合并 worker](#合并-worker)
- [置信区间（hibench.stats）](#置信区间hibenchstats)
- [CLI](#cli)

## 顶层包

| 名字 | 类别 | 模块 | 用途 |
|---|---|---|---|
| `Benchmark` | 抽象类 | `hibench.benchmark` | 一个套件：评测协议加上世界，见 [Benchmark](#benchmark) |
| `Policy` | 类 | `hibench.policy` | 被评测的系统，见 [Policy](#policy) |
| `IdlePolicy` | 类 | `hibench.policy` | 内置的 `idle` policy |
| `Evaluator` | 类（`hirobot.Layer`） | `hibench.evaluator` | 交给 policy 的机器人，见 [Evaluator](#evaluator) |
| `EpisodeOver`, `ProtocolError` | 异常（`RuntimeError`） | `hibench.evaluator` | episode 结束后又发命令；违反评测协议 |
| `Task`, `Episode`, `SelfReport` | dataclass | `hibench.types` | 套件列出的内容、告诉 policy 的内容、policy 自己声称的内容 |
| `EpisodeRecord`, `TaskResult`, `SuiteResult` | dataclass | `hibench.types` | 结果，见[结果](#结果) |
| `run_benchmark` | 函数 | `hibench.runner` | 在一个基准上运行 policy |
| `run_spec`, `run_meta` | 函数 | `hibench.runner` | 一次运行的身份及其 `meta` |
| `parse_task_ids` | 函数 | `hibench.runner` | `"0,3,5-9"` → `[0, 3, 5, 6, 7, 8, 9]`；`""` → `None`（全部） |
| `EpisodeLog`, `read_episodes`, `check_resumable` | 类 / 函数 | `hibench.episodes` | 逐 episode 的 JSONL 日志与续跑 |
| `register_benchmark`, `get_benchmark`, `make_benchmark`, `available_benchmarks` | 函数 | `hibench.registry` | 基准注册表 |
| `register_policy`, `get_policy`, `make_policy`, `available_policies` | 函数 | `hibench.registry` | policy 注册表 |
| `__version__` | str | `hibench` | 包版本 |

`hibench.stats`（置信区间）和 `hibench.benchmarks.reach`（`ReachBenchmark`、`ReachRobot`）是公开模块，
但没有在顶层重新导出。`import hibench` 会注册内置的基准和 policy，不导入任何仿真器、模型客户端或 agent SDK。

## 快速示例

```python
from hibench import Policy, make_benchmark, run_benchmark
from hirobot import Action, ControlMode


def act(obs, episode):
    return Action(mode=ControlMode.POSITION, joint_target=obs.extra["goal"])


result = run_benchmark(make_benchmark("reach", trials=3), Policy(act=act))
print(f"{result.success_rate:.0%} over {result.num_episodes} episodes")   # 100% over 9 episodes
print(result.summary()["macro_success_rate"])                              # 1.0
```

`reach` 驱动把目标放在 `Observation.extra["goal"]` 里，所以这个 policy 能完成每个任务。真正的 policy
读的是相机和指令。

## Task 和 Episode

### `Task`

套件中的一个任务，由 `Benchmark.tasks()` 返回。

| 字段 | 类型 | 默认值 | 含义 |
|---|---|---|---|
| `task_id` | `int` | | 在套件内的索引；跨运行保持不变 |
| `name` | `str` | | 简短标识 |
| `instruction` | `str` | `""` | 自然语言指令 |
| `max_steps` | `int` | `0` | 步数预算；`0` 表示不限 |
| `max_wall_s` | `float` | `0.0` | 墙钟时间预算，单位秒；`0` 表示不限。真机套件限制的是时间而不是步数 |
| `trials` | `int` | `1` | 评测协议为这个任务运行的 episode 数 |
| `tags` | `dict[str, str]` | `{}` | 用于报告的标签，例如 `{"suite": "libero_10"}`；`Benchmark.report_groups` 按它们求平均 |

### `Episode`

告诉 policy 的、关于它要运行的 episode 的信息。预算由评测器强制执行；传进来是为了让 policy 能据此规划。

| 字段 | 类型 | 含义 |
|---|---|---|
| `benchmark` | `str` | 套件的注册名 |
| `task` | `Task` | 任务 |
| `trial` | `int` | 试验索引，`0 .. trials-1` |
| `seed` | `int \| None` | 评测协议的种子；不管 `reset` 传入什么，评测器都用它 |
| `max_steps` | `int \| None` | 步数预算，`None` 表示不限 |
| `max_wall_s` | `float \| None` | 墙钟时间预算，`None` 表示不限 |
| `instruction` | property | `task.instruction` |

### `SelfReport`

policy 对自己这个 episode 的声明（例如 agent 的 `finish` 调用）：`success: bool | None = None`，
`summary: str = ""`，以及 `metrics: dict[str, Any] = {}`，即 policy 对自己的计量，例如 agent 的 LLM 调用次数、
token、延迟或成本。记录在该 episode 的 `self_success` / `self_summary` / `self_metrics` 中，与判定结果并列；
从不计分。`metrics` 必须是 JSON：键是字符串，值是数字、字符串、布尔值、`null`、列表或嵌套的 dict。JSON
装不下的值（对象、NaN）存成它的 `str()` 并给出警告，保证结果文件照样能写出。

## Benchmark

`Benchmark(**options)` 是一个套件：评测协议（哪些任务、多少次试验、每次试验用哪个种子、预算、判定结果），
对仿真套件还包括世界。`options` 来自 `hibench run -o key=value` 或调用方，保存在 `self.options` 中；
它们是这次运行身份的一部分。

| 成员 | 类别 | 默认值 | 含义 |
|---|---|---|---|
| `name` | 类属性 | 由 `register_benchmark` 设置 | 注册名 |
| `tasks() -> list[Task]` | 抽象方法 | | 全部任务，按 `task_id` 排序 |
| `make_robot(task) -> Robot` | 方法 | 抛出 `NotImplementedError` | 为 `task` 构建一个**未连接**的场景，形式是 hiRobot 驱动。一个机器人服务该任务的所有试验 |
| `episode_seed(task, trial) -> int \| None` | 方法 | `trial` | 评测器在这次试验中传给 `reset` 的种子。要遵循已发表的评测协议时覆盖它 |
| `max_steps(task) -> int \| None` | 方法 | `task.max_steps or None` | 步数预算 |
| `max_wall_s(task) -> float \| None` | 方法 | `task.max_wall_s or None` | 墙钟时间预算 |
| `judge(robot, task, ended) -> bool` | 方法 | `robot.success` | 判定结果，在 policy 返回之后给出。`robot` 是评测器（成功已锁存）；`ended` 是 episode 停止的原因。真机套件会覆盖它，例如询问操作员 |
| `metrics() -> dict[str, bool]` | 方法 | `{}` | 套件报告的逐 episode 指标，形式为 `name -> higher_is_better` |
| `episode_metrics(robot, task, ended) -> dict[str, float]` | 方法 | `{}` | 在 `judge` 之后度量一个 episode。每个键都必须在 `metrics()` 中声明，否则运行抛出 `ValueError`。policy 抛异常的 episode 不调用它 |
| `version` | 类属性 | `1` | 评测协议版本，记录在每个结果中。任何让旧分数不再可比的改动（夹爪约定、settle 步数、种子规则、预算）都要递增它；`merge` 和 `--resume` 拒绝合并不同版本 |
| `report_groups` | 类属性 | `()` | 汇总时用来给任务分组的 `Task.tags` 键，例如 `("suite",)` |
| `provides_robot` | 类属性 | `True` | 真机套件设为 `False`：由 policy 带来机器人（`Policy.robot()`） |
| `stop_on_success` | 类属性 | `True` | 环境报告成功的那一步就结束 episode |
| `task_assets(task) -> bool \| None` | 方法 | `None` | 这个任务的资源在不在本机，只查文件、不 import 仿真器；`describe` 把它报成 `tasks[].assets`。`None`：套件不说 |
| `task(task_id) -> Task` | 方法 | | 查找一个任务；不存在时抛出 `KeyError` |

### 套件构建的驱动

`make_robot` 返回一个代表场景的 hiRobot `Robot` 子类。评测器从它读取以下成员：

| 成员 | 含义 |
|---|---|
| `simulated = True` | 标记为仿真器；只有仿真机器人才记录 `sim_s` |
| `reset(seed)` | 按 `seed` 确定性地选择场景。参考评测代码中环境侧的设置（环境种子、settle 步数、图像翻转）放在这里 |
| `_send_action(action)` | 推进仿真一步；更新 `success`、`done`、`reward` |
| `_idle_step()` | 在上一条命令下度过一个控制周期（hiRobot SPI；默认什么也不做） |
| `now()` | 仿真时间；评测器据此得到 `sim_s` |
| `success`, `done`, `reward` | 每一步之后环境自己给出的结果（policy 经评测器看得到 `success` 和 `done`，看不到 `reward`） |
| `hold()` | 以适合该机器人的方式让它保持静止 |
| `get_observation()` | 参考评测代码给 policy 的内容，去掉计分数据（评分细则、得分、子目标标志） |

在 `make_robot` 或驱动的 `connect` 里导入仿真器 SDK，这样列出基准时不需要仿真器。
`hibench.benchmarks.reach.ReachRobot`（加上 `ReachBenchmark`）用约 100 行实现了一个完整的套件。

## Evaluator

`Evaluator(inner, stop_on_success=True, owns_body=True, clock=time.monotonic)` 是 `run_benchmark` 交给
policy 的机器人。它是 `inner`（场景，或 policy 自己的机器人）之上的一个 `hirobot.Layer`，所以它本身就是一个
`Robot`：policy 驱动它时不用任何基准 API。它没有覆盖的一切都原样转发：声明（`embodiment`、`action_modes`、
`motion_spaces`、`direct_joints`……）、相机、麦克风和扬声器、`now()`、`get_observation()`、`get_status()`、
`hold()`、技能列表，以及 `estop()`（它会先停下 `inner`）。驱动额外添加的属性（例如 `instruction`）
从 `inner` 读取。命令经由 `inner` 自己的 `send_action` 下发，所以它的安全门仍会检查这些命令。

policy 看到的是普通的 `hirobot.Robot`，看不到任何计分数据。`reward` 读出来是 `None`；`hibench.evaluator.SCORING_ATTRS`
里列出的驱动属性（部分得分、进度、子目标标志、判定用的目标……）会抛 `AttributeError`，所以 `getattr(robot, name, None)`
和 `hasattr` 都找不到。`success` 和 `done` 保留，它们是 `Robot` 契约的一部分。`judge` 和 `episode_metrics` 拿到的是
`scoring_view(evaluator)`：读起来和评测器一样，另外从 `inner` 读出被藏起的属性。驱动新加计分属性时，把名字加进
`SCORING_ATTRS`，也不要把计分数据放进 `Observation.extra`。

它改变的行为：

| 调用 | episode 进行中 | episode 结束后 |
|---|---|---|
| `reset(seed)` | 用**评测协议的**种子复位 `inner`；忽略传入的参数。在任何动作之前的第二次复位不做任何事（如果急停让机器人进入了故障状态，则用同一个种子真正复位一次）。在动作之后复位抛出 `ProtocolError` | |
| `send_action(action)` | 转发给 `inner`，然后计为一步；锁存成功并检查限额。在 `reset` 之前：`ProtocolError`。机器人处于故障状态时：`RobotFaultError`，不计步 | `EpisodeOver` |
| `idle_step()` | 转发给 `inner` 并**计为一步**，与 `send_action` 相同：它会推进仿真，所以同样消耗预算。在 `reset` 之前：`ProtocolError` | `EpisodeOver` |
| `set_gains(kp, kd)` | 转发 | `EpisodeOver` |
| `run_robot_skill`, `run_onboard_skill`, `run_layer_skill` | 转发 | `EpisodeOver` |
| `hold()`, `stop_*_skill()` | 转发 | 仍然允许，以便 policy 让真机稳定下来 |
| `success` | 锁存：从环境第一次报告成功的那一步起为真，即使之后某一步又破坏了成功状态 | |
| `done` | episode 结束后为 `True` | `True` |
| `connect()` / `disconnect()` | 基准构建的场景：每个任务只连接一次；policy 的 `disconnect` 推迟到该任务的最后一个 episode，所以它仍在 policy 的线程上执行。policy 自己的机器人：直接透传 | |

episode 在以下条件中最先满足的一个时结束，`ended` 记录原因：

| `ended` | 时机 |
|---|---|
| `success` | 环境报告成功，且设置了 `stop_on_success` |
| `done` | `inner.done`（环境自身的终止状态） |
| `max_steps` | `steps >= max_steps`（自复位以来的动作数加空闲步数） |
| `max_wall_s` | 自第一次复位以来的墙钟秒数 `>= max_wall_s` |
| `policy_returned` | policy 在上述任一条件之前返回 |
| `error` | policy 抛出异常，且开启了 `continue_on_error` |

`EpisodeOver(reason)` 在 `.reason` 中携带 `ended` 的值。policy 捕获到它，或轮询到 `robot.done`，就应当返回。
policy 在一个线程上驱动评测器：调用 `rollout` 的线程，或由 policy 持有、贯穿整个任务的一个线程。robosuite
等仿真器把 GL 上下文绑定到创建场景的线程，所以 runner 从不自己连接、复位或推进场景。

runner 调用 `begin(episode, last)`、`finish() -> ended` 和 `close()`；policy 从不需要它们。`steps`、
`ended`、`wall_s` 和 `reset_now`（第一次复位时的 `inner.now()`）是可读属性。

## Policy

`Policy(act=None, **options)` 是被评测的系统：在一个 episode 中决定机器人做什么的任何东西，从脚本控制器到
VLA 模型或 LLM agent。`options` 来自 `hibench run -p key=value` 或调用方，作为这次运行身份的一部分被记录，
所以 policy 必须把能标识其模型的东西（checkpoint 路径或哈希）作为选项接收：选项相同的两次运行算作同一次运行。
`location_options`（默认 `("endpoint",)`）里的选项说的是系统在哪里运行，不是哪个系统；它们记在
`meta["policy_location"]`，不算进身份，所以连同一个模型不同服务的 worker 能合并。

| 成员 | 类别 | 含义 |
|---|---|---|
| `name` | 类属性 | 运行身份里的名字：由 `register_policy` 设置，或由按路径加载的类自己设置；为空时用类名 |
| `source` | 属性 | `make_policy` 按路径加载时的 `file.py:Class` / `module:Class`，否则为 `None`；记在 `meta["policy_source"]`，不算进身份 |
| `location_options` | 类属性 | 不算进运行身份的选项名；默认 `("endpoint",)` |
| `identity_options`, `location` | 属性 | 去掉、以及只保留 `location_options` 之后的 `options` |
| `setup()` | 方法 | 在第一个 episode 之前调用一次（连接模型服务器等） |
| `act(observation, episode) -> Action` | 方法 | 针对一个观测的动作，由默认的 `rollout` 每步调用一次。默认：构造时传入的 `act`；没有时抛出 `NotImplementedError` |
| `rollout(robot, episode) -> SelfReport \| None` | 方法 | 在 `robot` 上运行一个 episode，结束后返回：`robot.done` 变为真、policy 放弃，或某条命令抛出 `EpisodeOver`（runner 也会捕获它）。默认：下面的循环 |
| `robot() -> Robot` | 方法 | policy 自己的机器人，用于 `provides_robot = False` 的套件。默认：`NotImplementedError` |
| `teardown()` | 方法 | 在最后一个 episode 之后调用一次，运行失败时也会调用 |

默认的 `rollout` 先连接、复位，然后不断发送 `act(observation, episode)` 直到 `done`；`EpisodeOver` 结束循环：

```python
def rollout(self, robot, episode):
    robot.connect()
    try:
        robot.reset(episode.seed)          # the evaluator uses the protocol's seed anyway
        while not robot.done:
            robot.send_action(self.act(robot.get_observation(), episode))
    except EpisodeOver:
        pass
    finally:
        robot.disconnect()                 # deferred to the task's last episode
```

因此逐步决策的 policy 传入 `act` 或覆盖 `act` 即可。这个循环不控制节拍，适合仿真器；真机上的 policy 自己控制
节拍。不是每个观测输出一个动作的系统（agent、真机软件栈）改为覆盖 `rollout`。

除 `EpisodeOver` 以外的异常会中止运行，除非设置了 `continue_on_error`；此时该 episode 记为失败，
`ended = "error"`，异常信息写入 `error`。

### `IdlePolicy` (`idle`)

一个每步都把当前关节位置作为位置目标发送的 `Policy`。它什么都完成不了，所以每个 episode 都会耗尽预算。
用它在没有模型的情况下检查套件的种子、预算和场景设置。

## 注册表和 entry point

基准和 policy 按名字查找。内置的在导入 `hibench` 时注册；其他包通过 entry point 添加自己的，在第一次查找
未知名字时（以及调用 `available_*()` 时）加载：

```toml
[project.entry-points."hibench.benchmarks"]
mybench = "mypkg.bench:MyBenchmark"

[project.entry-points."hibench.policies"]
mypolicy = "mypkg.policy:MyPolicy"
```

| 函数 | 含义 |
|---|---|
| `register_benchmark(name)` / `register_policy(name)` | 类装饰器；设置 `cls.name`。名字已被占用时抛出 `ValueError`，类不是 `Benchmark` / `Policy` 时抛出 `TypeError` |
| `get_benchmark(name)` / `get_policy(name)` | 返回类；找不到时抛出列出可用名字的 `KeyError`。`get_policy` 也接受路径写法（见下） |
| `make_benchmark(name, **options)` / `make_policy(name, **options)` | 构造一个实例 |
| `available_benchmarks()` / `available_policies()` | 排好序的名字，包括 entry point 提供的 |

把重量级导入（仿真器、torch、模型客户端、agent SDK）放在 entry point 指向的模块之外，或放进函数内部，这样
`hibench list` 保持快速，也能在没有它们时工作。

policy 也可以按类所在的位置指定，不用注册（`get_policy`、`make_policy` 和 `hibench run --policy` 都接受）：

- `path/to/file.py:ClassName` 按文件加载；最后一个 `:` 前面以 `.py` 结尾时算文件。相对路径从当前目录算，`~` 会展开。
  只支持 POSIX 路径。
- `pkg.module:ClassName` 按模块导入。

`ClassName` 可以带点（`Outer.Inner`），必须是 `Policy` 的子类（否则抛出 `TypeError`；文件、模块或类不存在时抛出
`FileNotFoundError`、`ModuleNotFoundError` 或 `AttributeError`）。一个文件只加载一次，模块名是
`_hibench_policy_<解析后路径的哈希>`，不会遮住 `sys.path` 上同名的模块。这个类不注册：运行身份用它的 `name`，`name`
为空时用类名，路径记在 `meta["policy_source"]`，所以同一个文件放在两个检出里还是同一次运行。名字找不到时，`KeyError`
会提示路径写法。方法仓库把和 hiBench 的胶水做成这样一个脚本，放在核心包之外：hiVLA、hiAgent 的是各自仓库里的
`examples/benchmark/hibench_policy.py`。这种文件 import 的 `hivla` 或 `hiagent` 没装时，`ModuleNotFoundError` 会说明 benchmark 的
环境里要装哪个客户端（`hivla[client]`，或者 `hiagent` 加 `hirobot[mcp]`）。

## run_benchmark

```python
run_benchmark(benchmark, policy, *, task_ids=None, trials=None, max_steps=None,
              continue_on_error=False, on_episode=None, meta=None, done=(),
              on_evaluator=None, on_episode_start=None, first_trial=0,
              track="standard") -> SuiteResult
```

| 参数 | 含义 |
|---|---|
| `task_ids` | 要运行的任务；`None` 运行全部。每个 worker 传入一个切片，再[合并](#合并-worker)结果 |
| `trials` | 每个任务的 episode 数；`None` 使用各任务的 `trials` |
| `max_steps` | 覆盖步数预算，两个赛道都适用；`None` 使用 `Benchmark.max_steps(task)` 乘以赛道的倍数 |
| `continue_on_error` | 把 policy 抛异常的 episode 记为失败（`ended = "error"`）并继续。默认关闭，这样模型服务器挂掉时运行会停止，而不是记一串零分 |
| `on_episode` | 每个 episode 之后以 `(task, record)` 调用，例如一个 `EpisodeLog` |
| `meta` | 写入结果 `meta` 的额外条目 |
| `done` | 已经运行过的 episode（续跑的日志）。它们的 `(task_id, trial)` 对会被跳过并保留在结果中；所有试验都已完成的任务根本不会构建 |
| `on_evaluator` | 每个要运行的任务调用一次，参数 `(evaluator, task)`：在它的 `Evaluator` 建好之后、第一个 episode 之前。例如挂一个 listener（`--monitor` 在这里绑定实时 monitor） |
| `on_episode_start` | 每个由 policy 运行的 episode 开始前（`begin` 之后）以 `(task, episode)` 调用；`done` 里的不调用 |
| `first_trial` | 每个任务从第几个 trial 开始，每个 trial 用评测协议给它的种子 |
| `track` | 评测赛道，见[赛道](#赛道)。`"agent"` 给每个 episode 套件步数预算的 3 倍 |

调用顺序：`policy.setup()`；每个任务，`make_robot(task)`（或 `policy.robot()`）包装进一个 `Evaluator`；
每次试验，`begin` → `policy.rollout` → `finish` → `judge` → `episode_metrics`；然后每个任务调用 `close()`，
最后调用 `policy.teardown()`。

`run_spec(benchmark, policy, *, trials=None, max_steps=None, track="standard")` 返回决定两次运行是否为同一次运行的
内容：基准名字和 `version`、基准选项、policy 名字和选项、`trials` / `max_steps` 覆盖值，agent 赛道上还有 `track` 和
`step_factor`。`run_meta(...)` 再加上切片和环境，见[结果](#结果)。

### 赛道

赛道是给某一类 policy 的步数预算。所有赛道的任务、种子、场景和成功判定都一样。

| 赛道 | 步数预算 | 给谁用 |
|---|---|---|
| `standard` | 套件的 `max_steps`（评测协议的） | VLA policy，以及要和论文数字比的一切 |
| `agent` | `ceil(3 * max_steps)`（`hibench.runner` 里的 `AGENT_STEP_FACTOR`、`TRACKS`） | 通过技能动作的 agent：hiUI 的一次移动或夹爪动作要 10 到 20 个 LIBERO 步，agent 还要花步数观察和纠正 |

`step_budget(benchmark, task, *, track="standard", max_steps=None)` 给出一个 episode 的预算；`--max-steps` /
`max_steps=` 在两个赛道上都能覆盖它。`max_wall_s` 在所有赛道上一样。它从 reset 起按主机时钟计，所以 policy 等模型
的时间算在里面；模型思考时步数不动。

standard 运行的 spec 里没有 `track` 键，所以和有赛道之前写的 standard 结果一致。agent 运行的 spec 有
`"track": "agent"` 和 `"step_factor": 3`，所以 `merge` 和 `--resume` 不会把它和 standard 运行合在一起，agent 的分数
也不能和 standard 的比。打印的报告会标上 `[agent track, 3x step budget; not comparable to standard runs]`。

## 结果

### `EpisodeRecord`

一个 episode，由评测器判定。

| 字段 | 类型 | 含义 |
|---|---|---|
| `task_id`, `trial`, `seed` | `int`, `int`, `int \| None` | 是哪个 episode |
| `success` | `bool` | 判定结果（`Benchmark.judge`）；`ended = "error"` 时为 `False` |
| `ended` | `str` | 结束原因：`success`、`done`、`max_steps`、`max_wall_s`、`policy_returned` 或 `error`（见 [Evaluator](#evaluator)） |
| `error` | `str` | `ended = "error"` 时为 `"<Exception>: <message>"` |
| `steps` | `int` | 自复位以来的动作数加空闲步数 |
| `sim_s` | `float \| None` | 从复位到结束的仿真秒数（`now()` 之差）；机器人不是 `simulated` 时为 `None` |
| `wall_s` | `float` | 从复位到结束的墙钟秒数。它包括推理、渲染和调度，所以只在相同硬件上比较；`steps` 和 `sim_s` 可以跨机器比较 |
| `reward` | `float` | 环境最后的 `reward` |
| `self_success`, `self_summary`, `self_metrics` | `bool \| None`, `str`, `dict[str, Any]` | policy 的 `SelfReport`；从不计分。`self_metrics` 出现之前写的结果，读进来时它是 `{}` |
| `metrics` | `dict[str, float]` | 基准的 `episode_metrics` |
| `action_modes` | `list[str]` | 这个 episode 发过的动作的 `ControlMode` 值，按首次使用排序（不含 `idle_step` 和技能调用）。`SuiteResult.action_modes` 和结果文件顶层的 `action_modes` 是所有 episode 的并集，所以用了套件原生接口以外的模式（例如 LIBERO 上的 `cartesian`）的运行会在结果里显示出来。这个字段出现之前写的结果，读进来时它是 `[]` |
| `max_steps` | `int \| None` | 这个 episode 实际用的步数预算：套件的预算乘赛道倍数，或 `--max-steps` 的覆盖值。没有步数上限时为 `None`，这个字段出现之前写的结果读进来也是 `None` |

### `TaskResult`

`task_id`、`name`、`instruction`、`episodes`（预期的试验数）、`successes` 和 `records`（它的
`EpisodeRecord`）。属性：`success_rate`、`success_ci95`（Wilson 区间，见 [stats](#置信区间hibenchstats)）和
`metrics`（每个指标在报告它的 episode 上的均值）、`max_steps`（它的 episode 用的预算；episode 没记录或不一致时为 `None`）和 `effort`（`steps_mean`、`steps_max`、`wall_s_mean`：用掉的步数和墙钟时间，没有 episode 时为 `None`；在汇总 JSON 里这三个键和 `max_steps` 直接放在每个 `per_task` 条目中）。agent 自己的计数，比如 `agent_actions`，从它的 `SelfReport.metrics` 进每个 episode 的 `self_metrics`，是 policy 自己报的数。每次读取时都从 `records` 重新计算汇总值，所以合并后和重新加载的
结果与新跑出的结果一致。

### `SuiteResult`

| 成员 | 含义 |
|---|---|
| `benchmark`, `tasks`, `episodes`, `meta` | 字段：名字、`TaskResult` 列表、`EpisodeRecord` 列表、运行是如何产生的 |
| `track` | `meta["spec"]["track"]`，没有时为 `standard`；汇总 JSON 顶层也有这个键 |
| `num_episodes`, `successes`, `success_rate`, `metrics` | 在已运行的 episode 上统计（微平均） |
| `complete` | 套件的每个任务都跑完了所有试验。对切片、未完成的运行，或没有 `meta["suite_task_ids"]` 的结果为 `False` |
| `summary() -> dict` | 套件的平均值，见下文；除非 `complete`，否则平均值为 `None` |
| `groups() -> dict` | 按每个 `report_groups` 键和标签值，给出该组任务的同样的 dict；任务没有全部运行的组，平均值为 `None` |
| `to_dict()` / `from_dict(data)` | 汇总 JSON（`hibench run --out`），以及反向转换 |
| `merge(parts)` | 类方法，见[合并 worker](#合并-worker) |

`summary()` 以及 `groups()` 中的每个组：

| 键 | 含义 |
|---|---|
| `complete` | 该组的所有任务都跑完了所有试验 |
| `tasks`, `tasks_complete`, `tasks_expected` | 已有的任务数、已完成的任务数，以及套件或组中的任务数 |
| `episodes` | 已有的 episode 数 |
| `micro_success_rate`, `micro_ci95` | 所有 episode 合在一起的成功率，及其 Wilson 区间 |
| `macro_success_rate`, `macro_ci95` | 各任务成功率的均值，及其分层区间。与论文中按任务平均的数值比较时用这个 |

不完整的集合对这四项都报告 `None`，而不是对已运行部分求平均：部分均值看起来像套件分数，但它不是。每个任务的
试验数相同时两个成功率相等；它们的区间不同。

`meta` 包含：

| 键 | 含义 |
|---|---|
| `schema_version` | 结果文件的布局版本（`1`） |
| `spec` | 这次运行的身份，来自 `run_spec`：`benchmark`、`benchmark_version`、`options`、`policy`、`policy_options`、`trials`、`max_steps`，agent 赛道上还有 `track`、`step_factor` |
| `task_ids` | 这次运行覆盖的任务 |
| `policy_location` | 给出的 policy `location_options`（如 `endpoint`）；不放进 `spec` |
| `policy_source` | policy 按路径加载时的 `file.py:Class` / `module:Class`；只在按路径指定时有，不放进 `spec` |
| `suite_task_ids`, `groups` | 整个套件的任务 id，以及每个 `report_groups` 键和标签值包含的任务 id；用于 `complete` |
| `versions` | `hibench`、`hirobot`、`python` 和 `git`（hiBench checkout 的 commit，有本地修改时带 `-dirty`；已安装的包为 `null`） |
| `host`, `started`, `finished` | 机器，ISO-8601 UTC 时间 |
| `resumed_episodes` | `--resume` 时从日志中取回的 episode 数 |
| `hosts`, `workers`, `policy_locations`, `wall_s`, `episodes_per_hour` | 合并之后才有；`policy_locations` / `policy_sources` 列出各个不同的 `policy_location` / `policy_source`；后两项需要 `--wall-s` |

## Episode 日志与续跑

`hibench run` 在每个 episode 结束时追加一行 JSON。第一行是 `{"header": meta}`（这次运行的 `meta`）；之后每行是
一个 `EpisodeRecord`。每行写入后立即 flush 并同步到磁盘，所以崩溃最多丢失正在运行的那个 episode。

| 名字 | 含义 |
|---|---|
| `EpisodeLog(path, meta)` | 只追加的写入器，用作 `on_episode` 回调。文件是新的或为空时写入 header；已有的日志保留它的 header。追加前会截掉被截断的最后一行。是上下文管理器；`close()` |
| `read_episodes(path) -> (header, records)` | 读取日志。没有换行符的最后一行（写到一半时崩溃）会被丢弃并给出警告，它的 episode 会重新运行。任何其他无法读取的行，或缺少 header，都抛出 `ValueError` |
| `check_resumable(header, meta, path)` | 抛出 `ValueError`，列出不同的 `spec` 键；header 没有 spec 时也抛出 |

在 Python 中续跑：

```python
header, done = read_episodes("run.episodes.jsonl")
check_resumable(header, run_meta(bench, policy), "run.episodes.jsonl")
result = run_benchmark(bench, policy, done=done, on_episode=EpisodeLog("run.episodes.jsonl", header))
```

## 合并 worker

`SuiteResult.merge(parts)` 合并多个 worker 的结果，这些 worker 各自运行同一次运行的一个切片（`--tasks`），或分摊了
同一个任务的试验。它按任务求和并保留每个 episode。以下情况抛出 `ValueError`：

- `parts` 为空，或其中的基准名字不同；
- 某个部分没有 `meta["spec"]`（在记录运行 spec 之前写入的）：它无法判断这些部分是否来自同一次运行，所以不去猜；
- spec 不同（错误信息会列出不同的键）：把不同 checkpoint、选项或评测协议版本合在一起，得到的数字不属于任何一次运行；
- 两个部分报告了相同的 `(task_id, trial)`。

`task_ids`、主机和时间可以不同。合并后的 `meta` 保留 spec、`task_ids` 的并集、排好序的 `hosts`、最早的
`started`、最晚的 `finished` 以及 `workers` 数量。

## 置信区间（hibench.stats）

只依赖标准库。机器人套件每个任务跑 20 到 50 次试验，成功率常接近 0 或 1，此时正态近似的区间宽度会坍缩为零；
这些区间在那里仍保持覆盖率。

| 函数 | 含义 |
|---|---|
| `wilson_interval(successes, n, confidence=0.95) -> (low, high)` | Wilson score 区间；`n = 0` 时为 `(0.0, 1.0)`。用于单个任务和合并后的（微平均）成功率 |
| `stratified_interval(counts, confidence=0.95) -> (low, high)` | 用于各任务成功率的宏平均；`counts` 为 `[(successes, n), ...]`。每个任务的方差使用 Agresti-Coull 调整（Wilson 中心），所以处于 0/n 或 n/n 的任务仍会增加宽度。以原始宏平均为中心，截断到 `[0, 1]`。没有任务或某个任务 `n = 0` 时抛出 `ValueError` |
| `consistent_with(successes, n, reference_rate, confidence=0.95) -> bool` | 已发表的成功率是否落在本次运行的 Wilson 区间内：用来检查移植是否复现了基线 |

## CLI

```
hibench list                                   # registered benchmarks
hibench policies                               # registered policies
hibench tasks BENCH [-o KEY=VALUE ...]         # a benchmark's tasks
hibench describe BENCH|--all [-o KEY=VALUE ...] [--track T] [--json] [--no-check]  # 机器人、任务、能不能跑
hibench run BENCH --policy NAME [options]      # evaluate
hibench merge A.json B.json ... [--wall-s S] [--out OUT.json]
hibench setup SUITE [--check] [--json] [-y]    # 系统检查、建环境、下数据、idle 冒烟
hibench install SUITE [--dry-run] [--home H]   # 建套件的环境
hibench fetch SUITE                            # 只下资源
hibench status [SUITE ...]                     # 装了什么
```

`setup`、`install`、`fetch`、`status` 读每个套件的 `install.toml`，选项和退出码见
[安装套件](benchmarks/README.zh-CN.md#安装套件)。

`hibench run` 的选项：

| 选项 | 含义 |
|---|---|
| `--policy NAME` | policy（必填）：注册名、`path/to/file.py:ClassName` 或 `pkg.module:ClassName`（见[注册表](#注册表和-entry-point)） |
| `-o`, `--option KEY=VALUE` | 基准选项，可重复。值能按 JSON 解析时就按 JSON 解析（`trials=5` 是 int，`suite=libero_10` 是字符串） |
| `-p`, `--policy-option KEY=VALUE` | policy 选项，可重复，解析方式相同 |
| `--tasks IDS` | 任务 id 和范围，例如 `0-9` 或 `0,2,4`；默认全部 |
| `--trials N` | 每个任务的 episode 数；默认取评测协议的设定 |
| `--first-trial K` | 每个任务从第几个 trial 开始：跑第 `K` 到 `K+N-1` 个 trial，每个用完整评测时的种子。默认 0。不为 0 时记在 `meta.first_trial` |
| `--track {standard,agent}` | 评测赛道，默认 `standard`。`agent` 给每个 episode 套件步数预算的 3 倍，并把赛道记进 `spec`；见[赛道](#赛道) |
| `--max-steps N` | 覆盖步数预算，两个赛道都适用；默认使用每个任务的预算乘以赛道的倍数 |
| `--continue-on-error` | 把 policy 抛异常的 episode 记为失败并继续 |
| `--out X.json` | 写入汇总 JSON（`SuiteResult.to_dict()`） |
| `--episodes P.jsonl` | episode 日志；配合 `--out X.json` 时默认为 `X.episodes.jsonl` |
| `--resume` | 继续同一次运行的 episode 日志，跳过已记录的 episode。不加此选项时，已存在的非空日志会报错：不追加也不覆盖任何内容 |
| `--monitor PATH.sock` | 把运行实时推到一个本地 AF_UNIX socket，供 hiUI 这类查看器使用。需要 `pip install 'hirobot[live]'`。默认关闭，不进 `spec` 和 `meta`：加不加它是同一次运行（续跑和合并不受影响）。见[实时 monitor](#实时-monitor) |
| `--monitor-max-side N` | 配合 `--monitor`：把相机画面缩到最长边不超过 `N` 像素（即 hiRobot `LiveMonitor` 的 `max_side`；不给时用它的默认值 320）。给相机本身的尺寸就是不缩，例如 RoboDojo 640x480 的相机给 640。和 `--monitor` 一样不改变这次运行的身份 |

`run` 每个 episode 打印一行，然后打印每个任务的成功率及其 95% 区间、每个报告分组，以及套件的微平均和宏平均（或
`partial (k/n tasks complete)`）。`merge --wall-s` 记录整个运行的墙钟时间和每小时 episode 数。

`hibench run` 被 Ctrl-C（SIGINT）或 SIGTERM 停下时，会关闭 evaluator、调用 `policy.teardown()`、关闭 episode
日志和 monitor，打印 `hibench run: interrupted`，退出码 130。正在跑的那个 episode 不写进日志（`--resume` 会重跑
它），`--out` 也不写。

### describe

`hibench describe BENCH` 打印一个套件是什么；加 `--json` 输出给程序读，例如 hiUI 的启动器。生成描述时不导入仿真器。
就绪检查和 `hibench setup BENCH --check` 是同一个检查，在套件的环境里跑；`--no-check` 跳过它，`ready` 为 `null`。
`--track agent` 在 `tasks[].max_steps` 里给出 agent 赛道的预算，条目里加 `"track": "agent"`，`one_episode` 里加
`--track agent`。
`-o KEY=VALUE` 传基准选项，例如 `-o suite=libero_10` 看这个变体的任务。`--all` 用默认选项描述所有注册的基准。

```json
{"tool": "hibench", "schema": 1, "suites": [{
  "name": "libero", "simulator": "robosuite", "trials": 50,
  "robot": {"name": "libero-panda", "kind": "arm", "dofs": 7, "joints": ["joint1", "..."],
            "floating_base": false, "control_hz": 20,
            "end_effectors": [{"name": "eef", "gripper": true}],
            "cameras": [{"name": "agentview", "width": 256, "height": 256}, "..."],
            "action_modes": ["cartesian_delta", "cartesian"]},
  "tasks": [{"id": 0, "name": "pick_up_the_black_bowl_...", "instruction": "pick up the black bowl ...",
             "trials": 50, "max_steps": 220, "max_wall_s": null}, "..."],
  "variants": {"option": "suite", "values": ["libero_spatial", "..."], "default": "libero_spatial",
               "current": "libero_spatial", "changes_tasks": true,
               "robots": {"libero_spatial": {"name": "libero-panda", "...": "..."}, "...": "..."}},
  "ready": {"ok": true, "reason": "", "env": "hibench-libero", "prefix": "...", "python": ".../bin/python",
            "missing": []},
  "one_episode": ["--tasks", "{task}", "--trials", "1", "--first-trial", "{trial}"],
  "tracks": {"standard": {"step_factor": 1}, "agent": {"step_factor": 3}}}]}
```

- 字段改了含义或去掉时 `schema` 加一；加新字段不改。
- hiBench 不知道的值是 `null`。
- `trials` 是各任务里最小的 trial 数；每个任务自己的数是 `tasks[].trials`。
- 没有选项会改变套件时 `variants` 为 `null`。`changes_tasks` 说明这个选项是改任务列表（LIBERO 的 `suite`），
  还是只改机器人的控制方式（LocoManiLab 的 `wbc`，改的是 `robot.action_modes`）。`variants.robots` 给出每个取值的
  `robot`（字段相同，建不出来时为 `null`），一次调用就能看到各变体的动作模式；环境检查只跑一次。
- 没有 `install.toml` 的套件 `ready.ok` 为 `null`（hiBench 查不了）。否则 `ready.missing` 列出每个没就绪的必需项，
  `ready.reason` 把它们和该做什么连起来，例如 `robodojo-root: export ROBODOJO_ROOT=...`。
  `ready.env` 是 `setup` 找到的 conda 环境（具名的 `hibench-<suite>` 环境或 prefix）。
- `tasks[].assets` 说这个任务的资源在不在本机：`true`、`false`，套件不查时为 `null`（`Benchmark.task_assets(task)`，
  只查文件、不 import 仿真器；目前只有 RoboDojo 查，读的是运行 `describe` 的进程里的 `$ROBODOJO_ROOT` 或 `-o root=`，
  两者都没有时为 `null`）。启动器可以把 `false` 的任务置灰。`setup BENCH --check` 在 `task-assets` 一项里给出数目。
- `tracks` 列出每个[赛道](#赛道)和它的步数倍数，加不加 `--track` 都有。
- `one_episode` 是跑一个 episode 时 `hibench run BENCH` 后面的参数；填上 `{task}` 和 `{trial}`，再加 `--policy` 等。

### 实时 monitor

通道是 hiRobot 的 `hirobot.record.live`：每次运行一个 `LiveMonitor`，绑定到每个任务的 evaluator 上。socket
（权限 0600，父目录 0700，结束时删除）、线上格式（每行一个 JSON 对象，`{"type": ..., "t": ...}`）以及 `hello`、
`state`、`frame`、`command` 消息都归 hiRobot，见 hiRobot 的文档。路径要短于平台的 socket 上限（Linux 108 字节，
macOS 104 字节）；别的进程正在监听的路径会报错。

monitor 只转发 policy 自己读到和发出的东西：policy 调 `get_observation()` 时才有状态和相机帧，不会为查看器另外
渲染。内置的 `idle` 在笛卡尔臂上只调 `idle_step()`，所以只有事件，没有状态和画面。monitor 的 `step` 数的是被接受的
`send_action`；evaluator 的步数（把 `idle_step()` 也算进去）看 `episode_end.record.steps`。

hiBench 加的 `{"type": "event", "kind": ...}` 消息：

| `kind` | 字段 |
|---|---|
| `run_start` | `run_id`（`host:started`）、`benchmark`、`policy`、`tasks`（本次运行的任务 id）、`meta`（本次运行的 `meta`，和 episode 日志首行相同） |
| `episode_start` | `task_id`、`trial`、`seed`、`instruction`、`max_steps`、`max_wall_s` |
| `scene` | `task_id`、`trial`、`format`（`"mjcf"`）、`xml`（整个仿真世界：机器人、桌子和物体，资源路径都是绝对路径，另一个进程用 `mujoco.MjModel.from_xml_string` 就能编译）、`nq` |
| `scene_state` | `qpos`：世界的关节位置，长度等于上一个 `scene` 的 `nq` |
| `episode_end` | `record`：`EpisodeRecord`，和 episode 日志里的一样 |
| `run_end` | `summary`（`SuiteResult.summary()`，中断时为 `null`）、`interrupted` |

只有 driver 带 MuJoCo 世界的套件才发 `scene` 和 `scene_state`：libero、libero_plus、libero_pro、libero_mem、
vla_arena、robocasa 和 robocasa365。每次 reset 后、这个 episode 的第一个 `scene_state` 之前发一次 `scene`；世界的
大小变了会再发，新客户端连上也会再发（hiRobot 不重放它）。`scene_state` 每秒最多 `state_hz` 次。两者都由 evaluator
在 policy 的 reset 和每一步之后发出，所以 `idle` 也看得到。没有客户端连着时什么都不算。一行 `scene` 大约 100 KB
（LIBERO、VLA-Arena）到 500 KB（RoboCasa365 的厨房）。它们只给人看：driver 的钩子（`_scene_mjcf`、`_scene_qpos`）
是私有的，evaluator 不会把它们转给 policy，否则 policy 能读到每个物体的位姿。
