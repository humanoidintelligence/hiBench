# 入门

[English](./getting_started.md) | **简体中文**

README [快速开始](../README.zh-CN.md#快速开始)之后的内容：能续跑、能拆给多个 worker 的长时间运行，以及为你自己的系统写一个 policy。
本页用到的文件在 [`examples/`](../examples/README.md) 里；复制过去，在仓库根目录运行。

- [长时间运行：续跑和拆分](#长时间运行续跑和拆分)
- [编写 policy](#编写-policy)
- [方法在自己的环境里运行](#方法在自己的环境里运行)

## 长时间运行：续跑和拆分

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

[`examples/split_and_merge.sh`](../examples/split_and_merge.sh) 跑的就是这三条命令，会量墙钟时间，各部分写到 `OUT_DIR`
（默认是一个临时目录）。

单独一部分报告 `partial (2/3 tasks complete)` 而不是平均值；合并后的汇总才有套件的平均值。episode 日志的格式和合并规则见
[API 参考](api.zh-CN.md#episode-日志与续跑)。

## 编写 policy

最小的一个是 [`examples/my_policy.py`](../examples/my_policy.py)：继承 `Policy`，实现 `act`，设 `name`。

```bash
hibench run reach --policy examples/my_policy.py:MyPolicy -p gain=0.5
```

1. **继承 `Policy`**，实现 `act(observation, episode) -> Action`，或者把 `act=` 传给 `Policy`。默认的
   `rollout(robot, episode)` 先 connect、reset，然后每个观测发一个动作，直到 `robot.done`（或某条命令抛出 `EpisodeOver`），
   最后 disconnect；它不控制节奏，所以面向真机的 policy 要自己控制节奏。不是逐步出动作的系统（agent、真机栈）改为覆盖
   `rollout`。把 `robot` 当作任意一个 hiRobot 机器人；`episode` 带有指令、种子和预算。
2. **每个任务的驱动调用都在同一个线程上**：调用 `rollout` 的线程，或 policy 自己持有的一个线程。
3. **在命令行里按类所在的位置指定它**：`--policy path/to/my_policy.py:MyPolicy` 按文件加载，
   `--policy mypkg.bench:MyPolicy` 按模块导入。给类设 `name` 类属性（没设就用类名）：运行的身份记的是这个名字，不是路径，
   所以同一个文件放在别的检出里也能续跑、能合并。路径记在 `meta["policy_source"]`。包也可以改为注册一个短名字：
   ```toml
   [project.entry-points."hibench.policies"]
   mypolicy = "mypkg.bench:MyPolicy"
   ```
   `hibench run -p key=value` 给的选项作为关键字参数传入。它们被记为这次运行的身份，所以把标识模型的东西（checkpoint
   路径或哈希）作为一个选项。例外是 `endpoint`（以及 `Policy.location_options` 里的其他名字）：它说的是系统在哪里运行，
   不是哪个系统，所以记在 `meta["policy_location"]`，不算进身份。

episode 期间机器人允许和拒绝什么，见 API 参考中的 [Policy](api.zh-CN.md#policy) 和
[Evaluator](api.zh-CN.md#evaluator)。

## 方法在自己的环境里运行

benchmark 的环境和方法的环境常常装不到一起：LIBERO 要 numpy 1.24 和 robosuite 1.4，模型要自己的 torch 和 CUDA，agent
要自己的 SDK。这时方法在自己的环境里起一个服务，benchmark 的环境只装方法的轻量客户端。连接两边的 policy 是方法仓库放在
`examples/benchmark/hibench_policy.py` 的胶水脚本，不在方法的核心包里，按路径指定。[`examples/hibench_policy.py`](../examples/hibench_policy.py) 是这种脚本的模板：把每个观测发给
`-p endpoint=`，执行返回的动作；用的是占位的 JSON 协议，各方法换成自己的。实际在用的是 hiVLA 和 hiAgent 的两份：

```bash
# 方法的环境
hivla serve --config <hiVLA checkout>/examples/openpi/pi05_libero.yaml --host 127.0.0.1 --port 8011
hiagent serve --port 8021

# benchmark 的环境（`hibench setup libero` 建的那个）
hibench run libero --policy <hiVLA checkout>/examples/benchmark/hibench_policy.py:HiVlaPolicy \
    -p endpoint=http://127.0.0.1:8011 -p model=<id>
hibench run libero --policy <hiAgent checkout>/examples/benchmark/hibench_policy.py:HiAgentPolicy \
    -p endpoint=http://127.0.0.1:8021 -p agent=rpent -p backend=claude
```

> [!NOTE]
> 胶水脚本 import hiBench 和方法的客户端，所以 benchmark 的环境要装 `hivla[client]`，或者 `hiagent` 加 `hirobot[mcp]`。
> 方法的核心包不 import hiBench，hiBench 也不 import 它们。脚本设了 `name = "hivla"` / `"hiagent"`，所以和以前用注册名跑的
> 结果身份相同。方法包已不再注册这两个名字，所以 `--policy hivla`、`--policy hiagent` 会报错，报错指向这个脚本。

评测协议留在这个进程里：种子、reset、步数和墙钟预算、判定都归 `Evaluator`，方法不能 reset 场景，也改不了分数。VLA 每个
观测回答一次请求；agent 由 policy 开始一个回合，然后调用 policy 为这个回合开的机器人工具。两种情况下，对仿真器的调用都仍在
rollout 线程上：LIBERO 的 EGL 渲染在别的线程上调用时会返回一张损坏的图像，而且不报错。

把套件拆给多个 worker 时，每个 worker 给自己的 `--tasks`；一次只服务一个回合的模型，每个 worker 还要连自己的服务：

```bash
POLICY=<hiVLA checkout>/examples/benchmark/hibench_policy.py:HiVlaPolicy
hibench run libero --policy $POLICY -p endpoint=http://127.0.0.1:8011 -p model=<id> --tasks 0-4 --out w0.json
hibench run libero --policy $POLICY -p endpoint=http://127.0.0.1:8012 -p model=<id> --tasks 5-9 --out w1.json
hibench merge w0.json w1.json --out summary.json
```

`endpoint` 不算进运行的身份，所以两部分能合并，服务换了端口也能续跑。区分模型的是其他选项，所以把模型作为一个
选项传入（`-p model=<id>`）。`hiagent serve` 默认只监听 127.0.0.1；`hivla serve` 用配置里的 `server.host`，所以像上面那样传 `--host 127.0.0.1`。
放在别的主机上的服务等于把机器人控制开放给那个网络。
