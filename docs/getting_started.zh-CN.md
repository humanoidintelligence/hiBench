# 入门

[English](./getting_started.md) | **简体中文**

README [快速开始](../README.zh-CN.md#快速开始)之后的内容：能续跑、能拆给多个 worker 的长时间运行，以及为你自己的系统写一个 policy。

- [长时间运行：续跑和拆分](#长时间运行续跑和拆分)
- [编写 policy](#编写-policy)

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

单独一部分报告 `partial (2/3 tasks complete)` 而不是平均值；合并后的汇总才有套件的平均值。episode 日志的格式和合并规则见
[API 参考](api.zh-CN.md#episode-日志与续跑)。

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

episode 期间机器人允许和拒绝什么，见 API 参考中的 [Policy](api.zh-CN.md#policy) 和
[Evaluator](api.zh-CN.md#evaluator)。
