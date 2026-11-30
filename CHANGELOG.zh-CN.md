# 更新日志

[English](./CHANGELOG.md) | 简体中文

每个 hiBench 版本用户看得到的变化，新的在上面。格式参照
[Keep a Changelog](https://keepachangelog.com/zh-CN/1.1.0/)。0.1.0 之前任何版本都可能有不兼容的接口或结果格式
改动，这类改动列在"移除"或"变更"下，并标 **不兼容**。让一个套件的旧成绩不可比的改动，会抬高这个 benchmark 的
`version`。

## [0.0.1] - 2026-11-30

首个公开版本：一个评测层，按各个基准已发表的协议运行它们，并通过一个普通的 hiRobot `Robot` 给 policy 打分。
需要 hiRobot 0.0.9 或更高版本。

### 新增

- **接口约定**：`Benchmark`（任务、场景、种子、预算、`judge`、指标、`version`）、`Policy`（`act` 或 `rollout`，
  真机套件用 `robot()`）和 `Evaluator`——交给 policy 的那个 `hirobot.Layer`，它强制种子、计步、锁存成功，
  并在 episode 结束后拒绝一切指令。
- **运行器和结果**：`run_benchmark`、带微平均和宏平均成功率的 `SuiteResult`、分组汇总和 95% 置信区间
  （`hibench.stats`）、可续跑的逐 episode JSONL 日志，以及给拆分运行的多个 worker 用的 `merge`。
- **命令行**：`hibench list`、`policies`、`tasks`、`run` 和 `merge`。
- **基准**：`reach`（无依赖的玩具套件）、`metaworld`、`libero`、`vla_arena`、`robotwin`、`domino`、`robodojo`、
  `adroit`、`handson`、`robocasa`、`simple`、`egobench`、`bigym`、`locomanilab`、`robocasa365`、`vln_ce`
  和 `vla_eval`，每个都把自己的仿真器做成一个 extra，并有对着假仿真器的测试。目前都还没有模型基线。
- **Policy**：内置的 `idle`，用来不接模型就检查一个套件。

[0.0.1]: https://github.com/humanoidintelligence/hiBench/releases/tag/v0.0.1
