# 为 hiBench 做贡献

[English](./CONTRIBUTING.md) | 简体中文

hiBench 按已发表的评测协议运行机器人基准，并通过一个普通的 hiRobot `Robot` 给被评测的系统打分。大多数贡献是添加一个基准
套件、对照已发表的数值检查一个套件，或在另一个包中添加一个 policy。本页说明每类改动需要什么，以便快速评审。

## 准备

hiBench 依赖 [hiRobot](https://github.com/humanoidintelligence/hiRobot) 0.0.16 或更高版本。先安装它（可编辑安装的检出也行），然后：

```bash
git clone https://github.com/humanoidintelligence/hiBench.git && cd hiBench
pip install -e '.[dev]'          # 套件的 extra（'.[libero]' 等）只装在它自己的环境里
python -m pytest                 # 在仓库根目录运行；不需要仿真器、GPU 或网络
ruff check src tests examples    # 行宽 100，目标 py39
```

每个套件都对着假仿真器测试，所以完整的测试集在任何机器上都能跑。仿真器 SDK 只在 `make_robot` 或驱动的 `connect` 中导入，
所以 `import hibench` 和大多数测试不需要它们。需要仿真器的测试在没装时跳过（`pytest.mark.skipif`）。

## 每类改动需要什么

| 改动 | 需要添加 | 不要改动 |
|---|---|---|
| 新基准套件 | 一个包 `src/hibench/benchmarks/<name>/`，含驱动和 `Benchmark`，通过 `hibench.benchmarks` entry point 注册；一个固定版本的 extra；对着假环境的测试；一篇页面 `docs/benchmarks/<name>.md` 及其 `<name>.zh-CN.md`；在 `docs/benchmarks/README.md` 的套件表格中加一行 | `Evaluator`、`runner.py`、其他套件 |
| 修改某个套件的协议 | 改动本身、提升该基准的 `version`，并在它的 docstring 和页面中写明新来源 | 其他套件 |
| 对照已发表数值检查的移植 | 在套件页面的"状态"中写下这次运行（checkpoint、任务集、试验次数、结果及其区间） | 代码，除非检查发现了协议差异 |
| 新 policy | 放在它自己仓库里的一个文件，按路径指定（`--policy file.py:Class`；[模板](examples/hibench_policy.py)），或者一个通过 `hibench.policies` entry point 注册名字的包 | hiBench 核心：核心从不导入模型客户端 |
| 核心（`types.py`、`benchmark.py`、`evaluator.py`、`policy.py`、`runner.py`、结果和日志格式） | 先开一个 issue。每个套件和每份保存的结果都依赖它们 | |

基准页面的[添加基准](docs/benchmarks/README.zh-CN.md#添加基准)中有具体步骤。简要地说：

- 遵循套件已发表数值所出自的评测代码（种子、试验次数、预算、控制频率），并在基准的 docstring 中写明。
- 参考评测客户端对环境做的事（环境种子、稳定步数、图像翻转、动作布局）属于驱动。模型需要的处理（归一化、缩放、action
  chunk）属于 policy。
- 分数来自 `Evaluator` 和 `Benchmark.judge`，从不来自 policy 对自己的报告。
- 如果套件需要 `Robot` 接口约定中没有的东西，在 hiRobot 中修好它，而不是在 policy 的路径上加一个基准 API。
- 不要把本地路径、主机名或密钥放进发布的文件。数据根目录从选项或环境变量读取。

## 测试

- `tests/` 固定了各项接口约定：评测器的规则、结果和合并、episode 日志和续跑，以及每个套件对着它的假环境的行为。改动其中之一
  时，为新行为附上测试。
- 测试跑不了仿真器。请在 pull request 中写明你跑了什么（仿真器版本、任务、试验次数、policy、结果），并把它加到套件页面的
  "状态"中。

## Pull request

- 每个 pull request 一个主题。重构和行为改动分开。
- 测试通过，`ruff check src tests examples` 没有报错。
- 更新被你的改动弄错的文档，英文页面和它的 `.zh-CN.md` 都要改：套件表格、`docs/api.md` 和套件页面。
- 提交信息：一行简短的概述，然后写改了什么、为什么改。

## 报告问题

开一个 GitHub issue，写明基准及其选项、policy、hiBench 和 hiRobot 的提交、仿真器版本，以及完整的报错。分数不对时，附上
汇总 JSON 或 episode 日志。

## 许可证

hiBench 采用 [Apache-2.0](LICENSE) 许可证。提交贡献即表示你同意你的贡献采用相同的许可条款。
