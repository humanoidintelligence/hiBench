# hiBench: A Unified Benchmark Layer for Evaluating Robot Policies

**English** | [简体中文](./index.zh-CN.md) · [GitHub](https://github.com/humanoidintelligence/hiBench) · [Changelog](../CHANGELOG.md)

hiBench evaluates a robot system, **a VLA model or an LLM agent, in simulation
or on a real robot**, under each benchmark's published protocol, and reports
scores that compare across systems and runs. The system under evaluation drives
an ordinary [hiRobot](https://github.com/humanoidintelligence/hiRobot) `Robot`;
that robot enforces the protocol and keeps the score.

- **One benchmark layer, many suites**: humanoids, not only arms. Humanoid
  whole-body and loco-manipulation suites (RoboCasa GR-1, SIMPLE, EgoBench,
  BiGym, LocoManiLab, LocoMan, HumanoidDojo) sit next to single-arm, dual-arm,
  dexterous-hand, mobile-manipulation and navigation suites, and each runs under
  the protocol of its published evaluation code.
- **Policy and evaluation kept apart**: a policy sees a plain `hirobot.Robot`
  with no benchmark API, so code written for a real robot runs on a benchmark
  unchanged. That robot is an `Evaluator` that forces the seed, counts steps,
  latches success and refuses commands once the episode is over; the benchmark
  gives the verdict, and what the system says about itself is recorded, never
  scored. A method can run as a server in its own environment, and hiBench
  depends on hiRobot only.
- **Natively agent friendly**: a `Policy` runs one whole episode, so an LLM agent
  that observes, plans and calls skills is scored the same way as a VLA that
  sends an action every step.
- **One-command setup**: `hibench setup <suite>` checks the machine (GPU and
  driver, EGL / OSMesa / Vulkan, disk), builds the suite's conda environment,
  fetches its assets and ends with a short `idle` run; `--check` only reports
  what is missing.

![hiBench architecture: a Benchmark builds an env driver per task, run_benchmark wraps it in an Evaluator, a hiRobot Layer that forces the seed, counts steps, times the episode and latches success; the Policy under evaluation drives the Evaluator as a plain Robot, and the Evaluator and the benchmark's judge give the verdict that goes into the results.](../assets/architecture.png)

A `Benchmark` builds one hiRobot driver per task; `run_benchmark` wraps it in an
`Evaluator`, which the `Policy` drives as a plain `Robot` and which, with the
benchmark's `judge`, gives the verdict. See [Architecture](architecture.md).

> [!WARNING]
> **Status: early development.** APIs are unstable and subject to change. The
> simulator suites run in simulation but have no model baseline yet. hiVLA and
> hiAgent connect through glue scripts in their own repos; each has run only a
> few LIBERO episodes so far (the agent has no successful one yet).
>
> **Safety on real robots.** A robot under software control can injure people and
> damage itself. Read this repository carefully before running it on hardware,
> and hiRobot's [setup guide](https://github.com/humanoidintelligence/hiRobot/tree/main/docs/setup)
> for your robot.
> Debug in simulation until it works, then move to the real robot step by step:
> read-only first, then the robot hung on a gantry at low gains, with an e-stop
> within reach and nobody inside the robot's reach.

## Supported benchmarks

| Category | Suites |
|---|---|
| Toy | `reach` (no dependencies) |
| Single arm | `metaworld` · `libero` · `libero_plus` · `libero_pro` · `libero_mem` · `vla_arena` |
| Dual arm | `robotwin` · `domino` · `robodojo` |
| Dexterous hand | `adroit` · `handson` |
| Humanoid | `robocasa` · `simple` · `egobench` · `bigym` · `locomanilab` · `locoman` · `humanoiddojo` |
| Mobile manipulation | `robocasa365` · `behavior` |
| Navigation | `vln_ce` |
| Bridge | `vla_eval`: SimplerEnv, LIBERO, RoboCasa v0.2, CALVIN |

No suite has a model baseline yet. Each suite's protocol, extra, install steps and
status are on its page in [Benchmarks](benchmarks/README.md).

## Install

hiBench needs Python 3.9 or later and hiRobot 0.0.16 or later, which
is not on PyPI, so install it from its repository first.

```bash
pip install 'hirobot @ git+https://github.com/humanoidintelligence/hiRobot.git'
git clone https://github.com/humanoidintelligence/hiBench.git && cd hiBench
pip install -e .                 # core: contracts, runner, CLI, the reach suite
# extras: one per simulator suite (see docs/benchmarks/) · dev (pytest, ruff)
pip install -e '.[dev]' && python -m pytest   # no simulator, GPU or network needed
```

For a simulator suite, `hibench setup <suite>` checks the machine, builds the
suite's environment and ends with a short `idle` run; `--check` only reports what is
missing ([Install a suite](benchmarks/README.md#install-a-suite)).

## Quick start

**Without a simulator.** The built-in `reach` suite needs nothing beyond the core.
List benchmarks, policies, and the tasks of one benchmark:

```bash
hibench list                       # reach
hibench policies                   # idle
hibench tasks reach -o trials=2
```

Run a policy on a benchmark. The `idle` policy holds the start pose, so every
episode runs out its step budget; use it to check a suite's wiring without a model.

```bash
hibench run reach --policy idle -o max_steps=10 --out run.json
```

It prints one line per episode, then each task's rate with its 95% interval and
the suite's micro and macro averages.

**From Python.**

```python
from hibench import Policy, make_benchmark, run_benchmark
from hirobot import Action, ControlMode

def act(obs, episode):
    return Action(mode=ControlMode.POSITION, joint_target=obs.extra["goal"])

result = run_benchmark(make_benchmark("reach", trials=3), Policy(act=act))
print(f"{result.success_rate:.0%} over {result.num_episodes} episodes")   # 100% over 9 episodes
```

**On a simulator suite.** Simulator SDKs conflict with each other, so each
simulator suite gets an environment of its own with hiRobot, hiBench and the
extra named after the suite; suites import their SDK only when a scene is built.
`hibench install <suite>` builds that environment for suites with an install
manifest (`src/hibench/benchmarks/<suite>/install.toml`); for the others,
[Install a suite](benchmarks/README.md#install-a-suite) and the suite's page list the
steps. Then the same `idle` check works on it:

```bash
pip install -e '.[metaworld]'      # in the suite's own environment
MUJOCO_GL=egl hibench run metaworld --policy idle --trials 1 --tasks 0 -o max_steps=20
```

[Getting started](getting_started.md) goes on from here.

## Pages

| Page | What is in it |
| --- | --- |
| [Getting started](getting_started.md) | Long runs (resume, split across workers), write a policy, run a method in its own environment |
| [Benchmarks](benchmarks/README.md) | Every suite with its protocol and extra, installing a suite, shared options, checking a port, adding a benchmark; one page per suite |
| [Architecture](architecture.md) | Benchmark, Evaluator, Policy and judge, and how a run is scored |
| [API reference](api.md) | What you import from `hibench`, the CLI, the result format |
