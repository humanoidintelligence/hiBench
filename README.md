# 👋 hiBench: A Unified Benchmark Layer for Evaluating Robot Policies

<div align="center">

<img src="assets/hi_logo.jpg" width="100" alt="Hi logo">

**Author:** [The Humanoid Intelligence Team](https://humanoidintelligence.github.io)

[OpenMOSS Group](https://openmoss.ai) / [Shanghai Innovation Institute](https://www.sii.edu.cn/) / [Fudan University](https://www.fudan.edu.cn/en/)

**English** | [简体中文](./README.zh-CN.md) · **Docs:** [Benchmarks](docs/benchmarks/README.md) · [Getting started](docs/getting_started.md) · [Architecture](docs/architecture.md) · [API reference](docs/api.md) · [Changelog](CHANGELOG.md) · [Contributing](CONTRIBUTING.md)

**Companions:** [hiRobot](https://github.com/humanoidintelligence/hiRobot) · [hiWBC](https://github.com/humanoidintelligence/hiWBC) · [hiVLA](https://github.com/humanoidintelligence/hiVLA) · [hiAgent](https://github.com/humanoidintelligence/hiAgent)

<!-- gallery:start -->
<table>
  <tr>
    <td align="center"><a href="docs/benchmarks/libero.md#the-libero-series"><img src="assets/benchmarks/libero.jpg" width="150" alt="LIBERO series: LIBERO, LIBERO-Plus, LIBERO-PRO, VLA-Arena"><br><sub><b>LIBERO series</b></sub></a></td>
    <td align="center"><a href="docs/benchmarks/vla_eval.md#robocasa"><img src="assets/benchmarks/robocasa_panda.jpg" width="150" alt="RoboCasa series: RoboCasa v0.2 (PandaOmron), RoboCasa GR-1, RoboCasa365"><br><sub><b>RoboCasa series</b></sub></a></td>
    <td align="center"><a href="docs/benchmarks/robotwin.md"><img src="assets/benchmarks/robotwin.jpg" width="150" alt="RoboTwin 2.0 series: RoboTwin 2.0, DOMINO"><br><sub><b>RoboTwin 2.0 series</b></sub></a></td>
    <td align="center"><a href="docs/benchmarks/robodojo.md"><img src="assets/benchmarks/robodojo.jpg" width="150" alt="RoboDojo"><br><sub><b>RoboDojo</b></sub></a></td>
    <td align="center"><a href="docs/benchmarks/vla_eval.md"><img src="assets/benchmarks/vla_eval.jpg" width="150" alt="vla-evaluation-harness"><br><sub><b>vla-evaluation-harness</b></sub></a></td>
  </tr>
  <tr>
    <td align="center"><a href="docs/benchmarks/handson.md"><img src="assets/benchmarks/handson.jpg" width="150" alt="HandsOn: bimanual ROKAE AR5 arms with Wuji dexterous hands"><br><sub><b>HandsOn</b></sub></a></td>
    <td align="center"><a href="docs/benchmarks/egobench.md"><img src="assets/benchmarks/egobench.jpg" width="150" alt="EgoBench"><br><sub><b>EgoBench</b></sub></a></td>
    <td align="center"><a href="docs/benchmarks/simple.md"><img src="assets/benchmarks/simple.jpg" width="150" alt="SIMPLE G1"><br><sub><b>SIMPLE G1</b></sub></a></td>
    <td align="center"><a href="docs/benchmarks/locomanilab.md"><img src="assets/benchmarks/locomanilab.jpg" width="150" alt="LocoManiLab: Unitree G1 loco-manipulation under a whole-body controller"><br><sub><b>LocoManiLab</b></sub></a></td>
    <td align="center"><a href="docs/benchmarks/vln_ce.md"><img src="assets/benchmarks/vln_ce.jpg" width="150" alt="VLN-CE"><br><sub><b>VLN-CE</b></sub></a></td>
  </tr>
</table>
<!-- gallery:end -->

</div>

<!-- toc -->

<details>
<summary><b>Contents</b></summary>

- [Introduction](#introduction)
- [Architecture](#architecture)
- [Repository structure](#repository-structure)
- [Supported benchmarks](#supported-benchmarks)
- [Quick start](#quick-start)
- [Next steps](#next-steps)
- [Contact](#contact)
- [Citation](#citation)
- [Acknowledgements](#acknowledgements)
- [License](#license)

</details>

<!-- /toc -->

## Introduction

hiBench evaluates a robot system, **a VLA model or an LLM agent, in simulation
or on a real robot**, under each benchmark's published protocol, and reports
scores that compare across systems and runs. The system under evaluation drives
an ordinary [hiRobot](https://github.com/humanoidintelligence/hiRobot) `Robot`;
that robot enforces the protocol and keeps the score.

- **One benchmark layer, many suites**: arm, dual-arm, dexterous-hand, humanoid,
  mobile-manipulation and navigation suites, centred on humanoid tasks, each run
  under the protocol of its published evaluation code.
- **The verdict is the benchmark's**: the robot the system drives is an
  `Evaluator` that forces the seed, counts steps, latches success and refuses
  commands once the episode is over. What the system says about itself is
  recorded and never scored.
- **Natively agent friendly**: a `Policy` runs one whole episode, so an LLM agent
  that observes, plans and calls skills is scored the same way as a VLA that
  sends an action every step.
- **Decoupled from the system**: a policy sees a plain `hirobot.Robot` with no
  benchmark API, so code written for a real robot runs on a benchmark
  unchanged. hiBench depends on hiRobot only; none of hiWBC, hiVLA or hiAgent
  depend on it.
- **Results you can pool and check**: one JSON line per episode, so a crashed
  run resumes; workers that split a suite merge into one summary, and parts of
  different runs are refused. Every rate comes with a 95% confidence interval.
- **Sim and real, one result format**: real-robot suites use the system's own
  robot, limit episodes by wall-clock time and take the verdict from the
  benchmark's `judge` (for example an operator).

> [!WARNING]
> **Status: early development.** APIs are unstable and subject to change. The
> simulator suites run in simulation but have no model baseline yet; the
> policies for hiVLA and hiAgent are planned.
>
> **Safety on real robots.** A robot under software control can injure people and
> damage itself. Read this repository carefully before running it on hardware,
> and hiRobot's [setup guide](https://github.com/humanoidintelligence/hiRobot/tree/main/docs/setup)
> for your robot.
> Debug in simulation until it works, then move to the real robot step by step:
> read-only first, then the robot hung on a gantry at low gains, with an e-stop
> within reach and nobody inside the robot's reach.

## Architecture

![hiBench architecture. Inside hiBench: a Benchmark (tasks, trials, seeds, step and time budgets, make_robot, judge, version) builds an env driver per task, one hiRobot Robot per suite, listed by embodiment: the toy reach, single arm (metaworld, libero, vla_arena), dual arm (robotwin, domino, robodojo), hand (adroit), humanoid (robocasa, simple, egobench), navigation (vln_ce) and the bridge vla_eval for SimplerEnv and the LIBERO family, over their simulators. run_benchmark wraps the driver in an Evaluator, a hiRobot Layer that forces the seed, counts steps, times the episode, latches success and ends the episode. The Evaluator and judge give the verdict, which goes into a SuiteResult, the episode log and the JSON summary that hibench merge combines. On the other side, the system under evaluation: a Policy that drives the Evaluator as a plain Robot, for example a VLA policy talking to hiVLA over the network, or a planned agent policy on hiAgent; for real-robot suites the policy supplies its own robot. The policy's SelfReport is recorded, never scored.](assets/architecture.png)

A `Benchmark` builds one simulated hiRobot driver per task; `run_benchmark` wraps
it in an `Evaluator` and hands that to the `Policy`, which drives it as a plain
`Robot`. The verdict comes from the evaluator and the benchmark's `judge` and
goes into a `SuiteResult`, the episode log and the JSON summary. The core
concepts and the repository tree are in [Architecture](docs/architecture.md).

## Repository structure

<details>
<summary><b>Show the tree</b></summary>

```
hiBench/
├── src/hibench/
│   ├── types.py        # Task / Episode / SelfReport / EpisodeRecord / TaskResult / SuiteResult
│   ├── benchmark.py    # Benchmark contract
│   ├── evaluator.py    # Evaluator, EpisodeOver, ProtocolError
│   ├── policy.py       # Policy contract and its default act loop
│   ├── policies.py     # IdlePolicy (idle)
│   ├── registry.py     # benchmark and policy registries, entry-point discovery
│   ├── runner.py       # run_benchmark, run spec / meta, task-id parsing
│   ├── episodes.py     # per-episode JSONL log, resume
│   ├── stats.py        # Wilson and stratified confidence intervals
│   ├── cli.py          # hibench list / policies / tasks / run / merge
│   └── benchmarks/
│       ├── reach.py    # dependency-free test suite
│       ├── metaworld/  # Meta-World MT50
│       ├── libero/     # LIBERO (5 suites, Franka, robosuite 1.4)
│       ├── vla_arena/  # VLA-Arena (170 Franka tasks, 11 suites x 3 levels)
│       ├── robotwin/   # RoboTwin 2.0 (50 dual-arm tasks, Easy / Hard) and DOMINO (35 dynamic)
│       ├── robodojo/   # RoboDojo (54 dual-arm tasks, Isaac Sim 5.1)
│       ├── adroit/     # Adroit hand (DP3 / D4RL protocols)
│       ├── handson/    # HandsOn (66 bimanual dexterous tasks, Isaac Sim 5.1)
│       ├── robocasa/   # RoboCasa GR-1 tabletop (24 tasks)
│       ├── simple/     # SIMPLE G1 whole-body Teleop (12 tasks)
│       ├── egobench/   # EgoBench (Unitree H1 + Inspire hands, Isaac Lab)
│       ├── bigym/      # BiGym 2.0 (Unitree G1, 20 tasks, MuJoCo)
│       ├── locomanilab/ # LocoManiLab (Unitree G1, 234 tasks, robosuite + WBC)
│       ├── robocasa365/ # RoboCasa365 target50 (50 PandaOmron kitchen tasks)
│       ├── vln_ce/     # VLN-CE (R2R-CE, RxR-CE) on habitat-sim 0.1.7
│       └── vla_eval/   # bridge to vla-evaluation-harness simulators
├── docs/
│   ├── getting_started.md  # after the README: long runs, write a policy
│   ├── architecture.md     # the layers, core concepts and this tree
│   ├── api.md              # public API reference
│   └── benchmarks/         # suite table, shared install steps, one page per suite
└── tests/              # pytest suite; no simulator, GPU or network needed
```

</details>

## Supported benchmarks

The suites, with the protocol each follows, its extra, its status and a page
per suite, are listed in [Benchmarks](docs/benchmarks/README.md).

## Quick start

hiBench needs Python 3.9 or later. The core depends on numpy and hiRobot 0.0.9
or later (for `Evaluator.idle_step()`). hiRobot is not on PyPI, so install it
from its repository first.

```bash
pip install 'hirobot @ git+https://github.com/humanoidintelligence/hiRobot.git'
git clone https://github.com/humanoidintelligence/hiBench.git && cd hiBench
pip install -e .                 # core: contracts, runner, CLI, the reach suite
# extras: one per simulator suite (see docs/benchmarks/) · dev (pytest, ruff)
pip install -e '.[dev]' && python -m pytest   # no simulator, GPU or network needed
```

**Without a simulator.** The built-in `reach` suite needs nothing beyond the core. List benchmarks,
policies, and the tasks of one benchmark:

```bash
hibench list                       # reach
hibench policies                   # idle
hibench tasks reach -o trials=2
```

Run a policy on a benchmark. `-o` sets benchmark options and `-p` policy
options. The `idle` policy holds the start pose, so every episode runs out its
step budget; use it to check a suite's wiring without a model.

```bash
hibench run reach --policy idle -o max_steps=10 --out run.json
```

It prints one line per episode (`task 0 trial 0 seed=0 success=False
ended=max_steps steps=10 ...`), then each task's rate with its 95% interval and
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

**On a simulator suite.** Simulator SDKs conflict with each other (robosuite versions, Python pins), so
each simulator suite is an extra named after the suite and is installed into an
environment of its own, together with hiRobot and hiBench. Importing hiBench or
listing benchmarks needs no simulator: suites import their SDK only when a scene
is built. The suite's page lists the environment, then the same `idle` check
works on it:

```bash
pip install -e '.[metaworld]'      # in the suite's own environment
MUJOCO_GL=egl hibench run metaworld --policy idle --trials 1 --tasks 0 -o max_steps=20
```

## Next steps

| To | Read |
|---|---|
| See the interface: `Benchmark`, `Evaluator`, `Policy` and every call | [API reference](docs/api.md) |
| Pick a suite and set up its simulator | [Benchmarks](docs/benchmarks/README.md) |
| Evaluate your own system | [Getting started](docs/getting_started.md#write-a-policy) |
| Resume a long run, split it across workers | [Getting started](docs/getting_started.md#long-runs-resume-and-split) |
| Add a benchmark suite | [Benchmarks](docs/benchmarks/README.md#add-a-benchmark), [Contributing](CONTRIBUTING.md) |

## Contact

- [Peng Li](https://artpli.github.io): pengli.ds [at] gmail.com
- [Xipeng Qiu](https://xpqiu.github.io): xpqiu [at] fudan.edu.cn

## Citation

If you use hiBench in your research, please cite it:

```bibtex
@misc{hibench,
  title  = {hiBench: A Unified Benchmark Layer for Evaluating Robot Policies},
  author = {Li, Peng and Zhang, Yifei and Qiu, Xipeng},
  year   = {2026},
  url    = {https://github.com/humanoidintelligence/hiBench}
}
```

When you report a score on a suite, cite the suite's own paper too.

## Acknowledgements

Each suite's protocol follows the evaluation code its published numbers come
from, and the page under [docs/benchmarks/](docs/benchmarks/README.md) names the
repository and commit: [Meta-World](https://github.com/Farama-Foundation/Metaworld)
with starVLA's MT50 client, [LIBERO](https://github.com/Lifelong-Robot-Learning/LIBERO)
with openpi's client, [VLA-Arena](https://github.com/PKU-Alignment/VLA-Arena),
[RoboTwin 2.0](https://github.com/RoboTwin-Platform/RoboTwin),
[DOMINO](https://github.com/H-EmbodVis/DOMINO),
[RoboDojo](https://github.com/RoboDojo-Benchmark/RoboDojo), Adroit with DP3's runner and D4RL,
[HandsOn](https://github.com/TsinghuaC3I/HandsOn) with its `handson-eval-v1` protocol,
[RoboCasa GR-1 tabletop](https://github.com/robocasa/robocasa-gr1-tabletop-tasks)
with GR00T's eval, [SIMPLE](https://github.com/USC-PSI-Lab/SIMPLE),
the [Ego Humanoid Manipulation Benchmark](https://github.com/quincy-u/Ego_Humanoid_Manipulation_Benchmark)
with EgoVLA's eval, [BiGym 2.0](https://github.com/swirl-uk/BiGym2),
[LocoManiLab](https://github.com/Gamma-Robot/LocoManiLab),
[RoboCasa365](https://github.com/robocasa/robocasa), [VLN-CE](https://github.com/jacobkrantz/VLN-CE) and
[vla-evaluation-harness](https://github.com/allenai/vla-evaluation-harness).
The VLA-Arena task table is generated from VLA-Arena (Apache-2.0), the RoboDojo task table
from RoboDojo (MIT, Copyright (c) 2026 RoboDojo Contributors), the Meta-World
instructions come from starVLA (MIT), the EgoBench start poses from EgoVLA
(MIT, Copyright (c) 2025 The EgoVLA Project Developers), and the HandsOn task
table, budgets and public trial seeds from HandsOn (MIT, TsinghuaC3I). The EgoBench tile in the
gallery above is cropped from EgoVLA's teaser image (same license). The RoboCasa series
tile is a render of [RoboCasa](https://github.com/robocasa/robocasa) v0.2 scenes and
objects (assets CC BY 4.0, the RoboCasa Team). The LocoManiLab tile shows the
[AI2-THOR](https://ai2thor.allenai.org/) iTHOR FloorPlan13 kitchen as converted by
[MolmoSpaces](https://huggingface.co/datasets/allenai/molmospaces) (CC BY 4.0, Allen
Institute for AI). The HandsOn tile shows
"[Old Fashioned Wooden Blocks](https://sketchfab.com/3d-models/old-fashioned-wooden-blocks-8331752cf38243638b0681f5ea230c28)"
by [CurlyFryWhy](https://sketchfab.com/CurlyFryWhy), licensed under
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) and vendored by HandsOn.

## License

hiBench is released under the [Apache License 2.0](LICENSE). Each benchmark keeps
the license of its own simulator and assets, which hiBench does not redistribute.
