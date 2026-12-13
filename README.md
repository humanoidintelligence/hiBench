# 👋 hiBench: A Unified Benchmark Layer for Evaluating Robot Policies

<div align="center">

**Author:** [The Humanoid Intelligence Team](https://humanoidintelligence.github.io)

[OpenMOSS Group](https://openmoss.ai) / [Shanghai Innovation Institute](https://www.sii.edu.cn/) / [Fudan University](https://www.fudan.edu.cn/en/)

**English** | [简体中文](./README.zh-CN.md) · **Docs:** [Benchmarks](docs/benchmarks/README.md) · [Getting started](docs/getting_started.md) · [Architecture](docs/architecture.md) · [API reference](docs/api.md) · [Changelog](CHANGELOG.md) · [Contributing](CONTRIBUTING.md)

**Companions:** [hiRobot](https://github.com/humanoidintelligence/hiRobot) · [hiWBC](https://github.com/humanoidintelligence/hiWBC) · [hiVLA](https://github.com/humanoidintelligence/hiVLA) · [hiAgent](https://github.com/humanoidintelligence/hiAgent)

<!-- gallery:start -->
<table>
  <tr>
    <td align="center"><a href="docs/benchmarks/libero.md#the-libero-series"><img src="assets/benchmarks/libero.jpg" width="150" alt="LIBERO series: LIBERO, LIBERO-Plus, LIBERO-PRO, VLA-Arena"><br><sub><b>LIBERO series</b></sub></a></td>
    <td align="center"><a href="docs/benchmarks/vla_eval.md#robocasa"><img src="assets/benchmarks/robocasa_panda.jpg" width="150" alt="RoboCasa series: RoboCasa v0.2 (PandaOmron), RoboCasa GR-1, RoboCasa365"><br><sub><b>RoboCasa series</b></sub></a></td>
    <td align="center"><a href="docs/benchmarks/robotwin.md"><img src="assets/benchmarks/robotwin.jpg" width="150" alt="RoboTwin series: RoboTwin 2.0, DOMINO"><br><sub><b>RoboTwin series</b></sub></a></td>
    <td align="center"><a href="docs/benchmarks/robodojo.md"><img src="assets/benchmarks/robodojo.jpg" width="150" alt="RoboDojo"><br><sub><b>RoboDojo</b></sub></a></td>
    <td align="center"><a href="docs/benchmarks/behavior.md"><img src="assets/benchmarks/behavior.jpg" width="150" alt="BEHAVIOR-1K: Galaxea R1Pro household tasks"><br><sub><b>BEHAVIOR</b></sub></a></td>
  </tr>
  <tr>
    <td align="center"><a href="docs/benchmarks/handson.md"><img src="assets/benchmarks/handson.jpg" width="150" alt="HandsOn: bimanual ROKAE AR5 arms with Wuji dexterous hands"><br><sub><b>HandsOn</b></sub></a></td>
    <td align="center"><a href="docs/benchmarks/simple.md"><img src="assets/benchmarks/simple.jpg" width="150" alt="SIMPLE"><br><sub><b>SIMPLE</b></sub></a></td>
    <td align="center"><a href="docs/benchmarks/locomanilab.md"><img src="assets/benchmarks/locomanilab.jpg" width="150" alt="LocoManiLab: Unitree G1 loco-manipulation under a whole-body controller"><br><sub><b>LocoManiLab</b></sub></a></td>
    <td align="center"><a href="docs/benchmarks/humanoiddojo.md"><img src="assets/benchmarks/humanoiddojo.jpg" width="150" alt="HumanoidDojo: Unitree G1 loco-manipulation in four scenes"><br><sub><b>HumanoidDojo</b></sub></a></td>
    <td align="center"><a href="docs/benchmarks/README.md#suites"><img src="assets/benchmarks/more.jpg" width="150" alt="All benchmarks"><br><sub><b>See all →</b></sub></a></td>
  </tr>
</table>
<!-- gallery:end -->

</div>

<!-- toc -->

<details>
<summary><b>Contents</b></summary>

- [Introduction](#introduction)
- [Architecture](#architecture)
- [Unified interface](#unified-interface)
- [Supported benchmarks](#supported-benchmarks)
- [Repository structure](#repository-structure)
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

## Architecture

![hiBench architecture. Inside hiBench: a Benchmark (tasks, trials, seeds, step and time budgets, make_robot, judge, version) builds an env driver per task, one hiRobot Robot per suite, listed by embodiment: the toy reach, single arm (metaworld, libero, vla_arena, libero_plus, libero_pro, libero_mem), dual arm (robotwin, domino, robodojo), hand (adroit, handson), humanoid (robocasa, simple, egobench, bigym, locomanilab, locoman, humanoiddojo), mobile manipulation (robocasa365, behavior), navigation (vln_ce) and the bridge vla_eval for SimplerEnv and the LIBERO family, over their simulators. run_benchmark wraps the driver in an Evaluator, a hiRobot Layer that forces the seed, counts steps, times the episode, latches success and ends the episode. The Evaluator and judge give the verdict, which goes into a SuiteResult, the episode log and the JSON summary that hibench merge combines. On the other side, the system under evaluation: a Policy named by --policy file.py:Class that drives the Evaluator as a plain Robot, for example hiVLA's or hiAgent's glue script talking over the network to hivla serve or hiagent serve in the method's own environment; for real-robot suites the policy supplies its own robot. The policy's SelfReport is recorded, never scored.](assets/architecture.png)

A `Benchmark` builds one hiRobot driver per task; `run_benchmark` wraps it in an
`Evaluator`, which the `Policy` drives as a plain `Robot` and which, with the
benchmark's `judge`, gives the verdict. See [Architecture](docs/architecture.md).

## Unified interface

Every suite takes the same policy and writes the same result format, so
switching benchmarks means changing only the suite name.

| Piece | What it is | Details |
|---|---|---|
| `Policy` | The system under evaluation. Give `act(observation, episode) -> Action` for one action per step, or override `rollout(robot, episode)` to drive a whole episode (an agent, a real-robot stack). The robot it drives is a plain `hirobot.Robot` | [API: Policy](docs/api.md#policy) |
| `--policy` | A registered name (`idle`), `path/to/file.py:Class` or `pkg.module:Class`. A method in its own environment (hiVLA, hiAgent) is a glue script in its repo's `examples/benchmark/hibench_policy.py` that talks to its server (`-p endpoint=...`) | [Run a method in its own environment](docs/getting_started.md#run-a-method-in-its-own-environment) |
| `hibench run <suite>` / `run_benchmark` | Runs each task's trials under the suite's protocol. `-o` sets suite options, `-p` policy options; `--tasks` and `--trials` take a slice | [API: CLI](docs/api.md#cli) |
| Results | `--out X.json` writes the summary: per-task rates with 95% intervals, micro and macro averages, report groups, suite metrics and how the run was made. `X.episodes.jsonl` has one line per episode for `--resume`, and `hibench merge` pools workers | [API: Results](docs/api.md#results) |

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
status are on its page in [Benchmarks](docs/benchmarks/README.md).

## Repository structure

<details>
<summary><b>Show the tree</b></summary>

```
hiBench/
├── src/hibench/
│   ├── types.py        # Task / Episode / SelfReport / EpisodeRecord / TaskResult / SuiteResult
│   ├── benchmark.py    # Benchmark contract
│   ├── evaluator.py    # Evaluator, EpisodeOver, ProtocolError
│   ├── policy.py       # Policy contract, its default act loop, the built-in idle policy
│   ├── registry.py     # benchmark and policy registries, entry-point discovery
│   ├── runner.py       # run_benchmark, run spec / meta, task-id parsing
│   ├── episodes.py     # per-episode JSONL log, resume
│   ├── stats.py        # Wilson and stratified confidence intervals
│   ├── cli.py          # hibench list / policies / tasks / run / merge / install / fetch / status / setup
│   ├── setup/          # hibench install / fetch / status / setup, from each suite's install.toml
│   └── benchmarks/
│       ├── reach.py    # dependency-free test suite
│       ├── metaworld/  # Meta-World MT50
│       ├── libero/     # LIBERO (5 suites, Franka, robosuite 1.4)
│       ├── libero_mem/ # LIBERO-Mem (10 memory-dependent Franka tasks)
│       ├── libero_plus/ # LIBERO-Plus (10,030 perturbed variants, LIBERO's driver)
│       ├── libero_pro/ # LIBERO-PRO (perturbed LIBERO suites, LIBERO's driver)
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
│       ├── locoman/    # LocoMan (Unitree G1, 36 tasks, SONIC v1.1, MuJoCo)
│       ├── humanoiddojo/ # HumanoidDojo Main (Unitree G1, 40 tasks, SONIC, MuJoCo + Isaac render)
│       ├── robocasa365/ # RoboCasa365 target50 (50 PandaOmron kitchen tasks)
│       ├── behavior/   # BEHAVIOR Challenge 2026 (100 activities, R1Pro, Isaac Sim 5.1)
│       ├── vln_ce/     # VLN-CE (R2R-CE, RxR-CE) on habitat-sim 0.1.7
│       └── vla_eval/   # bridge to vla-evaluation-harness simulators
├── docs/
│   ├── getting_started.md  # after the README: long runs, write a policy, methods in their own env
│   ├── architecture.md     # the layers, core concepts and this tree
│   ├── api.md              # public API reference
│   └── benchmarks/         # suite table, shared install steps, one page per suite
├── examples/           # copy-and-run examples: a policy, a method-repo glue template, split + merge
└── tests/              # pytest suite; no simulator, GPU or network needed
```

</details>

## Quick start

**Setup.** hiBench needs Python 3.9 or later and hiRobot 0.0.16 or later, which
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
missing ([Install a suite](docs/benchmarks/README.md#install-a-suite)).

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
[Install a suite](docs/benchmarks/README.md#install-a-suite) and the suite's page list the
steps. Then the same `idle` check works on it:

```bash
pip install -e '.[metaworld]'      # in the suite's own environment
MUJOCO_GL=egl hibench run metaworld --policy idle --trials 1 --tasks 0 -o max_steps=20
```

## Next steps

| To | Read |
|---|---|
| Every class and call | [API reference](docs/api.md) |
| Pick a suite and set up its simulator | [Benchmarks](docs/benchmarks/README.md) |
| Evaluate your own system | [Getting started](docs/getting_started.md#write-a-policy) |
| Resume a long run, split it across workers | [Getting started](docs/getting_started.md#long-runs-resume-and-split) |
| Start from a working file | [Examples](examples/README.md) |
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
[HumanoidDojo](https://github.com/HumanoidDojo/HumanoidDojo-Benchmark),
[RoboCasa365](https://github.com/robocasa/robocasa), [BEHAVIOR-1K](https://github.com/StanfordVL/BEHAVIOR-1K),
[VLN-CE](https://github.com/jacobkrantz/VLN-CE) and
[vla-evaluation-harness](https://github.com/allenai/vla-evaluation-harness).
The VLA-Arena task table is generated from VLA-Arena (Apache-2.0), the RoboDojo task table
from RoboDojo (MIT, Copyright (c) 2026 RoboDojo Contributors), the Meta-World
instructions come from starVLA (MIT), the EgoBench start poses from EgoVLA
(MIT, Copyright (c) 2025 The EgoVLA Project Developers), and the HandsOn task
table, budgets and public trial seeds from HandsOn (MIT, TsinghuaC3I). The RoboCasa series
tile is a render of [RoboCasa](https://github.com/robocasa/robocasa) v0.2 scenes and
objects (assets CC BY 4.0, the RoboCasa Team). The LocoManiLab tile shows the
[AI2-THOR](https://ai2thor.allenai.org/) iTHOR FloorPlan13 kitchen as converted by
[MolmoSpaces](https://huggingface.co/datasets/allenai/molmospaces) (CC BY 4.0, Allen
Institute for AI). The HandsOn tile shows
"[Old Fashioned Wooden Blocks](https://sketchfab.com/3d-models/old-fashioned-wooden-blocks-8331752cf38243638b0681f5ea230c28)"
by [CurlyFryWhy](https://sketchfab.com/CurlyFryWhy), licensed under
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) and vendored by HandsOn. The BEHAVIOR tile is a render of a
[BEHAVIOR-1K](https://behavior.stanford.edu/) scene and objects from the BEHAVIOR Data Bundle
(Stanford Vision and Learning Group, under the BEHAVIOR Dataset EULA for non-commercial academic
research), shown here as a screenshot only; hiBench does not redistribute the data. The
HumanoidDojo tile is a render of HumanoidDojo's Apartment scene (scene bundles Apache-2.0,
embedded third-party assets under their own licenses) with the Unitree G1 (BSD-3-Clause), shown
here as a screenshot only; hiBench does not redistribute the assets.

## License

hiBench is released under the [Apache License 2.0](LICENSE). Each benchmark keeps
the license of its own simulator and assets, which hiBench does not redistribute.
