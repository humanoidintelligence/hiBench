# Architecture

**English** | [简体中文](./architecture.zh-CN.md)

![hiBench architecture. Inside hiBench: a Benchmark (tasks, trials, seeds, step and time budgets, make_robot, judge, version) builds an env driver per task, one hiRobot Robot per suite, listed by embodiment: the toy reach, single arm (metaworld, libero, vla_arena, libero_plus, libero_pro, libero_mem), dual arm (robotwin, domino, robodojo), hand (adroit, handson), humanoid (robocasa, simple, egobench, bigym, locomanilab, locoman, humanoiddojo), mobile manipulation (robocasa365, behavior), navigation (vln_ce) and the bridge vla_eval for SimplerEnv and the LIBERO family, over their simulators. run_benchmark wraps the driver in an Evaluator, a hiRobot Layer that forces the seed, counts steps, times the episode, latches success and ends the episode. The Evaluator and judge give the verdict, which goes into a SuiteResult, the episode log and the JSON summary that hibench merge combines. On the other side, the system under evaluation: a Policy named by --policy file.py:Class that drives the Evaluator as a plain Robot, for example hiVLA's or hiAgent's glue script talking over the network to hivla serve or hiagent serve in the method's own environment; for real-robot suites the policy supplies its own robot. The policy's SelfReport is recorded, never scored.](../assets/architecture.png)

[hiRobot](https://github.com/humanoidintelligence/hiRobot) (the robot interface),
[hiWBC](https://github.com/humanoidintelligence/hiWBC) (whole-body control),
[hiVLA](https://github.com/humanoidintelligence/hiVLA) (VLA model serving) and
[hiAgent](https://github.com/humanoidintelligence/hiAgent) (agents behind one
interface, with tools over MCP) together make up the robot system. hiBench is
the exam and the referee for that system. It builds on hiRobot's `Robot`
contract only, and none of the other projects depend on it.

hiBench is built for agents and humanoids. The system under evaluation can be a
VLA model that sends an action every step, or an LLM agent that observes, plans,
calls skills and tools, and spends many control periods on one decision; both
are scored the same way. The suites centre on humanoid tasks (whole-body control,
loco-manipulation, dexterous hands) and also cover the standard arm benchmarks.

hiBench sits outside the robot system it evaluates. A `Benchmark` builds one
simulated hiRobot driver per task. `run_benchmark` wraps it in an `Evaluator`
and hands that to the `Policy`, which drives it as a plain `Robot`. The verdict
comes from the evaluator and the benchmark's `judge` and goes into a
`SuiteResult`, the episode log and the JSON summary. Policies see a plain
`hirobot.Robot`, and no scoring data: the evaluator reports `reward` as `None`
and hides the driver's scores, progress and subgoal flags, and drivers keep
scoring rubrics out of `Observation.extra`. The judge reads the hidden data
through `scoring_view`. hiBench never imports
hiWBC, hiVLA or hiAgent, and a test checks that `import hibench` loads no model
client. A policy that wraps one of them lives in its own module and imports it
only when it runs.

| Concept | Responsibility |
| --- | --- |
| `Task` | One task of a suite: id, name, instruction, step and time budgets, trials, report tags. |
| `Benchmark` | The protocol: `tasks()`, `make_robot(task)`, `episode_seed`, `max_steps`, `max_wall_s`, `judge`, the metrics it declares and measures (`metrics()`, `episode_metrics`), and its `version`. `provides_robot = False` for real-robot suites. [Details](api.md#benchmark). |
| `Evaluator` | The robot handed to the policy, a `hirobot.Layer` over the environment driver. Forces the seed, refuses a second reset mid-episode, counts actions and idle steps, latches success, reports `done` and refuses commands with `EpisodeOver` once the episode ends. Hides scoring data (`reward`, the names in `SCORING_ATTRS`). [Details](api.md#evaluator). |
| `Policy` | The system under evaluation: `rollout(robot, episode)` runs one episode and may return a `SelfReport`, which is recorded and never scored. `robot()` supplies its own robot for real-robot suites. [Details](api.md#policy). |
| `run_benchmark` | Runs the selected tasks and trials and returns a `SuiteResult`: per task one evaluator, per trial `begin`, `rollout`, `finish`, `judge`. Resumes from an episode log; with `continue_on_error` scores a policy that raised as `ended = "error"`. [Details](api.md#run_benchmark). |
| `SuiteResult` | Per-task and per-episode results; micro and macro averages with 95% intervals per suite and per tag group, `None` when part of it did not run; and a `meta` that identifies the run. `merge` combines workers that split one run. [Details](api.md#results). |

Policies drive the evaluator on their own thread. Simulators such as robosuite
bind a GL context to the thread that created the scene, so the evaluator leaves
connect, reset, step and disconnect to the policy and only checks them.

## Repository structure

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
