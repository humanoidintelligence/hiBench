# Benchmarks

English | [简体中文](./README.zh-CN.md)

Each suite has its own page: what it evaluates, the protocol and the evaluation
code it comes from, the action and observation interface, its options, how to
set up its environment, a smoke command, and its status. This page has the
overview, the steps every suite shares, and how to add one. How a suite is built
and how its protocol is enforced are in the [API reference](../api.md#benchmark).

- [Suites](#suites)
- [Install a suite](#install-a-suite)
- [Options every suite understands](#options-every-suite-understands)
- [Check a port against a published number](#check-a-port-against-a-published-number)
- [Add a benchmark](#add-a-benchmark)

## Suites

| Name | Type | Suite | Protocol source | Extra | Guide |
| --- | --- | --- | --- | --- | --- |
| `reach` | Toy | Dependency-free toy suite for tests | none | none | [reach.md](reach.md) |
| `metaworld` | Single arm | Meta-World MT50 (Sawyer, 50 tasks, 4 difficulty buckets) | starVLA's MT50 eval: seed 4042, 10 trials, 400 steps | `metaworld` | [metaworld.md](metaworld.md) |
| `libero` | Single arm | LIBERO spatial / object / goal / 10 / 90 (Franka, robosuite 1.4) | openpi's LIBERO client: 50 trials, env seed 7, per-suite step budget | `libero` | [libero.md](libero.md) |
| `libero_plus` | Single arm | LIBERO-Plus, ~10k perturbation variants of 4 suites (via `vla_eval`) | vla-eval's `libero_plus/all.yaml` at `b04a26b`: 1 trial per variant, per-split step budget | `vla_eval` | [vla_eval.md](vla_eval.md) |
| `libero_pro` | Single arm | LIBERO-PRO, object-replacement / OOD suites, 10 tasks x 50 (via `vla_eval`) | vla-eval's `libero_pro/eval.yaml` at `b04a26b`: 50 trials, per-split step budget | `vla_eval` | [vla_eval.md](vla_eval.md) |
| `libero_mem` | Single arm | LIBERO-Mem, 10 memory-dependent tasks x 50 (via `vla_eval`) | vla-eval's `libero_mem/eval.yaml` at `b04a26b`: 50 trials, 1000 steps | `vla_eval` | [vla_eval.md](vla_eval.md) |
| `vla_arena` | Single arm | VLA-Arena, 170 Franka tasks (11 suites x 3 levels) | VLA-Arena's evaluators: 10 trials, 300 / 600 steps | `vla_arena` | [vla_arena.md](vla_arena.md) |
| `robotwin` | Dual arm | RoboTwin 2.0, 50 dual-arm tasks, Easy / Hard (SAPIEN) | RoboTwin's eval at `ea8b2112`: 100 trials on expert-solved seeds | `robotwin` | [robotwin.md](robotwin.md) |
| `domino` | Dual arm | DOMINO, 35 dynamic-object tasks on RoboTwin 2.0 | DOMINO's fixed-episode eval at `9c94f2d3` | `robotwin` | [robotwin.md](robotwin.md#domino) |
| `robodojo` | Dual arm | RoboDojo, 54 dual-arm tasks in 5 capability dimensions (2 x ARX X5, Isaac Sim 5.1) | RoboDojo's eval at `c3af1ac`: 25 / 50 trials on fixed eval layouts, per-task step budget, partial-credit `score` | `robodojo` | [robodojo.md](robodojo.md) |
| `adroit` | Dexterous hand | Adroit hand: pen, door, hammer (relocate optional), Gymnasium-Robotics v1 | DP3's Adroit runner: 20 trials, 2 env steps per action; `-o protocol=d4rl` for D4RL / DAPG | `adroit` | [adroit.md](adroit.md) |
| `handson` | Dual arm, dexterous hands | HandsOn, 66 bimanual dexterous tasks, Core-50 + Transfer-16 (ROKAE AR5 + Wuji Hand, Isaac Sim 5.1) | HandsOn's `handson-eval-v1` protocol at `c2d39af`: Core-50 x 100 / Transfer-16 x 50 on frozen public seeds, 3xP75 step budgets, EEF52 interface | none (Isaac Sim) | [handson.md](handson.md) |
| `robocasa` | Humanoid | RoboCasa GR-1 tabletop, 24 tasks (Fourier GR-1) | GR00T's RoboCasa eval: 50 trials, 720 steps | `robocasa` | [robocasa.md](robocasa.md) |
| `simple` | Humanoid | SIMPLE G1 whole-body Teleop, 12 tasks (MuJoCo + Isaac Sim 4.5) | SIMPLE's `eval-decoupled-wbc` client | none (SIMPLE's env) | [simple.md](simple.md) |
| `egobench` | Humanoid | EgoBench, 12 tasks (Unitree H1 + Inspire hands, Isaac Lab 1.2) | EgoVLA's eval | none (Isaac Sim) | [egobench.md](egobench.md) |
| `bigym` | Humanoid | BiGym 2.0, 20 loco-manipulation tasks (Unitree G1 + Dex1, GR00T-WBC lower body, MuJoCo 3.8) | BiGym 2.0's frozen eval protocol at `db8c137`: 100 trials on seeds 620000+, per-task step budget, `fell` metric | none (BiGym's env) | [bigym.md](bigym.md) |
| `locomanilab` | Humanoid | LocoManiLab, 234 loco-manipulation tasks (Unitree G1, SONIC / HEFT / AMO WBC, robosuite on MuJoCo 3.3) | LocoManiLab's own eval at `306d62d`: each task's own trials and step budget, `genuine` metric | none (LocoManiLab's env) | [locomanilab.md](locomanilab.md) |
| `robocasa365` | Mobile manipulator | RoboCasa365 target50, 50 mobile-manipulation kitchen tasks (PandaOmron, robosuite 1.5) | RoboCasa365's openpi eval at `e1e5355`: 50 trials, per-task horizon | `robocasa365` | [robocasa365.md](robocasa365.md) |
| `vln_ce` | Navigation | VLN-CE R2R / RxR navigation (habitat-sim 0.1.7) | VLN-CE at `729d141`: 500 steps, success within 3 m | `vln_ce` | [vln_ce.md](vln_ce.md) |
| `vla_eval` | Single arm, mobile manipulator | vla-evaluation-harness simulators: SimplerEnv, LIBERO family, RoboCasa v0.2 (PandaOmron), CALVIN | vla-eval's own `StepBenchmark`s at `b04a26b` | `vla_eval` | [vla_eval.md](vla_eval.md) |

Status: every suite has tests against a fake simulator, which run without the
simulator installed. All but EgoBench (not yet run in Isaac Sim) and SimplerEnv
under `vla_eval` have passed a smoke run with the `idle` policy in the real
simulator. None has a model baseline yet. The BiGym 2.0 page lists the paper's
published success rates on nine tasks ([Table II](bigym.md#published-numbers))
to compare against.

## Install a suite

Simulator SDKs conflict with each other: LIBERO needs robosuite 1.4, RoboCasa a
robosuite 1.5 fork, others pin their own Python. So each simulator suite is an
extra named after the suite, installed into an environment of its own together
with hiRobot and hiBench:

```bash
python<version from its page> -m venv .venv-<suite>   # or a conda env
source .venv-<suite>/bin/activate
pip install 'hirobot @ git+https://github.com/humanoidintelligence/hiRobot.git'
pip install -e '.[<suite>]'        # from the hiBench checkout
# plus any step the suite's page lists (an upstream clone, asset download)
```

The policy's model usually runs in another environment and is reached over the
network (for example a [hiVLA](https://github.com/humanoidintelligence/hiVLA)
server), so the suite's environment needs only the policy's client. hiBench
does not redistribute simulators or assets.

Check the install with the `idle` policy, which needs no model:

```bash
hibench run <suite> --policy idle --trials 1 --tasks 0 -o max_steps=20
```

## Options every suite understands

| Option | Meaning |
|---|---|
| `trials` | Episodes per task; default the published protocol's |
| `max_steps` | Step budget per episode; default the published protocol's |

Suite-specific options (sub-suite, gripper convention, camera set, ...) are on
each page. `hibench tasks <suite> -o key=value` shows the tasks an option
selects. Options are part of a run's identity: `merge` and `--resume` refuse to
mix runs with different options.

## Check a port against a published number

A suite's defaults follow the evaluation code a paper's numbers come from (task
set, trials, seed rule, budgets, control rate), and its page names that code.
To check that hiBench reproduces it, run a published checkpoint through a
policy, then test the paper's rate against the run's interval:

```python
import json
from hibench import SuiteResult
from hibench.stats import consistent_with

result = SuiteResult.from_dict(json.load(open("summary.json")))
print(consistent_with(result.successes, result.num_episodes, 0.9685))  # paper's rate
```

`consistent_with` is true when the published rate lies inside the run's 95%
Wilson interval. With 500 episodes that interval is about ±2.6 percentage points
near 90%, so a gap smaller than that is not evidence of a difference. Compare
per task too (`result.tasks`): a protocol difference often shows in a few tasks
first.

## Add a benchmark

> [!TIP]
> **Pull requests are welcome.** A new suite, a port checked against a published
> number, or a fix to a protocol brings robot evaluation a step closer to scores
> that compare across papers. Before opening a pull request, read
> [Contributing](../../CONTRIBUTING.md): what each kind of change needs.

A suite is a hiRobot driver for the scene plus a `Benchmark` subclass for the
protocol, registered by name, with its simulator SDK as an extra and a test that
runs without it. [Benchmark](../api.md#benchmark) in the API reference lists
every hook.

1. **Write the scene as a hiRobot driver**: a `hirobot.Robot` subclass with
   `simulated = True` that sets `success` / `done` / `reward` in `reset` and
   `_send_action`, implements `_idle_step()` and `now()` (simulated time), and
   makes `reset(seed)` deterministic. What the reference eval client does to the
   environment (env seed, settle steps, image flips, gripper convention) goes
   here; what the model needs (normalization, resizing, action chunking) does not.
   [The driver a suite builds](../api.md#the-driver-a-suite-builds) lists every hook.
2. **Subclass `Benchmark`.** Return the tasks from `tasks()`, build the driver
   in `make_robot`, and override `episode_seed` / `max_steps` where the
   published protocol fixes them. Name the reference evaluation code in the
   docstring (repository and file), and document where sources disagree. Bump
   `version` whenever a protocol change makes old scores incomparable. To
   report more than success, declare `metrics()` and measure them in
   `episode_metrics`. Set `report_groups` to the `Task.tags` keys the summary
   should average over, such as `("suite",)` for sub-suites.
3. **Register it** with `@register_benchmark("<name>")` in `hibench/benchmarks/`,
   or from another package through the `hibench.benchmarks` entry-point group.
4. **Add the simulator SDK as an extra**, never as a core dependency, with
   pinned versions and a comment that it needs its own environment. Import it
   inside `make_robot` or the driver's `connect`.
5. **Test it without the simulator**, against a fake environment object: action
   and observation mapping, seed to initial state, success and `done`, `hold`,
   `idle_step`, and one `run_benchmark` with the `idle` policy. Add a smoke test
   on the real simulator that skips when it is not installed.
6. **Document it**: a page `docs/benchmarks/<name>.md` and its Chinese version
   `<name>.zh-CN.md` (protocol and its source, interface, options, environment,
   smoke command, status) and a row in the table above.
