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
| `libero_plus` | Single arm | LIBERO-Plus, 10,030 perturbation variants of 4 suites along 7 axes (Franka, robosuite 1.4) | LIBERO-Plus's README (LIBERO's eval, 1 trial per variant), as vla-eval's `libero_plus/all.yaml` at `b04a26b`: env seed 7, per-suite step budget | `libero_plus` | [libero_plus.md](libero_plus.md) |
| `libero_pro` | Single arm | LIBERO-PRO: object, position, instruction and task perturbations of the 4 LIBERO suites, plus 9 extra-object suites; 10 tasks each (native; also via `vla_eval -o suite=libero_pro`) | LIBERO-PRO's openvla-oft eval: one trial per init state (50, or 10), env seed 7, base suite's step budget | `libero_pro` | [libero_pro.md](libero_pro.md) |
| `libero_mem` | Single arm | LIBERO-Mem, 10 memory-dependent tasks in 4 memory dimensions (Franka, LIBERO-Mem's robosuite 1.4.1 fork) | LIBERO-Mem's eval at `0eee0de`: 20 trials on seen or unseen init states, per-task step budget, success at the end, `tiered_success`. Also via `vla_eval -o suite=libero_mem` (vla-eval's protocol) | `libero_mem` | [libero_mem.md](libero_mem.md) |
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
| `locoman` | Humanoid | LocoMan, 36 whole-body loco-manipulation tasks in 6 categories (Unitree G1 + Dex3, SONIC v1.1, MuJoCo 3.2) | LocoMan's synchronous MuJoCo eval at `1ccfdde`: 20 fixed scenes per task, per-task deadline, ordered-subtask `progress` metric | `locoman` | [locoman.md](locoman.md) |
| `humanoiddojo` | Humanoid | HumanoidDojo Main, 40 loco-manipulation tasks in 4 scenes (Unitree G1 + Dex3, GEAR-SONIC, MuJoCo 3.3 physics, Isaac Sim 5.1 render) | HumanoidDojo's Main eval at `93aa863`: 20 fixed initial states per task, 9000 steps at 50 Hz, upstream's outcome rules, phase-score `ps` metric | none (upstream's environment) | [humanoiddojo.md](humanoiddojo.md) |
| `robocasa365` | Mobile manipulator | RoboCasa365 target50, 50 mobile-manipulation kitchen tasks (PandaOmron, robosuite 1.5) | RoboCasa365's openpi eval at `e1e5355`: 50 trials, per-task horizon | `robocasa365` | [robocasa365.md](robocasa365.md) |
| `behavior` | Mobile manipulator | BEHAVIOR Challenge 2026, 100 household activities (B100) in full house scenes (Galaxea R1Pro, OmniGibson on Isaac Sim 5.1) | The challenge's `BatchedEvaluator` at `fe66cc745`: public-test instances 0-9, one rollout each, 1.5x human-demo step budget, `q_score` partial success | none (Isaac Sim) | [behavior.md](behavior.md) |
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
robosuite 1.5 fork, others pin their own Python. So each simulator suite runs
from an environment of its own, with hiRobot and hiBench installed in it.

### With `hibench setup`

`hibench setup <suite>` is the recommended way. It checks the machine (GPU and
driver, EGL / OSMesa / Vulkan, free disk), builds the suite's conda environment,
installs hiRobot and hiBench into it, fetches the assets, and ends with a short
`idle` run. You need conda and git. From a hiBench checkout with hiBench
installed in any environment:

```bash
hibench setup libero            # check, ask, build, fetch, smoke run
conda activate ~/.cache/hibench/conda/libero
hibench run libero --policy idle --tasks 0 --trials 1 -o max_steps=20
```

`hibench setup` builds these suites end to end: `metaworld`, `libero`,
`libero_plus`, `libero_pro`, `libero_mem`, `vla_arena`, `adroit`, `robocasa`,
`robocasa365` and `bigym`. For `handson`, `robodojo`, `behavior`, `robotwin`,
`vln_ce` and `locomanilab` (Isaac Sim, compiled CuRobo, habitat-sim from source,
LocoManiLab's own checkout) it only checks:
build the environment from the suite's page, then
`hibench setup <suite> --check --name <env>` reports what is missing.

The report's optional `mcp` item says whether `mcp` imports in the suite's environment.
Only the agent track's MCP policies (hiUI, hiAgent) need it, so a missing `mcp` does not
make the suite not ready, and `setup` does not install it: in an environment with exact
pins (Isaac Sim's) it moves them. The item gives the `pip install` line; run `pip check`
after it.

Before it installs anything, `setup` lists the commands and asks. With `--yes`
(`-y`) it does not ask. When stdin is not a terminal (a script, CI) and `--yes`
is not given, it only checks, as `--check` does.

Useful flags:

- `--check` only looks: it reports what is missing and changes nothing. Add
  `--smoke` to also run the `idle` episode.
- `--yes` / `-y` installs without asking.
- `--json` prints the report as JSON (see below).
- `--no-smoke` skips the `idle` run at the end of `setup`.
- `--dry-run` prints each step without running it, and shows asset sizes.
- `--prefix` or `--name` picks the conda environment. Pointed at an environment
  you built yourself, `setup` only checks it.
- Without them, `setup` and `status` also find an environment you built:
  `$HIBENCH_ENV_<SUITE>` (the suite in upper case, e.g. `HIBENCH_ENV_VLN_CE`) set
  to a conda environment name or a prefix path; otherwise, when
  `$HIBENCH_HOME/conda/<suite>` has no Python, a conda environment named
  `hibench-<suite>` with `_` written as `-` (`hibench-libero-mem`), looked up in
  `$CONDA_ENVS_PATH`, `<conda base>/envs` (from `$CONDA_EXE`) and
  `~/anaconda3/envs`, `~/miniconda3/envs`, `~/miniforge3/envs`,
  `~/mambaforge/envs`. A found environment is only checked, never changed: no
  pip step, source or asset goes into it, and the report says
  `found as conda env hibench-<suite>` (or `found as $HIBENCH_ENV_<SUITE>`).
  `hibench install` never looks: it always builds into `$HIBENCH_HOME/conda/<suite>`
  unless given `--prefix` / `--name`.
- `--home` picks the install root.
- `--hirobot "-e ../hiRobot"` installs hiRobot from a local checkout. The default
  is its pinned release.
- `--all` runs every suite that has a manifest.

`setup` never runs sudo. When a system library is missing it prints the command
to install it. It also never accepts terms of service for you: a dataset whose
terms you have to accept (BEHAVIOR-1K, Matterport3D) is a step for you, and
`setup` prints what to do.

Exit codes, the same as `hirobot setup`: 0 every suite is ready, 1 something
required is missing or failed (a step left for you included), 2 bad arguments
(an unknown suite, `--prefix` with `--name`). `hibench install` and `hibench
fetch` use the same codes.

The `--json` report has the format `hirobot setup` and `hiwbc.setup` use
(`"schema": 1`): `tool`, `mode` (`apply`, `check` or `dry_run`), `ready` and
`targets`, one per suite. Each target has `target` (the suite), `kind`
(`"suite"`), `ready` and `items`. Each item has `kind` (`system`, `env`,
`model`, `data` or `smoke`), `name`, `required` and `status`, one of `ok`,
`missing`, `installed` / `downloaded` (done by this run), `failed`, `blocked`
(not tried: `blocked_by` names what it waits for), `external` and `unknown`
(could not tell; does not count as missing). Optional fields: `how` (the fix),
`error` (why it failed), `auto` (`setup` can do it itself), `reason`. hiBench
adds `path` (the environment's prefix, whether it exists or not), `python` (the
absolute path of the environment's Python, `null` until it exists) and
`activate` to each target, and `home` and `system` (the machine as a whole) at
the top. A launcher runs a suite as `<python> -m hibench.cli run <suite> ...`.

Each suite's manifest (`src/hibench/benchmarks/<suite>/install.toml`) lists the
steps:

- the Python version;
- pip packages to install first (for example CPU torch);
- upstream repositories, each at a 40-character commit;
- the hiBench extra;
- config files to write (LIBERO's `config.yaml`);
- asset downloads;
- environment variables, set in the conda env (`MUJOCO_GL=egl`);
- system needs (`[system]`) and the smoke run (`[smoke]`).

Everything goes under `$HIBENCH_HOME` (default `~/.cache/hibench`):

- `src/<name>`: upstream checkouts;
- `conda/<suite>`: the environment;
- `config/<suite>`: generated configs.

Every step is skipped when it is already done, so running the command again is
safe and finishes in seconds. The older commands remain: `hibench install`
builds the environment without the system check or smoke run,
`hibench fetch <suite>` reruns only the asset downloads, and `hibench status`
lists what is installed.

### By hand

The other suites, and anyone who prefers to build the environment by hand, use
the suite's extra plus the steps on the suite's page:

```bash
python<version from its page> -m venv .venv-<suite>   # or a conda env
source .venv-<suite>/bin/activate
pip install hirobot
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
