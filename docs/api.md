# hiBench API reference

English | [简体中文](./api.zh-CN.md)

This page lists the interfaces hiBench exposes: what you import from `hibench`,
the contracts a benchmark and a policy implement, what the evaluator allows and
refuses during an episode, the result and episode-log formats, and the CLI.
Everything under [Top-level package](#top-level-package) is importable as
`from hibench import ...`.

hiBench depends on [hiRobot](https://github.com/humanoidintelligence/hiRobot).
`Robot`, `Layer`, `Action`, `Observation` and `Embodiment` below are hiRobot's;
their reference is hiRobot's `docs/api.md`.

## Contents

- [Top-level package](#top-level-package)
- [Quick example](#quick-example)
- [Task and Episode](#task-and-episode)
- [Benchmark](#benchmark)
- [Evaluator](#evaluator)
- [Policy](#policy)
- [Registries and entry points](#registries-and-entry-points)
- [run_benchmark](#run_benchmark)
- [Results](#results)
- [Episode log and resume](#episode-log-and-resume)
- [Merging workers](#merging-workers)
- [Confidence intervals (hibench.stats)](#confidence-intervals-hibenchstats)
- [CLI](#cli)

## Top-level package

| Name | Kind | Module | Purpose |
|---|---|---|---|
| `Benchmark` | ABC | `hibench.benchmark` | A suite: protocol plus the world, see [Benchmark](#benchmark) |
| `Policy` | class | `hibench.policy` | The system under evaluation, see [Policy](#policy) |
| `IdlePolicy` | class | `hibench.policy` | The built-in `idle` policy |
| `Evaluator` | class (`hirobot.Layer`) | `hibench.evaluator` | The robot a policy is handed, see [Evaluator](#evaluator) |
| `EpisodeOver`, `ProtocolError` | exceptions (`RuntimeError`) | `hibench.evaluator` | A command after the end; a broken protocol |
| `Task`, `Episode`, `SelfReport` | dataclasses | `hibench.types` | What a suite lists, what a policy is told, what a policy claims |
| `EpisodeRecord`, `TaskResult`, `SuiteResult` | dataclasses | `hibench.types` | Results, see [Results](#results) |
| `run_benchmark` | function | `hibench.runner` | Run a policy over a benchmark |
| `run_spec`, `run_meta` | functions | `hibench.runner` | A run's identity and its `meta` |
| `parse_task_ids` | function | `hibench.runner` | `"0,3,5-9"` → `[0, 3, 5, 6, 7, 8, 9]`; `""` → `None` (all) |
| `EpisodeLog`, `read_episodes`, `check_resumable` | class / functions | `hibench.episodes` | Per-episode JSONL log and resume |
| `register_benchmark`, `get_benchmark`, `make_benchmark`, `available_benchmarks` | functions | `hibench.registry` | Benchmark registry |
| `register_policy`, `get_policy`, `make_policy`, `available_policies` | functions | `hibench.registry` | Policy registry |
| `__version__` | str | `hibench` | Package version |

`hibench.stats` (confidence intervals) and `hibench.benchmarks.reach`
(`ReachBenchmark`, `ReachRobot`) are public modules not re-exported at the top.
`import hibench` registers the built-in benchmarks and policies and imports no
simulator, model client or agent SDK.

## Quick example

```python
from hibench import Policy, make_benchmark, run_benchmark
from hirobot import Action, ControlMode


def act(obs, episode):
    return Action(mode=ControlMode.POSITION, joint_target=obs.extra["goal"])


result = run_benchmark(make_benchmark("reach", trials=3), Policy(act=act))
print(f"{result.success_rate:.0%} over {result.num_episodes} episodes")   # 100% over 9 episodes
print(result.summary()["macro_success_rate"])                              # 1.0
```

The `reach` driver puts the goal in `Observation.extra["goal"]`, so this policy
solves every task. A real policy reads cameras and the instruction instead.

## Task and Episode

### `Task`

One task of a suite, returned by `Benchmark.tasks()`.

| Field | Type | Default | Meaning |
|---|---|---|---|
| `task_id` | `int` | | Index within the suite; stable across runs |
| `name` | `str` | | Short identifier |
| `instruction` | `str` | `""` | Natural-language instruction |
| `max_steps` | `int` | `0` | Step budget; `0` for none |
| `max_wall_s` | `float` | `0.0` | Wall-clock budget in seconds; `0` for none. Real-robot suites limit time rather than steps |
| `trials` | `int` | `1` | Episodes the protocol runs for this task |
| `tags` | `dict[str, str]` | `{}` | Labels for reporting, e.g. `{"suite": "libero_10"}`; `Benchmark.report_groups` averages over them |

### `Episode`

What a policy is told about the episode it runs. The budgets are enforced by
the evaluator; they are passed so a policy can plan with them.

| Field | Type | Meaning |
|---|---|---|
| `benchmark` | `str` | Registry name of the suite |
| `task` | `Task` | The task |
| `trial` | `int` | Trial index, `0 .. trials-1` |
| `seed` | `int \| None` | The protocol's seed; the evaluator uses it whatever `reset` is passed |
| `max_steps` | `int \| None` | Step budget, `None` for none |
| `max_wall_s` | `float \| None` | Wall-clock budget, `None` for none |
| `instruction` | property | `task.instruction` |

### `SelfReport`

What a policy claims about its episode (for example an agent's `finish` call):
`success: bool | None = None`, `summary: str = ""`, and
`metrics: dict[str, Any] = {}`, what the policy measured about itself, such as
an agent's LLM calls, tokens, latency or cost. Recorded in the episode's
`self_success` / `self_summary` / `self_metrics` next to the verdict; never
scored. `metrics` must be JSON: string keys, and numbers, strings, booleans,
`null`, lists or nested dicts as values. A value JSON cannot hold (an object,
NaN) is stored as its `str()` with a warning, so the result files still write.

## Benchmark

`Benchmark(**options)` is a suite: the protocol (which tasks, how many trials,
which seed per trial, the budgets, the verdict) and, for simulation suites, the
world. `options` come from `hibench run -o key=value` or the caller and are kept
in `self.options`; they are part of the run's identity.

| Member | Kind | Default | Meaning |
|---|---|---|---|
| `name` | class attribute | set by `register_benchmark` | Registry name |
| `tasks() -> list[Task]` | abstract | | All tasks, ordered by `task_id` |
| `make_robot(task) -> Robot` | method | raises `NotImplementedError` | Build an **unconnected** scene for `task`, as a hiRobot driver. One robot serves every trial of the task |
| `episode_seed(task, trial) -> int \| None` | method | `trial` | Seed the evaluator passes to `reset` for this trial. Override to follow a published protocol |
| `max_steps(task) -> int \| None` | method | `task.max_steps or None` | Step budget |
| `max_wall_s(task) -> float \| None` | method | `task.max_wall_s or None` | Wall-clock budget |
| `judge(robot, task, ended) -> bool` | method | `robot.success` | The verdict, after the policy returned. `robot` is the evaluator (latched success); `ended` is why the episode stopped. Real-robot suites override it, for example to ask an operator |
| `metrics() -> dict[str, bool]` | method | `{}` | Per-episode metrics the suite reports, as `name -> higher_is_better` |
| `episode_metrics(robot, task, ended) -> dict[str, float]` | method | `{}` | Measure one episode, after `judge`. Every key must be declared in `metrics()`, or the run raises `ValueError`. Not called for an episode whose policy raised |
| `version` | class attribute | `1` | Protocol version, recorded in every result. Bump it on any change that makes old scores incomparable (gripper convention, settle steps, seed rule, budgets); `merge` and `--resume` refuse to pool different versions |
| `report_groups` | class attribute | `()` | `Task.tags` keys the summary groups tasks by, e.g. `("suite",)` |
| `provides_robot` | class attribute | `True` | `False` for real-robot suites: the policy brings the robot (`Policy.robot()`) |
| `stop_on_success` | class attribute | `True` | End an episode on the step the environment reports success |
| `task_assets(task) -> bool \| None` | method | `None` | Whether the task's assets are on disk here, a file check with no simulator import; `describe` reports it as `tasks[].assets`. `None`: the suite does not say |
| `task(task_id) -> Task` | method | | Look up one task; `KeyError` if absent |

### The driver a suite builds

`make_robot` returns a hiRobot `Robot` subclass that stands for the scene. The
evaluator reads these from it:

| Member | Meaning |
|---|---|
| `simulated = True` | Marks a simulator; `sim_s` is recorded only for simulated robots |
| `reset(seed)` | Pick the scene from `seed`, deterministically. Environment-side setup from the reference eval (env seed, settle steps, image flips) belongs here |
| `_send_action(action)` | Step the simulation; update `success`, `done`, `reward` |
| `_idle_step()` | Let one control period pass under the last command (hiRobot SPI; no-op by default) |
| `now()` | Simulated time; the evaluator turns it into `sim_s` |
| `success`, `done`, `reward` | The environment's own outcome after each step (the policy sees `success` and `done` through the evaluator, never `reward`) |
| `hold()` | Keep the robot still in a way that makes sense for it |
| `get_observation()` | What the reference eval gives the policy, minus scoring data (rubrics, scores, subgoal flags) |

Import the simulator SDK inside `make_robot` or the driver's `connect`, so that
listing benchmarks needs no simulator. `hibench.benchmarks.reach.ReachRobot`
(with `ReachBenchmark`) is a complete suite in about 100 lines.

## Evaluator

`Evaluator(inner, stop_on_success=True, owns_body=True, clock=time.monotonic)`
is the robot `run_benchmark` hands to the policy. It is a `hirobot.Layer` over
`inner` (the scene, or the policy's own robot), so it is itself a `Robot`: the
policy drives it with no benchmark API. Everything it does not override passes
through unchanged: declarations (`embodiment`, `action_modes`, `motion_spaces`,
`direct_joints`, ...), cameras, microphones and speakers, `now()`,
`get_observation()`, `get_status()`, `hold()`, skill listings, and
`estop()`, which stops `inner` first. Attributes a driver adds (such as
`instruction`) are read from `inner`. Commands go down through `inner`'s own
`send_action`, so its safety gate still checks them.

Policies see a plain `hirobot.Robot`, and no scoring data. `reward` reads
`None`, and the driver attributes listed in `hibench.evaluator.SCORING_ATTRS`
(partial-credit scores, progress, subgoal flags, the goal the verdict measures
against, ...) raise `AttributeError`, so `getattr(robot, name, None)` and
`hasattr` find nothing. `success` and `done` stay: they are the `Robot`
contract. `judge` and `episode_metrics` get `scoring_view(evaluator)`, which
reads like the evaluator and adds the hidden attributes from `inner`. A driver
that adds a scoring attribute adds its name to `SCORING_ATTRS`, and keeps
scoring data out of `Observation.extra`.

What it changes:

| Call | During an episode | After the episode ended |
|---|---|---|
| `reset(seed)` | Resets `inner` with the **protocol's** seed; the argument is ignored. A second reset before any action is a no-op (or a real reset with the same seed if an e-stop faulted the robot). A reset after an action raises `ProtocolError` | |
| `send_action(action)` | Forwarded to `inner`, then counted as one step; success is latched and the limits checked. Before `reset`: `ProtocolError`. With the robot in a fault state: `RobotFaultError`, not counted | `EpisodeOver` |
| `idle_step()` | Forwarded to `inner` and **counted as one step**, like `send_action`: it advances the simulation, so it spends the budget too. Before `reset`: `ProtocolError` | `EpisodeOver` |
| `set_gains(kp, kd)` | Forwarded | `EpisodeOver` |
| `run_robot_skill`, `run_onboard_skill`, `run_layer_skill` | Forwarded | `EpisodeOver` |
| `hold()`, `stop_*_skill()` | Forwarded | Still allowed, so a policy can settle a real robot |
| `success` | Latched: true from the first step the environment reports success, even if a later step undoes it | |
| `done` | `True` once the episode ended | `True` |
| `connect()` / `disconnect()` | Scene built by the benchmark: connected once per task; the policy's `disconnect` is deferred to the task's last episode, so it still runs on the policy's thread. Policy's own robot: passed straight through | |

An episode ends, and `ended` records why, at the first of:

| `ended` | When |
|---|---|
| `success` | The environment reported success and `stop_on_success` is set |
| `done` | `inner.done` (the environment's own terminal state) |
| `max_steps` | `steps >= max_steps` (actions plus idle steps since reset) |
| `max_wall_s` | Wall-clock seconds since the first reset `>= max_wall_s` |
| `policy_returned` | The policy returned before any of the above |
| `error` | The policy raised and `continue_on_error` is on |

`EpisodeOver(reason)` carries the `ended` value in `.reason`. A policy that
catches it, or polls `robot.done`, should return. Policies drive the evaluator on
one thread: the thread that calls `rollout`, or one thread the policy owns for the
whole task. Simulators such as robosuite bind a GL context to the thread that
created the scene, so the runner never connects, resets or steps the scene
itself.

The runner calls `begin(episode, last)`, `finish() -> ended` and `close()`; a
policy never needs them. `steps`, `ended`, `wall_s` and `reset_now` (`inner.now()`
at the first reset) are readable attributes.

## Policy

`Policy(act=None, **options)` is the system under evaluation: whatever decides
what the robot does during an episode, from a scripted controller to a VLA
model or an LLM agent. `options` come from `hibench run -p key=value` or the
caller and are recorded as part of the run's identity, so a policy must take
whatever identifies its model (a checkpoint path or hash) as an option: two
runs with equal options count as the same run. Options named in
`location_options` (default `("endpoint",)`) say where the system runs, not
which system it is; they are recorded in `meta["policy_location"]` and left out
of the identity, so workers that talk to different servers of one model merge.

| Member | Kind | Meaning |
|---|---|---|
| `name` | class attribute | The name in the run's identity: set by `register_policy`, or by a class loaded by path itself; empty means the class name |
| `source` | attribute | The `file.py:Class` / `module:Class` it was loaded from by `make_policy`, else `None`; recorded in `meta["policy_source"]`, not in the identity |
| `location_options` | class attribute | Option names kept out of the run's identity; default `("endpoint",)` |
| `identity_options`, `location` | properties | `options` without, and with only, the `location_options` |
| `setup()` | method | Called once before the first episode (connect to model servers, ...) |
| `act(observation, episode) -> Action` | method | The action for one observation, called once per step by the default `rollout`. Default: the `act` passed to the constructor; `NotImplementedError` if there is none |
| `rollout(robot, episode) -> SelfReport \| None` | method | Run one episode on `robot` and return once it is over: when `robot.done` turns true, when the policy gives up, or when a command raises `EpisodeOver` (the runner also catches it). Default: the loop below |
| `robot() -> Robot` | method | The policy's own robot, for suites with `provides_robot = False`. Default: `NotImplementedError` |
| `teardown()` | method | Called once after the last episode, also when the run fails |

The default `rollout` connects, resets, then sends `act(observation, episode)`
until `done`; `EpisodeOver` ends the loop:

```python
def rollout(self, robot, episode):
    robot.connect()
    try:
        robot.reset(episode.seed)          # the evaluator uses the protocol's seed anyway
        while not robot.done:
            robot.send_action(self.act(robot.get_observation(), episode))
    except EpisodeOver:
        pass
    finally:
        robot.disconnect()                 # deferred to the task's last episode
```

So a step-by-step policy passes `act` or overrides `act`. The loop is unpaced,
which suits simulators; a policy for a real robot paces itself. A system that
does not emit one action per observation (an agent, a real-robot stack)
overrides `rollout` instead.

An exception other than `EpisodeOver` stops the run, unless
`continue_on_error` is set; then the episode is scored as a failure with
`ended = "error"` and the message in `error`.

### `IdlePolicy` (`idle`)

A `Policy` that sends the current joint positions as position targets every
step. It never solves anything, so every episode runs out its budget. Use it to
check a suite's seeds, budgets and scene setup without a model.

## Registries and entry points

Benchmarks and policies are found by name. Built-ins register when `hibench` is
imported; other packages add theirs through entry points, loaded on the first
lookup of an unknown name (and by `available_*()`):

```toml
[project.entry-points."hibench.benchmarks"]
mybench = "mypkg.bench:MyBenchmark"

[project.entry-points."hibench.policies"]
mypolicy = "mypkg.policy:MyPolicy"
```

| Function | Meaning |
|---|---|
| `register_benchmark(name)` / `register_policy(name)` | Class decorator; sets `cls.name`. `ValueError` if the name is taken, `TypeError` if the class is not a `Benchmark` / `Policy` |
| `get_benchmark(name)` / `get_policy(name)` | The class; `KeyError` listing the available names. `get_policy` also takes a path (below) |
| `make_benchmark(name, **options)` / `make_policy(name, **options)` | Construct one |
| `available_benchmarks()` / `available_policies()` | Sorted names, entry points included |

Keep heavy imports (simulator, torch, model client, agent SDK) out of the module
the entry point names, or inside functions, so that `hibench list` stays fast
and works without them.

A policy can also be named by where its class lives, with no registration
(`get_policy`, `make_policy` and `hibench run --policy` all take it):

- `path/to/file.py:ClassName` loads the file; the part before the last `:` is a
  file when it ends in `.py`. Relative paths start from the working directory;
  `~` is expanded. POSIX paths only.
- `pkg.module:ClassName` imports the module.

`ClassName` may be dotted (`Outer.Inner`) and must name a `Policy` subclass
(`TypeError` otherwise; a missing file, module or class raises
`FileNotFoundError`, `ModuleNotFoundError` or `AttributeError`). A file is loaded
once, as module `_hibench_policy_<hash of its resolved path>`, so it never
shadows a module of the same name on `sys.path`. The class is not registered:
the run's identity uses its `name`, or the class name when `name` is empty, and
the path is recorded in `meta["policy_source"]`, so one file in two checkouts is
one run. An unknown name's `KeyError` suggests the path form. Method repos keep
their glue to hiBench as such a script, outside their core package: hiVLA's and
hiAgent's are `examples/benchmark/hibench_policy.py` in their repos. When such a
file imports a missing `hivla` or `hiagent`, the `ModuleNotFoundError` names the
client to install in the benchmark's environment (`hivla[client]`, or `hiagent`
with `hirobot[mcp]`).

## run_benchmark

```python
run_benchmark(benchmark, policy, *, task_ids=None, trials=None, max_steps=None,
              continue_on_error=False, on_episode=None, meta=None, done=(),
              on_evaluator=None, on_episode_start=None, first_trial=0,
              track="standard") -> SuiteResult
```

| Argument | Meaning |
|---|---|
| `task_ids` | Tasks to run; `None` runs all. Workers each pass a slice and [merge](#merging-workers) the results |
| `trials` | Episodes per task; `None` uses each task's `trials` |
| `max_steps` | Step budget override on any track; `None` uses `Benchmark.max_steps(task)` times the track's factor |
| `continue_on_error` | Score an episode whose policy raised as a failure (`ended = "error"`) and go on. Off by default, so a dead model server stops the run instead of scoring zeros |
| `on_episode` | Called after each episode with `(task, record)`, e.g. an `EpisodeLog` |
| `meta` | Extra entries for the result's `meta` |
| `done` | Episodes already run (a resumed log). Their `(task_id, trial)` pairs are skipped and kept in the result; a task with every trial done is not built at all |
| `on_evaluator` | Called with `(evaluator, task)` once per task that runs, after its `Evaluator` is built and before its first episode, e.g. to attach a listener (`--monitor` binds its live monitor here) |
| `on_episode_start` | Called with `(task, episode)` before each episode the policy runs (after `begin`); not called for `done` |
| `first_trial` | Index of each task's first trial: trials `first_trial` onward, each with its protocol seed |
| `track` | Evaluation track, see [Tracks](#tracks). `"agent"` gives each episode 3x the suite's step budget |

Order of calls: `policy.setup()`; per task, `make_robot(task)` (or
`policy.robot()`) wrapped in one `Evaluator`; per trial, `begin` →
`policy.rollout` → `finish` → `judge` → `episode_metrics`; then `close()` per task
and `policy.teardown()` at the end.

`run_spec(benchmark, policy, *, trials=None, max_steps=None, track="standard")` returns
what makes two runs the same run: benchmark name and `version`, its options, policy name
and options, the `trials` / `max_steps` overrides, and on the agent track `track` and
`step_factor`. `run_meta(...)` adds the slice and the environment, see [Results](#results).

### Tracks

A track is a step budget for one kind of policy. Tasks, seeds, scenes and the success
check are the same on every track.

| Track | Step budget | Meant for |
|---|---|---|
| `standard` | The suite's `max_steps` (the protocol's) | VLA policies and anything a paper's number is compared with |
| `agent` | `ceil(3 * max_steps)` (`AGENT_STEP_FACTOR`, `TRACKS` in `hibench.runner`) | Agents that act through skills: one hiUI move or gripper action is 10 to 20 LIBERO steps, and an agent spends steps looking and correcting |

`step_budget(benchmark, task, *, track="standard", max_steps=None)` gives an episode's
budget; `--max-steps` / `max_steps=` overrides it on either track. `max_wall_s` is the
same on every track. It runs on the host clock from reset, so the time a policy spends
waiting on its model counts toward it; steps do not move while the model thinks.

A standard run's spec has no `track` key, so it matches standard results written before
tracks existed. An agent run's spec has `"track": "agent"` and `"step_factor": 3`, so
`merge` and `--resume` refuse to pool it with a standard run, and an agent score is not
comparable with a standard one. The printed report labels it
`[agent track, 3x step budget; not comparable to standard runs]`.

## Results

### `EpisodeRecord`

One episode, as judged by the evaluator.

| Field | Type | Meaning |
|---|---|---|
| `task_id`, `trial`, `seed` | `int`, `int`, `int \| None` | Which episode |
| `success` | `bool` | The verdict (`Benchmark.judge`); `False` for `ended = "error"` |
| `ended` | `str` | Why it ended: `success`, `done`, `max_steps`, `max_wall_s`, `policy_returned` or `error` (see [Evaluator](#evaluator)) |
| `error` | `str` | `"<Exception>: <message>"` when `ended = "error"` |
| `steps` | `int` | Actions plus idle steps since reset |
| `sim_s` | `float \| None` | Simulated seconds from reset to the end (`now()` difference); `None` on a robot that is not `simulated` |
| `wall_s` | `float` | Wall-clock seconds from reset to the end. It includes inference, rendering and scheduling, so compare it only on the same hardware; `steps` and `sim_s` compare across machines |
| `reward` | `float` | The environment's last `reward` |
| `self_success`, `self_summary`, `self_metrics` | `bool \| None`, `str`, `dict[str, Any]` | The policy's `SelfReport`; never scored. Results written before `self_metrics` existed load with `{}` |
| `metrics` | `dict[str, float]` | The benchmark's `episode_metrics` |
| `action_modes` | `list[str]` | The `ControlMode` values of the actions sent this episode, in first-use order (`idle_step` and skill calls not included). `SuiteResult.action_modes` and the result file's top-level `action_modes` are the union over episodes, so a run that used an interface other than the suite's own (`cartesian` on LIBERO) shows it. Results written before this field load with `[]` |
| `max_steps` | `int \| None` | The step budget this episode ran under: the suite's, times the track's factor, or the `--max-steps` override. `None` for no step limit, and for results written before this field |

### `TaskResult`

`task_id`, `name`, `instruction`, `episodes` (trials expected), `successes`,
and `records` (its `EpisodeRecord`s). Properties: `success_rate`,
`success_ci95` (Wilson, see [stats](#confidence-intervals-hibenchstats)) and
`metrics` (per metric, the mean over the episodes that report it), `max_steps` (the
budget its episodes ran under; `None` if they record none or differ) and `effort`
(`steps_mean`, `steps_max`, `wall_s_mean`: steps and wall time used, `None` with no
episodes; in the summary JSON these three keys and `max_steps` sit in each `per_task` entry). An agent's
own counts, e.g. `agent_actions`, go in each episode's `self_metrics` from its
`SelfReport.metrics`, as the policy reported them. Aggregates are recomputed from `records` on every read, so merged and reloaded results
agree with a fresh one.

### `SuiteResult`

| Member | Meaning |
|---|---|
| `benchmark`, `tasks`, `episodes`, `meta` | Fields: name, `TaskResult`s, `EpisodeRecord`s, how the run was produced |
| `track` | `meta["spec"]["track"]`, or `standard` when absent; also a top-level key of the summary JSON |
| `num_episodes`, `successes`, `success_rate`, `metrics` | Over the episodes that ran (micro) |
| `complete` | Every task of the suite ran all its trials. `False` for a slice, an unfinished run, or a result without `meta["suite_task_ids"]` |
| `summary() -> dict` | The suite's averages, see below; `None` averages unless `complete` |
| `groups() -> dict` | Per `report_groups` key and tag value, the same dict for that group's tasks; a group whose tasks did not all run has `None` averages |
| `to_dict()` / `from_dict(data)` | The summary JSON (`hibench run --out`), and back |
| `merge(parts)` | Classmethod, see [Merging workers](#merging-workers) |

`summary()` and each group in `groups()`:

| Key | Meaning |
|---|---|
| `complete` | All the group's tasks ran all their trials |
| `tasks`, `tasks_complete`, `tasks_expected` | Tasks present, finished, and in the suite or group |
| `episodes` | Episodes present |
| `micro_success_rate`, `micro_ci95` | Success over all pooled episodes, with its Wilson interval |
| `macro_success_rate`, `macro_ci95` | Mean of the per-task rates, with the stratified interval. The one to compare with a paper's per-task-averaged number |

An incomplete set reports `None` for all four rather than an average over the
part that ran: a partial mean looks like a suite score and is not one. With
equal trials per task the two rates are equal; their intervals differ.

`meta` holds:

| Key | Meaning |
|---|---|
| `schema_version` | Layout of the result files (`1`) |
| `spec` | The run's identity, from `run_spec`: `benchmark`, `benchmark_version`, `options`, `policy`, `policy_options`, `trials`, `max_steps`, and on the agent track `track`, `step_factor` |
| `task_ids` | Tasks this run covers |
| `policy_location` | The policy's `location_options` that were given (e.g. `endpoint`); kept out of `spec` |
| `policy_source` | The `file.py:Class` / `module:Class` the policy was loaded from; only when named by path, kept out of `spec` |
| `suite_task_ids`, `groups` | The whole suite's task ids, and per `report_groups` key and tag value the task ids it holds; used for `complete` |
| `versions` | `hibench`, `hirobot`, `python`, and `git` (commit of a hiBench checkout, `-dirty` with local edits; `null` for an installed package) |
| `host`, `started`, `finished` | Machine, ISO-8601 UTC times |
| `resumed_episodes` | Episodes taken from a log on `--resume` |
| `hosts`, `workers`, `policy_locations`, `wall_s`, `episodes_per_hour` | After a merge; `policy_locations` / `policy_sources` list each distinct `policy_location` / `policy_source`; the last two with `--wall-s` |

## Episode log and resume

`hibench run` appends one JSON line per episode as it ends. The first line is
`{"header": meta}` (the run's `meta`); each later line is one `EpisodeRecord`.
Each line is flushed and synced to disk as soon as it is written, so a crash
loses at most the episode that was running.

| Name | Meaning |
|---|---|
| `EpisodeLog(path, meta)` | Append-only writer, used as an `on_episode` callback. Writes the header when the file is new or empty; an existing log keeps its header. A truncated last line is cut before appending. Context manager; `close()` |
| `read_episodes(path) -> (header, records)` | Read a log. A last line without a newline (a crash mid-write) is dropped with a warning, and its episode runs again. Any other unreadable line, or a missing header, raises `ValueError` |
| `check_resumable(header, meta, path)` | `ValueError` naming the `spec` keys that differ, or if the header has no spec |

Resuming from Python:

```python
header, done = read_episodes("run.episodes.jsonl")
check_resumable(header, run_meta(bench, policy), "run.episodes.jsonl")
result = run_benchmark(bench, policy, done=done, on_episode=EpisodeLog("run.episodes.jsonl", header))
```

## Merging workers

`SuiteResult.merge(parts)` pools workers that each ran a slice of one run
(`--tasks`), or split one task's trials. It sums per task and keeps every
episode. It raises `ValueError` when:

- `parts` is empty or names different benchmarks;
- a part has no `meta["spec"]` (written before run specs were recorded): it
  cannot tell whether the parts come from the same run, so it does not guess;
- the specs differ (the message names the differing keys): pooling different
  checkpoints, options or protocol versions gives a number that belongs to no run;
- two parts report the same `(task_id, trial)`.

`task_ids`, hosts and times may differ. The merged `meta` keeps the spec, the
union of `task_ids`, the sorted `hosts`, the earliest `started`, the latest
`finished` and the number of `workers`.

## Confidence intervals (hibench.stats)

Standard library only. Robot suites run 20 to 50 trials per task with rates
near 0 or 1, where the normal approximation collapses to zero width; these
intervals keep their coverage there.

| Function | Meaning |
|---|---|
| `wilson_interval(successes, n, confidence=0.95) -> (low, high)` | Wilson score interval; `(0.0, 1.0)` for `n = 0`. Per task and for pooled (micro) rates |
| `stratified_interval(counts, confidence=0.95) -> (low, high)` | For the macro mean of per-task rates; `counts` is `[(successes, n), ...]`. Each task's variance uses the Agresti-Coull adjustment (the Wilson centre), so tasks at 0/n or n/n still add width. Centred on the raw macro mean, clipped to `[0, 1]`. `ValueError` for no tasks or a task with `n = 0` |
| `consistent_with(successes, n, reference_rate, confidence=0.95) -> bool` | Whether a published rate falls inside this run's Wilson interval: the check that a port reproduces a baseline |

## CLI

```
hibench list                                   # registered benchmarks
hibench policies                               # registered policies
hibench tasks BENCH [-o KEY=VALUE ...]         # a benchmark's tasks
hibench describe BENCH|--all [-o KEY=VALUE ...] [--track T] [--json] [--no-check]  # robot, tasks, readiness
hibench run BENCH --policy NAME [options]      # evaluate
hibench merge A.json B.json ... [--wall-s S] [--out OUT.json]
hibench setup SUITE [--check] [--json] [-y]    # system check, env, data, idle smoke run
hibench install SUITE [--dry-run] [--home H]   # build a suite's environment
hibench fetch SUITE                            # assets only
hibench status [SUITE ...]                     # what is installed
```

`setup`, `install`, `fetch` and `status` read each suite's `install.toml`; see
[Install a suite](benchmarks/README.md#install-a-suite) for their flags and exit codes.

`hibench run` options:

| Option | Meaning |
|---|---|
| `--policy NAME` | Policy (required): a registered name, `path/to/file.py:ClassName` or `pkg.module:ClassName` ([registries](#registries-and-entry-points)) |
| `-o`, `--option KEY=VALUE` | Benchmark option, repeatable. Values are parsed as JSON when they can be (`trials=5` is an int, `suite=libero_10` a string) |
| `-p`, `--policy-option KEY=VALUE` | Policy option, repeatable, parsed the same way |
| `--tasks IDS` | Task ids and ranges, e.g. `0-9` or `0,2,4`; default all |
| `--trials N` | Episodes per task; default the protocol's |
| `--first-trial K` | Index of the first trial of each task: runs trials `K` to `K+N-1`, each with the seed it gets in a full run. Default 0. When not 0 it is recorded in `meta.first_trial` |
| `--track {standard,agent}` | Evaluation track, default `standard`. `agent` gives each episode 3x the suite's step budget and records the track in `spec`; see [Tracks](#tracks) |
| `--max-steps N` | Step budget override on either track; default the per-task budget times the track's factor |
| `--continue-on-error` | Score an episode whose policy raised as a failure and go on |
| `--out X.json` | Write the summary JSON (`SuiteResult.to_dict()`) |
| `--episodes P.jsonl` | Episode log; default `X.episodes.jsonl` with `--out X.json` |
| `--resume` | Continue the episode log of the same run, skipping recorded episodes. Without it, an existing non-empty log is an error: nothing is appended or overwritten |
| `--monitor PATH.sock` | Stream the run live to a local AF_UNIX socket for a viewer such as hiUI. Needs `pip install 'hirobot[live]'`. Off by default and outside `spec` and `meta`: a run with it is the same run (resume and merge are unchanged). See [Live monitor](#live-monitor) |
| `--monitor-max-side N` | With `--monitor`: shrink camera frames so their longest side is at most `N` pixels (hiRobot's `LiveMonitor` `max_side`; without the option its default, 320). Pass the camera's own size to send frames unshrunk, e.g. 640 for RoboDojo's 640x480 cameras. Like `--monitor`, it does not change the run's identity |

`run` prints one line per episode, then each task's rate with its 95% interval,
each report group, and the suite's micro and macro averages (or
`partial (k/n tasks complete)`). `merge --wall-s` records the wall time of the
whole run and its episodes per hour.

`hibench run` stopped by Ctrl-C (SIGINT) or SIGTERM closes the evaluator, calls
`policy.teardown()`, closes the episode log and the monitor, prints
`hibench run: interrupted` and exits with code 130. The episode that was running
is not logged (`--resume` runs it again) and `--out` is not written.

### describe

`hibench describe BENCH` prints what a suite is; `--json` prints it for a program such as
hiUI's launcher. Building the description does not import the simulator. The readiness
check runs the same check as `hibench setup BENCH --check` in the suite's environment;
`--no-check` skips it and gives `ready: null`. `--track agent` gives the agent track's
budgets in `tasks[].max_steps`, adds `"track": "agent"` to the entry and `--track agent`
to `one_episode`. `-o KEY=VALUE` passes benchmark options,
e.g. `-o suite=libero_10` for that variant's tasks. `--all` describes every registered
benchmark with its default options.

```json
{"tool": "hibench", "schema": 1, "suites": [{
  "name": "libero", "simulator": "robosuite", "trials": 50,
  "robot": {"name": "libero-panda", "kind": "arm", "dofs": 7, "joints": ["joint1", "..."],
            "floating_base": false, "control_hz": 20,
            "end_effectors": [{"name": "eef", "gripper": true}],
            "cameras": [{"name": "agentview", "width": 256, "height": 256}, "..."],
            "action_modes": ["cartesian_delta", "cartesian"]},
  "tasks": [{"id": 0, "name": "pick_up_the_black_bowl_...", "instruction": "pick up the black bowl ...",
             "trials": 50, "max_steps": 220, "max_wall_s": null}, "..."],
  "variants": {"option": "suite", "values": ["libero_spatial", "..."], "default": "libero_spatial",
               "current": "libero_spatial", "changes_tasks": true,
               "robots": {"libero_spatial": {"name": "libero-panda", "...": "..."}, "...": "..."}},
  "ready": {"ok": true, "reason": "", "env": "hibench-libero", "prefix": "...", "python": ".../bin/python",
            "missing": []},
  "one_episode": ["--tasks", "{task}", "--trials", "1", "--first-trial", "{trial}"],
  "tracks": {"standard": {"step_factor": 1}, "agent": {"step_factor": 3}}}]}
```

- `schema` goes up by one when a field changes meaning or goes away; new fields do not change it.
- A value hiBench does not know is `null`.
- `trials` is the smallest per-task count; each task's own count is `tasks[].trials`.
- `variants` is `null` when no option changes the suite. `changes_tasks` says whether the
  option changes the task list (LIBERO's `suite`) or only how the robot is driven
  (LocoManiLab's `wbc`, which changes `robot.action_modes`). `variants.robots` gives every
  value's `robot` (same fields, `null` when it cannot be built), so one call shows each
  variant's action modes; the environment check runs once.
- `ready.ok` is `null` for a suite with no `install.toml` (hiBench cannot check it).
  Otherwise `ready.missing` names each required item that is not ready and `ready.reason`
  joins them with what to do, e.g. `robodojo-root: export ROBODOJO_ROOT=...`.
  `ready.env` is the conda env `setup` found (a named `hibench-<suite>` env or the prefix).
- `tasks[].assets` says whether that task's assets are on disk here: `true`, `false`, or
  `null` when the suite does not check (`Benchmark.task_assets(task)`, a file check that
  imports no simulator; only RoboDojo checks today, reading `$ROBODOJO_ROOT` or `-o root=`
  in the process that runs `describe`, and `null` when neither is set). A launcher can
  grey out the `false` tasks. `setup BENCH --check` gives the count as its `task-assets` item.
- `tracks` lists every [track](#tracks) and its step factor; it is there with or without
  `--track`.
- `one_episode` is the `hibench run BENCH` argument tail of one episode; fill in `{task}`
  and `{trial}` and add `--policy` and the rest.

### Live monitor

The channel is hiRobot's `hirobot.record.live`: one `LiveMonitor` per run, bound
to each task's evaluator. It owns the socket (0600, parent directory 0700, removed
at the end), the wire format (one JSON object per line, `{"type": ..., "t": ...}`)
and the `hello`, `state`, `frame` and `command` messages; see hiRobot's
documentation. The path must be shorter than the platform's socket limit (108
bytes on Linux, 104 on macOS); a path another process listens on is an error.

The monitor forwards what the policy itself reads and sends: a state or camera
frame goes out when the policy calls `get_observation()`, nothing is rendered for
the viewer. The built-in `idle` policy on a Cartesian arm only calls `idle_step()`,
so it shows events but no state or frames. The monitor's `step` counts accepted
`send_action` calls; the evaluator's step count (which includes `idle_step()`) is
`episode_end.record.steps`.

hiBench adds these `{"type": "event", "kind": ...}` messages:

| `kind` | Fields |
|---|---|
| `run_start` | `run_id` (`host:started`), `benchmark`, `policy`, `tasks` (the task ids this run covers), `meta` (the run's `meta`, as in the episode log's header) |
| `episode_start` | `task_id`, `trial`, `seed`, `instruction`, `max_steps`, `max_wall_s` |
| `scene` | `task_id`, `trial`, `format` (`"mjcf"`), `xml` (the whole simulated world, robot, table and objects, with absolute asset paths, so `mujoco.MjModel.from_xml_string` compiles it in another process), `nq` |
| `scene_state` | `qpos`: the world's joint positions, `len == nq` of the last `scene` |
| `episode_end` | `record`: the `EpisodeRecord`, as in the episode log |
| `run_end` | `summary` (`SuiteResult.summary()`, `null` when interrupted), `interrupted` |

`scene` and `scene_state` come only from suites whose driver has a MuJoCo world:
libero, libero_plus, libero_pro, libero_mem, vla_arena, robocasa and robocasa365. A
`scene` goes out after each reset, before that episode's first `scene_state`, again
whenever the world changes size, and again when a new client connects (hiRobot does
not replay it). `scene_state` follows at most `state_hz` times a second. Both are sent
from the evaluator after the policy's reset and each step, so they appear with `idle`
too. With no client connected nothing is computed. A `scene` line is about 100 KB
(LIBERO, VLA-Arena) to 500 KB (RoboCasa365 kitchens). They are for a human viewer:
the driver's hooks (`_scene_mjcf`, `_scene_qpos`) are private, and the evaluator does
not forward them to a policy, which would otherwise read every object's pose.
