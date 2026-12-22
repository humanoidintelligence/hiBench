# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What this is

hiBench is the **evaluation layer** of the hi stack. hiRobot + hiWBC + hiVLA + hiAgent
together form one robot system; hiBench evaluates that system in simulation and on real
robots. It supplies the world (sim suites build a hiRobot driver per task), the protocol
(tasks, trials, seeds, step / time budgets) and the evaluator (`Evaluator`, which wraps the
robot and keeps score). The system under evaluation is a `Policy` (built in, named by
file path, or registered through an entry point) that runs one episode on the robot it is
handed.

Sibling repos (expected under `../`). Nothing depends on hiBench:

- **hiRobot** — the robot interface. hiBench's **only** hi dependency: the `Robot`
  contract, `Layer`, `Action` / `Observation`, `Embodiment`.
- **hiAgent** — puts agents (Claude Code, Codex, Gemini CLI, a generic loop) behind one
  interface, with tools over MCP. hiBench's core never imports it; its glue script
  (`examples/benchmark/hibench_policy.py` in hiAgent) imports hiBench and the hiAgent client.
- **hiVLA**, **hiWBC** — inside the system under evaluation (`hivla.robot.run_episode`
  runs a served model on a robot); hiBench's core never imports them.

## Commands

```bash
pip install -e .            # core: numpy, hirobot
pip install -e '.[dev]'     # + pytest, ruff

python -m pytest                                   # full suite (no simulator/GPU/network)
python -m pytest tests/test_bench.py::test_name    # one test
ruff check src tests examples                      # lint (line-length 100, target py39)

hibench list | policies                            # registered benchmarks / policies
hibench tasks reach -o trials=2                    # a benchmark's tasks
hibench run reach --policy idle -o max_steps=10 --tasks 0-1 --out w0.json
hibench merge w0.json w1.json --out summary.json
hibench setup metaworld [--check] [--json] [-y]   # system check, env, data, idle smoke run
hibench install libero [--dry-run] [--home H]     # build a suite's conda env (install.toml)
hibench fetch robocasa365 | hibench status        # assets only / what is installed

# docs site (Ruby 3.3): pages in docs/, config, plugin and Gemfile in .github/docs-site/
(cd .github/docs-site && bundle install)
.github/docs-site/build.sh && .github/docs-site/check_links.sh
.github/docs-site/build.sh serve --port 4004 --force_polling   # local preview
```

For development, install hiRobot editable from a sibling checkout first
(`pip install -e ../hiRobot`), then hiBench with `pip install -e '.[dev]'`. Run pytest
**from the repo root**; `testpaths` pins it to `tests/`.

## Architecture

- **`types.py`** — `Task` (incl. `max_steps`, `max_wall_s`), `Episode` (what a policy is
  told), `SelfReport` (what a policy claims), `EpisodeRecord` (the verdict, with `ended`,
  `error`, `sim_s` (simulated time; `wall_s` is overhead) and `metrics`), `TaskResult`,
  `SuiteResult` (`to_dict` / `from_dict` / `merge`; merge
  sums per task, refuses duplicate `(task_id, trial)` and parts whose `meta["spec"]`
  differs or is missing). `summary()` / `groups()` give micro and macro success rates
  and `complete`; an incomplete suite or group reports `None`, never a partial average.
- **`benchmark.py`** — `Benchmark` ABC: `tasks()`; `make_robot(task)`; overridable
  `episode_seed` (default: trial index), `max_steps`, `max_wall_s`, `judge` (default:
  latched `robot.success`). `provides_robot = False` for real-robot suites. `version`: bump
  on any change that makes old scores incomparable. `metrics()` declares
  `name -> higher_is_better`; `episode_metrics(robot, task, ended)` measures one episode
  after `judge` (undeclared names raise). Means are recomputed from the episodes.
  `report_groups`: `Task.tags` keys the summary groups by.
- **`evaluator.py`** — `Evaluator(hirobot.Layer)` wrapping the env (or the policy's robot).
  Layer forwards everything it does not override to `inner` (declarations, cameras /
  microphones / speakers, `now()`, observations, status, `hold`, skill listings), and its
  `estop()` stops the wrapped driver first. It overrides only what it intercepts: forces
  the protocol seed in `reset`, `ProtocolError` on a second reset after an action, counts
  `send_action` and `idle_step()` as steps (an idle step advances the simulation, so it
  costs a step; otherwise a policy could run the scene without spending `max_steps`),
  latches success, `done` once ended, `EpisodeOver` on later commands, `set_gains` and
  skill runs (`hold` and skill stops still allowed). For an owned env, connect is once per
  task and the policy's `disconnect` is deferred until the task's last episode (so it runs
  on the policy's thread); a policy-owned robot's connect / disconnect pass straight
  through. `reward` reads `None` and `SCORING_ATTRS` names raise `AttributeError`;
  `judge` / `episode_metrics` get `scoring_view(evaluator)`, which reads them from inner.
- **`policy.py`** — `Policy`: the whole system that decides what the robot does in an
  episode. `act(obs, episode) -> Action` (override it or pass `Policy(act=fn)`);
  `rollout(robot, episode) -> SelfReport | None`, by default an unpaced loop (connect,
  reset, act until `done`, disconnect) that agents and real-robot policies override;
  `setup`, `teardown`, `robot()` (for suites without a world). Also the one built-in
  policy, `IdlePolicy` (`idle`, holds the start pose; registered in `hibench/__init__.py`,
  since `registry.py` imports `policy.py`). Method policies live in the method repos.
- **`registry.py`** — benchmark and policy registries; entry-point groups
  `hibench.benchmarks` / `hibench.policies`, loaded on first unknown lookup. A policy can
  also be named by path (`file.py:Class` / `pkg.module:Class`); its identity is its class
  `name` (or class name), the path goes to `meta["policy_source"]`. hiVLA / hiAgent keep
  their glue as such scripts at `examples/benchmark/hibench_policy.py`, outside their core packages.
- **`runner.py`** — `run_benchmark`: per task one evaluator, per trial `begin` → `rollout` →
  `finish` → `judge`; `continue_on_error` scores a raising policy as `ended="error"`.
  `run_spec` / `run_meta` build the result's `meta` (`schema_version`, `spec`, `task_ids`,
  `versions`, `host`, times). A policy's options must identify its model (checkpoint).
  `done=` skips `(task_id, trial)` pairs already run (resume); a fully done task is not built.
- **`episodes.py`** — the episode log: `EpisodeLog` (header line with the meta, then one
  flushed line per `EpisodeRecord`), `read_episodes` (drops a truncated last line with a
  warning), `check_resumable` (refuses a log whose spec differs).
- **`stats.py`** — stdlib-only intervals: `wilson_interval` (per task, micro),
  `stratified_interval` (macro mean over tasks, Agresti-Coull-adjusted variance so 0/n and
  n/n tasks keep width), `consistent_with` (a published rate inside the Wilson interval).
- **`cli.py`** — `hibench list | policies | tasks | run | merge | setup | install | fetch |
  status`. `run --episodes P.jsonl` (default `X.episodes.jsonl` with `--out X.json`) and
  `--resume`. The summary print shows
  per-task 95% intervals and, per group and for the suite, labelled micro / macro rates.
  `install | fetch | status | setup` call `setup/`, imported inside the functions.
- **`setup/`** — builds and checks a suite's conda environment from its manifest
  `benchmarks/<suite>/install.toml` (package data). Modules: `manifest.py` (the
  `install.toml` schema, parsing, finding the manifests), `shell.py` (running commands
  with stdin from /dev/null and no git prompt), `steps.py` (install root, target and the
  steps: pip, sources pinned to a 40-character commit, hiRobot + `hibench[<extra>]`,
  config files, builds, assets, `[env]` vars), `install.py` (`hibench install | fetch |
  status`), `report.py` (the report shared with `hirobot setup` / `hiwbc.setup`, text or
  JSON), `system.py` (read-only GPU / GL / Vulkan / disk / conda / git checks),
  `suite.py` (`hibench setup`: system → env → hiRobot models → data → smoke). Each step
  is skipped when done (checkout at its commit, stamps in `<prefix>/.hibench/`, `check`
  passes). Paths go under `$HIBENCH_HOME` (default `~/.cache/hibench`): `src/`,
  `conda/<suite>`, `config/<suite>`. Exit 1 when a step fails or a `[[manual]]` step is
  unmet, 2 for bad arguments. Never accepts a dataset ToS for the user. No network or
  conda on import, and `import hibench` does not import it.
- **`benchmarks/`** — built-ins. `reach` is a dependency-free toy suite. The others are
  simulator suites, each a package with a driver (its hiRobot body) and a benchmark,
  registered through the `hibench.benchmarks` entry point. They import the simulator only
  in `connect()` and run from their own environments (`docs/benchmarks/<suite>.md`):
  `metaworld` (MT50), `libero`, `libero_plus` (LIBERO-Plus, 10,030 perturbed variants on
  LIBERO's driver), `libero_pro` (LIBERO-PRO, on LIBERO's driver), `libero_mem` (LIBERO-Mem
  under its own eval), `vla_arena`, `robotwin` (plus `domino`), `robodojo`
  (Isaac Sim 5.1), `adroit` (DP3 / D4RL), `handson` (HandsOn, 66 bimanual Wuji-hand tasks,
  Isaac Sim 5.1, `CARTESIAN` palm poses + finger joints), `robocasa` (body `robocasa_gr1`), `simple`,
  `egobench`, `bigym` (BiGym 2.0, G1 with the GR00T-WBC lower body), `locomanilab`
  (LocoManiLab, 234 G1 tasks, a SONIC / HEFT / AMO whole-body controller in the env), `locoman`
  (LocoMan, 36 G1 tasks in plain MuJoCo, SONIC v1.1 `MOTION_LATENT`, imports LocoMan's evaluator),
  `humanoiddojo` (HumanoidDojo Main, 40 G1 tasks, MuJoCo physics under GEAR-SONIC `MOTION_LATENT`,
  Isaac Sim 5.1 render subprocess, imports the XR1-741 runtime; no extra, upstream's environment),
  `robocasa365` (body `robocasa365-pandaomron`, mobile manipulation, `CARTESIAN_DELTA` +
  `BASE_VELOCITY`), `behavior` (BEHAVIOR Challenge 2026 B100 on R1Pro, OmniGibson / Isaac Sim
  5.1, steps upstream's `BatchedEvaluator`, `BASE_VELOCITY` + torso / arm joints, one task per
  process), `vln_ce` (R2R / RxR in habitat-sim 0.1.7, one task per episode, skill or
  `BASE_VELOCITY` moves) and `vla_eval` (bridge to vla-evaluation-harness: SimplerEnv, the
  LIBERO family, arm RoboCasa v0.2).

**Invariants to preserve:**

- **The verdict is the evaluator's.** Scores come from `Evaluator` / `Benchmark.judge`, never
  from what the policy reports; `SelfReport` is recorded only.
- **Policies see a plain `hirobot.Robot`, and no scoring data.** No benchmark API on the policy path; a policy
  that runs a real robot runs a benchmark unchanged. If a suite needs something the
  `Robot` contract lacks, fix it in hiRobot. Rewards, scores, progress, subgoal flags and
  rubrics stay out of observations and are hidden by the evaluator (`SCORING_ATTRS`).
- **Driver calls stay on the policy's thread.** The runner never connects, resets or steps
  the env itself (robosuite binds its GL context to the creating thread).
- **Dependency direction is one-way.** hiBench → hiRobot only. Never import hiAgent,
  hiVLA, hiWBC or a model client in core; a test checks `import hibench` loads none.
- **Environment-side vs model-side preprocessing.** What the reference eval client does
  to the env (image flips, settle steps, env seeds, action layout) belongs in the
  hiBench driver; what the model needs belongs in the hiVLA backend.
- **Protocols match the published client.** Seeds, trial counts and budgets follow the
  paper's eval code; say which in the benchmark's docstring.
- **Simulator deps are optional and lazy.** One extra per suite; import inside
  `make_robot` / the driver's `connect`. Every suite keeps a test that runs without it.

## Conventions

License (Apache-2.0), `src/hibench` layout, ruff line-length 100 / py39 and the
README mirror the sibling hiRobot / hiVLA / hiAgent / hiWBC repos. User docs are
`README.md` and `docs/`: `docs/getting_started.md` (after the README's quick start: long
runs, writing a policy, running a method in its own environment), `docs/architecture.md` (core concepts, repository tree),
`docs/api.md` (public API) and `docs/benchmarks/` (`README.md` with the suite table, shared
install steps and how to add a suite; one `<suite>.md` per suite: protocol and its source,
interface, options, environment, smoke run, status). A new suite adds its page there and a
row to that table; the README only links the table (and shows a gallery tile if it has
one). The README answers what hiBench is and how to run a first example; details go to
`docs/`. Copy-and-run files live in `examples/` (one line each in `examples/README.md`;
`tests/test_examples.py` runs every one); `docs/` links them rather than repeating them.
`CONTRIBUTING.md` and `CHANGELOG.md` sit at the root. Docs are bilingual: each English page
(`README.md`, `CONTRIBUTING.md`, every page under `docs/`) has a Chinese `*.zh-CN.md` next
to it, with hiRobot's language-switch line under the title, and the two are kept in sync
whenever either changes (same sections, tables, code and numbers; Chinese pages link the
`.zh-CN.md` counterparts), including `CHANGELOG.md` and `CHANGELOG.zh-CN.md`.
pytest is pinned to `tests/`.

Do not commit weights, datasets, simulator assets, videos or run outputs.
