# Changelog

English | [简体中文](./CHANGELOG.zh-CN.md)

User-facing changes in each hiBench release, newest first. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/). Before 0.1.0, any
release may change the API or the result format incompatibly; such changes are
listed under "Removed" or "Changed" and marked **breaking**. A change that makes
old scores of a suite incomparable bumps that benchmark's `version`.

## [Unreleased]

## [0.0.7] - 2026-12-22

### Added

- robodojo `-o cartesian=true`: the two X5 arms also take `CARTESIAN` and `CARTESIAN_DELTA`
  end-effector targets in the frame of `ee_poses`, solved by RoboDojo's cuRobo IK, so hiRobot's
  `move_to_pose` tool is listed. Off by default (joint position, RoboDojo's published action
  space); the option is part of the run's spec. An IK failure raises and moves nothing.
- `hibench run --monitor-max-side N` sets the longest side, in pixels, of the camera frames
  `--monitor` sends (hiRobot's `LiveMonitor` shrinks them to 320 by default), so a viewer or
  agent reading the monitor can get full-size frames.
- locomanilab under `wbc=amo` also takes a plain `base_velocity` action (the arms and hands
  keep their last targets) and a plain `position` action over the 43 joints (arms and hands
  only; legs and waist stay with the whole-body controller), the two modes it lists in
  `action_modes`. `action_mode_info` describes both.
- locomanilab under `wbc=amo`: `action_mode_info["position"].ignored_joints` names the 12 leg
  and 3 waist joints, so a client such as hiUI can leave them out of per-joint controls
  (hiRobot 0.0.19 has the field; an older hiRobot drops it).
- `hibench describe`: `tasks[].assets` says whether a task's assets are on disk (`true` /
  `false`, `null` when the suite does not check), from the new `Benchmark.task_assets(task)`
  hook. RoboDojo checks each task's eval layouts and the objects, rooms, materials and
  backgrounds they use. `hibench setup <suite> --check` counts them in a `task-assets` item.
- `hibench setup`: an optional `mcp` item says whether `mcp` imports in the suite's
  environment (the agent track's MCP policies need it). It is not installed and does not
  change `ready`.
- `hibench setup locomanilab`: an `amo-weights` step checks the AMO controller's weights.
- `hibench run --monitor` sends the `scene` / `scene_state` events for locomanilab too.

### Changed

- hiBench now needs hiRobot 0.0.19 or later (`ActionModeInfo.ignored_joints`), and
  `hibench setup` installs hiRobot v0.0.19 into a suite's environment.
- **breaking** Policies no longer see scoring data. The evaluator reports `reward` as `None`
  (so hiRobot's MCP observation tools no longer return it) and no longer passes on the driver
  attributes listed in `hibench.evaluator.SCORING_ATTRS` (such as RoboDojo's `episode_score`,
  LocoMan's `progress`, EgoBench's `subtasks`). `success` and `done` are unchanged.
  `Benchmark.judge` and `episode_metrics` now get `scoring_view(evaluator)`, which still
  reads them, and episode records still carry `reward`.
- **breaking** robodojo: the observation no longer has `extra["detailed_instruction"]`.
  RoboDojo's detailed instruction ends in the task's scoring rubric. Scores are unchanged.

## [0.0.6] - 2026-12-20

### Changed

- `hibench setup` installs hiRobot v0.0.18 into a suite's environment unless `--hirobot` says
  otherwise. hiBench still needs only hiRobot 0.0.17 or later, and CI tests both.

### Added

- `hibench run --monitor` sends the whole simulated world for a 3D viewer: a `scene`
  event (MJCF XML with absolute asset paths, `nq`) after each reset, then `scene_state`
  (`qpos`) at the state rate. For libero, libero_plus, libero_pro, libero_mem, vla_arena,
  robocasa and robocasa365. Policies cannot read it: the driver hooks are private and the
  evaluator does not forward them. See [Live monitor](docs/api.md#live-monitor).

- `hibench describe SUITE --json` (or `--all`): the suite's robot, simulator, tasks and
  trials, the option its tasks depend on, whether its environment is ready on this machine,
  and the `hibench run` arguments of one episode, as JSON with `"schema": 1` for launchers
  such as hiUI. `variants.robots` gives each variant's robot, so one call covers every
  `-o wbc=...` of LocoManiLab. See [describe](docs/api.md#describe).
- `hibench run --first-trial K` runs trials `K` onward of each task with the seeds they get
  in a full run, e.g. `--tasks 2 --trials 1 --first-trial 3` for one episode.
- `hibench run --track agent` (and `run_benchmark(..., track="agent")`): an evaluation
  track for agents that act through skills. Tasks, seeds, scenes and the success check are
  the standard protocol's; each episode gets 3x the suite's step budget (`ceil(3 *
  max_steps)`, e.g. 900 steps for libero_goal). The run spec records `track` and
  `step_factor`, so agent runs never merge or resume with standard ones, and the report
  labels them. A standard run's spec is unchanged. `hibench describe` lists the tracks
  (`tracks`), and `describe --track agent` gives the agent budgets. See
  [Tracks](docs/api.md#tracks).
- Each `per_task` entry of the summary JSON adds `steps_mean`, `steps_max` and
  `wall_s_mean`: the steps and wall time the episodes used.
- Every episode record (`per_episode`, `episodes.jsonl`) and every `per_task` entry has
  `max_steps`, the step budget it ran under, so a result says its budget without the
  suite's table. Older results load with `None`.
- `hibench setup locomanilab --check` checks a LocoManiLab environment (imports and
  `$LOCOMANILAB_ROOT`); it does not build one.

## [0.0.5] - 2026-12-18

### Changed

- Needs hiRobot 0.0.17 or later (was 0.0.16): `--monitor` uses its `hirobot.record.live`.
  `hibench setup` installs hiRobot v0.0.17 into a suite's environment unless `--hirobot` says otherwise.

### Added

- `hibench run --monitor PATH.sock` streams a run live to a local socket for a viewer
  such as hiUI: state, camera frames and commands through hiRobot's
  `hirobot.record.live` (`pip install 'hirobot[live]'`), plus the events `run_start`,
  `episode_start`, `episode_end` and `run_end`. It does not change the run's identity.
- `run_benchmark` takes `on_evaluator(evaluator, task)` and `on_episode_start(task, episode)`
  callbacks.
- The `hibench setup --json` report gives each target's `python`: the environment's Python,
  `null` until the environment exists.
- `hibench setup` and `hibench status` find an environment you built yourself without
  `--prefix` / `--name`: `$HIBENCH_ENV_<SUITE>` (a conda environment name or a prefix), or a
  conda environment named `hibench-<suite>` (`_` written as `-`) when `$HIBENCH_HOME/conda/<suite>`
  has none. A found environment is only checked, never changed. `hibench install` does not look.

### Fixed

- `hibench run` stopped by SIGTERM now closes the evaluator, the policy and the episode log
  like Ctrl-C does. Both exit with code 130 and print `interrupted` without a traceback.

## [0.0.4] - 2026-12-15

### Added

- hiBench is on PyPI: `pip install hibench`, and `pip install 'hibench[<suite>]'` for a
  suite's extra. hiRobot comes from PyPI with it. A published GitHub Release uploads the
  package through `.github/workflows/publish.yml` (Trusted Publishing).

### Changed

- **Breaking:** the `robocasa`, `robocasa365` and `vla_eval` extras no longer install
  their git-only dependencies, because PyPI refuses a package whose metadata names a git
  URL. Install them from their repositories at the pinned commits first: robocasa and
  robosuite for `robocasa` and `robocasa365` (`hibench setup <suite>` already does it), and
  vla-eval for `vla_eval`. The suite pages list the commits and commands.
- The install instructions in the READMEs, the docs site and `docs/benchmarks/` use
  `pip install hibench` and `pip install hirobot` instead of installing hiRobot from git.

## [0.0.3] - 2026-12-14

### Added

- LIBERO, LIBERO-Plus, LIBERO-PRO and LIBERO-Mem take `CARTESIAN` actions: an absolute
  end-effector pose `[x, y, z, qx, qy, qz, qw]` in the robot base frame (the frame of
  `ee_poses["eef"]`), one 20 Hz tick per action. It is not these suites' own interface (`CARTESIAN_DELTA` is), so
  scores from it do not compare with delta-action scores; see
  [docs/benchmarks/libero.md](docs/benchmarks/libero.md#interface). Since the driver now
  lists `CARTESIAN`, hiRobot's MCP offers `move_to_pose` on these robots.
- Every episode records the `action_modes` it sent, and the result file has their union
  at the top level; `hibench run` prints it. Older result files load with `[]`.

### Fixed

- LIBERO, LIBERO-Plus and LIBERO-PRO no longer raise robosuite's `ValueError: executing
  action in terminated episode` after about 1000 steps when `max_steps` is above that.
  The env is built with robosuite's `ignore_done`, as LIBERO-Mem's already was, so the
  step budget is the only limit. The suites' standard budgets (220 to 520) never reached
  the horizon, so their scores are unchanged.

### Changed

- **Breaking:** LIBERO, LIBERO-Plus, LIBERO-PRO and LIBERO-Mem report `ee_poses["eef"]` in
  the robot base frame (the `robot0_base` body), as hiRobot specifies, not in world. The
  base sits at a different world position per scene (`(-0.66, 0, 0.912)` on the tabletop
  scenes) and is not rotated. `joint_pos` (the model state) stays in world, as LIBERO
  policies were trained on it, and `CARTESIAN_DELTA` actions are unchanged, so delta-action
  scores are unaffected.
- The docs site's config, plugin, includes, styles and Gemfile moved from `docs/` to
  `.github/docs-site/`, so `docs/` holds only the pages. Build with
  `.github/docs-site/build.sh`; the published site is unchanged.

## [0.0.2] - 2026-12-13

### Added

- `examples/`: `my_policy.py` (the smallest policy), `hibench_policy.py` (a
  template for a method repo's `examples/benchmark/hibench_policy.py` that asks a model
  server at `-p endpoint=`) and `split_and_merge.sh` (`--tasks` workers, then
  `hibench merge`). The getting started guide links them; the tests run each.
  The sdist includes `examples/`; the wheel does not.
- A documentation site built from `docs/` (Just the Docs), published to
  https://humanoidintelligence.github.io/hiBench/ by `.github/workflows/docs.yml`.
- CI (`.github/workflows/ci.yml`): ruff, and pytest on Python 3.9 to 3.12 against
  hiRobot v0.0.16 from its public repository.
- `behavior` benchmark: the BEHAVIOR Challenge 2026's 100 household activities
  (B100) on Galaxea R1Pro in OmniGibson (Isaac Sim 5.1), at BEHAVIOR-1K
  `fe66cc745` (v3.9.4). The driver steps the challenge's own `BatchedEvaluator`
  in-process: public-test instances 0-9 by default, one rollout each, upstream's
  1.5x human-demo step budget, RGB-D track observations, and upstream's
  `q_score`, `normalized_time` and `normalized_distance` beside success. The
  challenge's wall-clock budget is not reproduced. No pip extra (Isaac Sim); see
  `docs/benchmarks/behavior.md`.
- `locoman` benchmark: LocoMan's 36 released G1 loco-manipulation tasks in
  MuJoCo 3.2 under SONIC v1.1, following its synchronous evaluator at
  `1ccfdde` (20 fixed scenes per task, per-task deadline, ordered-subtask
  `progress` metric, results grouped by category). The driver imports the
  evaluator's physics, controller and checkers from a LocoMan checkout. New
  `locoman` extra; see `docs/benchmarks/locoman.md`.
- `humanoiddojo` benchmark: HumanoidDojo's 40 Main G1 loco-manipulation tasks
  (Apartment, Office, Retail, Industry), MuJoCo 3.3 physics under GEAR-SONIC
  and Isaac Sim 5.1 rendering, following its Main evaluator at `93aa863` (20
  fixed initial states per task, 9000 steps at 50 Hz, upstream's terminal
  outcome rules, phase score `ps` beside success). The driver imports the
  XR1-741 runtime's physics, controller, outcome monitor and phase scorer and
  runs upstream's Isaac render server as a subprocess; `-o init=fresh` and
  `-o renderer=none` are available. No pip extra (upstream's own environment);
  see `docs/benchmarks/humanoiddojo.md`.
- `hibench setup <suite>`: one command that checks the machine (GPU and driver,
  EGL / OSMesa / Vulkan, free disk; read only, never sudo, prints the fix),
  builds the suite's environment with hiRobot and hiBench in it, fetches its
  data and ends with a short `idle` run. It lists the commands and asks before
  installing (`--yes` / `-y` does not ask; with stdin not a terminal it only
  checks). `--check` only reports what is missing. Exit 0 ready, 1 something
  required missing or failed, 2 bad arguments. `--json` gives the report in the
  format `hirobot setup` and `hiwbc.setup` share (`"schema": 1`: `tool`, `mode`,
  `ready`, `targets`, items with `kind`, `name`, `required`, `status`). Pointed
  at an environment built by hand (`--name`, `--prefix`), it only checks. New manifests:
  `adroit`, `vla_arena`, `libero_pro`, `libero_plus`, `libero_mem`, `robocasa`
  and `bigym` build end to end; `handson`, `robodojo`, `behavior`, `robotwin` and
  `vln_ce` are check-only. Datasets with terms to accept (BEHAVIOR-1K,
  Matterport3D) stay manual steps. See `docs/benchmarks/README.md#install-a-suite`.
- `hibench install <suite>`, `hibench fetch <suite>` and `hibench status` build a
  suite's conda environment from a manifest
  (`src/hibench/benchmarks/<suite>/install.toml`). The manifest pins the
  upstream sources to a commit and lists the pip steps, config files, asset
  downloads and environment variables. Every step is skipped when already done.
  Everything goes under `$HIBENCH_HOME` (default `~/.cache/hibench`). Manifests
  so far: `metaworld`, `libero`, `robocasa365`. The `libero` driver uses the
  config written by `hibench install` when `LIBERO_CONFIG_PATH` is unset. See
  `docs/benchmarks/README.md#install-a-suite`.

- `libero_mem` benchmark: LIBERO-Mem's 10 memory-dependent tasks run natively,
  under LIBERO-Mem's own eval protocol (20 trials on seen or unseen init states,
  per-task step budget, success judged at the end, `tiered_success` metric,
  results grouped by memory dimension). New `libero_mem` extra; see
  `docs/benchmarks/libero_mem.md`. `vla_eval -o suite=libero_mem` is unchanged.
- `libero_plus`: a native LIBERO-Plus benchmark (fork pinned at `4976dc3`), with
  10,030 perturbed variants of the four LIBERO suites along seven axes. It reuses
  the `libero` driver, runs 1 trial per variant, and reports by `category`,
  `suite` and `level`. Options are `suite`, `category`, `level`, `trials`,
  `max_steps` and `gripper`, and the `libero_plus` extra installs its dependencies
  (see `docs/benchmarks/libero_plus.md`). The bridge still works through
  `vla_eval -o suite=libero_plus`.
- `libero_pro`: a native LIBERO-PRO benchmark on LIBERO's driver (new extra
  `libero_pro`, hiRobot body `libero_pro`). It covers 25 suites of 10 tasks: the
  `object`, `swap`, `lan` and `task` perturbations of the four LIBERO suites, and the
  `with_mug`, `with_yellow_book` and `with_milk` scenes. The protocol is LIBERO-PRO's
  own evaluation: one trial per init state, env seed 7, the base suite's step budget.
  The new option `instruction=filename|bddl` picks the instruction sent to the policy.
  `filename` (default) is the one LIBERO-PRO's evaluation sends, which for `_lan` and
  `_task` is still the original instruction. `bddl` sends the paraphrase or new task
  from the BDDL file. The bridge `vla_eval -o suite=libero_pro` still works.
- `Policy.location_options` (default `("endpoint",)`): options that say where a
  policy's system runs. They are recorded in `meta["policy_location"]`
  (`policy_locations` after a merge) and left out of `meta["spec"]`, so workers
  that reach one model through different servers merge, and a run resumes
  against a server on a new port. Before, `-p endpoint=` was part of the spec.
- `SelfReport.metrics`, recorded as each episode's `self_metrics`: what a policy
  measured about itself (for example an agent's LLM calls, tokens, latency or
  cost), as JSON. Like `self_success` and `self_summary` it is never scored.
  Results written before it load with `self_metrics = {}`.
- Documentation: "Run a method in its own environment" in Getting started.
- `--policy` (and `get_policy` / `make_policy`) also takes `path/to/file.py:ClassName`
  and `pkg.module:ClassName`, so a policy needs no registration. The run's identity
  uses the class's `name` (or the class name), never the path; the path is recorded
  in `meta["policy_source"]`, so the same file in two checkouts resumes and merges.
  An unknown policy name's error suggests the path form, and a policy file that
  imports a missing `hivla` / `hiagent` names the client to install. hiVLA's and
  hiAgent's policies move to `examples/benchmark/hibench_policy.py` in each repo.

### Changed

- Needs hiRobot 0.0.16 or later (was 0.0.9). This release ships with hiRobot
  0.0.16 and is tested on it. The `libero` driver imports
  `hirobot.ActionModeInfo`, which hiRobot added in 0.0.15, so on 0.0.9 to 0.0.14
  `import hibench.benchmarks.libero` fails.
- **Breaking** (module paths only): `IdlePolicy` moves into `hibench.policy`
  and the `hibench.policies` package is gone, so `--policy
  hibench.policies.idle:IdlePolicy` becomes `--policy hibench.policy:IdlePolicy`.
  `hibench.install` and `hibench.setup` merge into the package `hibench.setup`
  (`manifest`, `shell`, `steps`, `install`, `report`, `system`, `suite`).
  `hibench.IdlePolicy`, `--policy idle`, the `hibench.policies` entry-point
  group and every CLI command, output and exit code are unchanged.
- **Breaking** (for scripts written against main since the setup work):
  `hibench install` exits 1, not 3, when only a manual step is left, and
  `install`, `fetch` and `setup` exit 2 for bad arguments (an unknown suite,
  `--prefix` with `--name`). The codes match `hirobot setup`: 0 ready, 1
  missing, 2 bad arguments. `hibench setup --json` no longer has `exit_code`,
  `suites` and `steps`; read `ready` and `targets[].items`.
- **Breaking:** once hiVLA and hiAgent drop their `hibench.policies` entry points,
  `--policy hivla` / `--policy hiagent` no longer work. Use the path form:
  `--policy <hiVLA checkout>/examples/benchmark/hibench_policy.py:HiVlaPolicy` or
  `--policy <hiAgent checkout>/examples/benchmark/hibench_policy.py:HiAgentPolicy`. The
  run identity is unchanged (`hivla` / `hiagent`), so old results still resume
  and merge.
- A policy class with an empty `name` (e.g. `Policy(act=fn)`) now appears in
  `meta["spec"]["policy"]` as its class name instead of `""`.

- `libero` and `libero_mem`: the robot's embodiment now carries
  `action_mode_info["cartesian_delta"]`. It says the deltas are normalised and
  clipped to `[-1, 1]`, gives the measured displacement per tick (about
  0.0126 m and 0.06 rad at 1.0), the axes, the gripper convention of the
  run's `gripper=` mode, and that every action must carry `gripper['eef']`
  (the driver refuses one without it). hiRobot's `describe_robot` shows it, so **agent
  policies now see more text than before**; VLA policies and the actions sent
  are unchanged, and so is the run identity. Needs hiRobot 0.0.16 (see above).
- Documentation: the Supported-benchmarks table now lists `libero_plus`,
  `libero_pro` and `libero_mem` (LIBERO-Plus / -PRO / -Mem) as their own rows.
  These have run through `vla_eval` since 0.0.1 (`vla_eval -o suite=libero_plus`
  and so on); only the README omitted them.
- Documentation: the README is shorter. The suite table lives only in
  `docs/benchmarks/README.md` (now with the Type column); long runs and writing a
  policy moved to the new `docs/getting_started.md`, the core concepts and the
  repository tree to the new `docs/architecture.md`, and adding a suite to the
  Benchmarks page. Nothing was removed.
- Documentation: the README gallery ends with a "See all →" tile that links to the
  full suite table in `docs/benchmarks/README.md`.
- Documentation: the README gallery no longer shows VLN-CE (navigation only; the gallery
  shows manipulation and loco-manipulation), so "See all →" ends the second row.
- Documentation: every suite page with a manifest says whether `hibench setup`
  builds its environment or only checks it; `libero_pro` gains its smoke run and
  status; the architecture diagram lists all 22 suites and shows hiVLA's and
  hiAgent's glue scripts.
- `libero`: when a suite's init states are missing, the error names the
  `config.yaml` the paths came from and suggests `LIBERO_CONFIG_PATH` or
  `hibench install libero`.

## [0.0.1] - 2026-11-30

First public release: an evaluation layer that runs robot benchmarks under their
published protocols and scores a policy through a plain hiRobot `Robot`.
Needs hiRobot 0.0.9 or later.

### Added

- **Contracts**: `Benchmark` (tasks, scene, seeds, budgets, `judge`, metrics,
  `version`), `Policy` (`act` or `rollout`, `robot()` for real-robot suites) and
  `Evaluator`, the `hirobot.Layer` handed to the policy that forces the seed,
  counts steps, latches success and refuses commands once the episode is over.
- **Runner and results**: `run_benchmark`, `SuiteResult` with micro and macro
  success rates, per-group summaries and 95% intervals (`hibench.stats`), a
  per-episode JSONL log with resume, and `merge` for workers that split a run.
- **CLI**: `hibench list`, `policies`, `tasks`, `run` and `merge`.
- **Benchmarks**: `reach` (dependency-free toy suite), `metaworld`, `libero`,
  `vla_arena`, `robotwin`, `domino`, `robodojo`, `adroit`, `handson`, `robocasa`,
  `simple`, `egobench`, `bigym`, `locomanilab`, `robocasa365`, `vln_ce` and `vla_eval`, each
  with its simulator as an extra and tests against a fake simulator. None has a model baseline yet.
- **Policies**: the built-in `idle`, for checking a suite without a model.

[0.0.7]: https://github.com/humanoidintelligence/hiBench/releases/tag/v0.0.7
[0.0.6]: https://github.com/humanoidintelligence/hiBench/releases/tag/v0.0.6
[0.0.5]: https://github.com/humanoidintelligence/hiBench/releases/tag/v0.0.5
[0.0.4]: https://github.com/humanoidintelligence/hiBench/releases/tag/v0.0.4
[0.0.3]: https://github.com/humanoidintelligence/hiBench/releases/tag/v0.0.3
[0.0.2]: https://github.com/humanoidintelligence/hiBench/releases/tag/v0.0.2
[0.0.1]: https://github.com/humanoidintelligence/hiBench/releases/tag/v0.0.1
