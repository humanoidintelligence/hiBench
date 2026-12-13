# RoboTwin 2.0 and DOMINO

English | [简体中文](./robotwin.zh-CN.md)

Benchmarks: `robotwin` and `domino`. Both run on one driver for the dual-arm
aloha-agilex robot in SAPIEN.

- [RoboTwin 2.0](#robotwin-20)
- [DOMINO](#domino)
- [Interface](#interface)
- [Environment](#environment)
- [Status](#status)

## RoboTwin 2.0

[RoboTwin 2.0](https://github.com/RoboTwin-Platform/RoboTwin)'s 50 dual-arm
tasks. The protocol follows RoboTwin's own eval
(`scripts/eval_policy_xpolicylab.py` at commit `ea8b2112`, `eval_remote_policy`),
which the RoboTwin 2.0 leaderboard numbers come from.

- **Tasks:** the 50 tasks of `env_cfg/eval/all_tasks.yml`, in that order.
- **Settings:** `easy` runs task config `demo_clean` (clean table, seen
  instructions). `hard` runs `demo_randomized` (cluttered table, random
  backgrounds, lighting and table height, unseen instructions); most papers
  headline Hard. The summary groups by `setting`.
- **Trials:** 100 per task. Trial `k` runs the `k`-th seed from 100000 on that
  RoboTwin's expert (`play_once`) solves. RoboTwin finds these by running the
  expert at eval time; hiBench reads the lists vla-evaluation-harness ships
  (`src/vla_eval/benchmarks/robotwin/expert_seeds/`, Apache-2.0), each seed with
  the seen and unseen instruction RoboTwin draws for it. The driver checks their
  fingerprint (resolved configs plus the task's code) against the checkout at
  connect.
- **Step budget:** the task's `step_lim` (`_eval_step_limit.yml`, 400 to 1700
  `take_action` calls).
- **End:** an episode ends as soon as RoboTwin reports success.

RoboTwin's eval skips a seed whose scene breaks before the first action and
moves to the next one. hiBench's seed lists are fixed, so such an episode fails
instead.

Options (`hibench run robotwin -o key=value`):

| Option | Default | Meaning |
|---|---|---|
| `setting` | `easy` | `easy` or `hard` |
| `trials` | 100 | Episodes per task, at most 100 |
| `max_steps` | each task's | One step budget for every task |
| `root` | `$ROBOTWIN_ROOT` | The RoboTwin checkout |

End-effector actions (RoboTwin's `take_action(..., "ee")`, 16-D, planned by
CuRobo) are not offered yet; RoboTwin's published numbers use joint actions.

```bash
ROBOTWIN_ROOT=/path/to/RoboTwin hibench run robotwin --policy idle --trials 1 --tasks 0 -o max_steps=20
```

## DOMINO

[DOMINO](https://github.com/H-EmbodVis/DOMINO) is the dynamic-object fork of
RoboTwin 2.0 (Apache-2.0): 35 tasks where the target object moves on the table.
The protocol follows DOMINO's fixed-episode eval (`script/eval_policy.py` at
commit `9c94f2d3` with `--episode_manifest`).

- **Tasks:** the 35 tasks of `envs/*.py`, in name order (DOMINO has no eval task
  list).
- **Settings:** `easy` runs `demo_clean_dynamic`, `hard` runs
  `demo_random_dynamic` (cluttered table, random backgrounds, lighting and table
  height). Both use dynamic level 1 and coefficient 0.1, as the shipped configs do.
- **Episodes:** trial `k` is entry `k` of the task's episode manifest: the
  expert-solved seeds `script/screen_episodes.py` keeps from 100000 on, with the
  moving object's saved motion. DOMINO's default online mode re-runs the expert
  at eval time and may accept other seeds (its planner is random); the manifest
  fixes them.
- **Instructions:** `unseen`, drawn per episode as DOMINO does (every DOMINO
  policy config sets `instruction_type: unseen`).
- **Trials:** 100 per task; a manifest with fewer entries is refused.
- **Step budget:** the task's `step_lim`, as in RoboTwin.
- **End:** on success; on the moving object leaving the table before it is
  grasped (a failure); or at the budget. A task with a lift threshold fails if
  its success comes without the lift.
- **Metrics:** `manipulation_score` and `route_completion` (0-100, DOMINO's
  `EvalMetricsTracker`): route completion, times 0.5 when the object left the
  table and 0.8 per clutter object hit.

DOMINO checks the end conditions once per policy call, which may cover several
actions. hiBench cannot see policy calls and checks after each action; the two
agree when a policy sends one action per call.

hiBench ships no manifests: they are pickles that hold simulator RNG state and
are tied to the DOMINO checkout. Make them in the DOMINO checkout first:

```bash
python script/screen_episodes.py --task_name adjust_bottle --task_config demo_clean_dynamic --seed 0
```

This writes `eval_manifest/<task>/<config>/seed0.pkl` and a `.json` summary.
Runs compare only when they use the same checkout and the same manifests.

Options (`hibench run domino -o key=value`):

| Option | Default | Meaning |
|---|---|---|
| `setting` | `easy` | `easy` or `hard` |
| `trials` | 100 | Episodes per task |
| `max_steps` | each task's | One step budget for every task |
| `instruction` | `unseen` | `unseen` or `seen` |
| `root` | `$DOMINO_ROOT` | The DOMINO checkout |
| `manifest_dir` | `<root>/eval_manifest` | Where the manifests are |
| `manifest_seed` | 0 | The `--seed` the manifests were screened with |

```bash
DOMINO_ROOT=/path/to/DOMINO hibench run domino --policy idle --tasks 0 -o max_steps=20
```

## Interface

The same for both benchmarks.

| | |
|---|---|
| Action | `POSITION`: `joint_target` holds the 12 arm joints (left `fl_joint1-6`, then right `fr_joint1-6`); `gripper["left"]` / `gripper["right"]` the openings, already hiRobot's convention (`[0, 1]`, 0 closed), passed through. A missing gripper keeps its current value |
| Step | One `send_action` is one `take_action(qpos, "qpos")`: RoboTwin plans a time-optimal path to the target at 250 Hz and steps physics until both arms arrive (50 physics steps when planning fails). A step covers a variable stretch of simulated time; `step_lim` counts these calls |
| Images | `head_camera`, `left_camera`, `right_camera` (240x320, ray-traced), the cameras RoboTwin's eval sends. Rendering takes seconds, so it happens only when the policy asks for an observation |
| State | `joint_pos` the 12 arm joints, `gripper` the two openings, `ee_poses` converted to `[x, y, z, qx, qy, qz, qw]`, `extra["qpos"]` RoboTwin's 14-D `joint_action.vector` (left 6 + gripper, right 6 + gripper) |
| Reset | `setup_demo` builds the scene and settles it (2500 physics steps); those are not episode steps |
| `hold()` / `idle_step()` | Send the current joint targets and grippers (one `take_action`, so RoboTwin counts it too) |
| `now()` | Physics steps x 1/250 s |

## Environment

`hibench setup` does not build this environment. Build it by hand as below;
then `hibench setup robotwin --check --name <env>` reports what is missing (see
[Install a suite](README.md#install-a-suite)).

RoboTwin and DOMINO share one environment: Python 3.10, SAPIEN 3.0.0b1, with the
pins of the `robotwin` extra.

1. Clone [RoboTwin](https://github.com/RoboTwin-Platform/RoboTwin) at
   `ea8b21121ebb3cd201ff5b3fe361944ac94eda3f` and follow its
   `scripts/_install.sh` steps: the sapien and mplib patches, and CuRobo v0.7.8
   built from source. Download its assets.
2. Install hiRobot and `pip install -e '.[robotwin]'`. setuptools stays below 70,
   because sapien imports `pkg_resources`.
3. Point `-o root=` or `$ROBOTWIN_ROOT` at the RoboTwin checkout.
4. For DOMINO: clone [DOMINO](https://github.com/H-EmbodVis/DOMINO) at `9c94f2d3`,
   link RoboTwin's assets into it, point `$DOMINO_ROOT` at it, and screen the
   manifests as above.

RoboTwin reads its configs and assets by paths relative to its checkout, so the
driver changes the working directory to the checkout while connected.

## Status

- Tests against a fake env (`tests/test_robotwin.py`, `tests/test_domino.py`);
  real-sim smoke tests skip without a checkout.
- The `idle` smoke runs have passed in the real simulator: RoboTwin Easy and
  Hard, and DOMINO on locally screened manifests.
- No model baseline yet.

RoboTwin is MIT-licensed, Copyright (c) 2025 Tianxing Chen. DOMINO is
Apache-2.0-licensed.
