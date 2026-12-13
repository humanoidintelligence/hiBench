# HandsOn

English | [简体中文](./handson.zh-CN.md)

Benchmark: `handson`. [HandsOn](https://github.com/TsinghuaC3I/HandsOn): two
ROKAE AR5 arms (7 joints each) with Wuji Hand 1 dexterous hands (20 joints each)
on a fixed base, in Isaac Sim 5.1 / Isaac Lab v2.3.2. There are 66 tasks:
Core-50 and Transfer-16.

> [!WARNING]
> **Not yet run in Isaac Sim.** The suite has been tested only against a fake
> backend.

## Protocol

The protocol follows HandsOn's frozen leaderboard protocol `handson-eval-v1`
(HandsOn `c2d39af`: `leaderboard/README.md`,
`handson/handson/evaluation/leaderboard.py` and `native.py`) and the HandsOn
paper (arXiv 2610.26765).

- **Tasks:** 66. Core-50 (`t01`..`t50`) has demonstrations. Transfer-16
  (`eval_*`) is evaluation-only: 6 compositional, 3 deformable and 7
  generalization tasks.
- **Trials:** the `multi_task` track plans 100 trials per Core task and 50 per
  Transfer task, 5,800 in all. The `zero_shot` track takes the first 10 of each
  (`-o trials=10`).
- **Seeds:** trial `k` of a task uses HandsOn's public seed
  `sha256(["handson-eval-v1", "public", task, k])`. The seed picks the task
  setting, reset layout, camera jitter, goal and instruction. hiBench reproduces
  HandsOn's `PUBLIC_UNIVERSE_SHA256` over all 66 x 100 seeds.
- **Step budget:** each task's frozen 3xP75 budget from `budgets.json`, 222 to
  7,200 control steps at 30 Hz. It replaces the env's native time limit, as
  HandsOn's evaluator does.
- **End:** an episode ends when the native checker reports `info["succeed"]`,
  or when the env terminates or truncates (`t11_line_up_blocks` also ends on
  its `c12_direct_hand_contact` flag).
- **Score:** task-macro success on Core-50 and on Transfer-16. HandsOn's Overall
  is `(50 x Core + 16 x Transfer) / 66`. The summary groups by `suite` (`core` /
  `transfer`) and `category`.

Each HandsOn env starts its own Isaac Sim app, and closing that app ends the
process. Run one task per process (`--tasks N`) and pool the results with
`hibench merge`. A second task in the same process raises an error. The task's
trials reuse the app, and the driver closes it at interpreter exit. HandsOn's
own evaluator starts a fresh process per trial. The driver builds the env inside
`connect` and steps it synchronously, so every simulator call runs on the
policy's thread.

Kit's Vulkan renderer counts physical GPUs and ignores `CUDA_VISIBLE_DEVICES`.
Unless `HANDSON_ISAACSIM_RENDERER_GPU` is set, the driver sets it to the first
GPU in `CUDA_VISIBLE_DEVICES`. Without it Kit finds no device and blocks on an
error dialog.

### Differences from HandsOn's evaluator

The driver steps HandsOn's in-process EEF52 env
(`CONFIG_MAPPING[task]().get_environment(policy_mode=True, ...)`), which uses
the same EEF52 codec and native success checker as `python -m
handson.evaluation`. That evaluator also does things the driver does not:

- It settles each scene into a stable recording origin before the first action
  (`task_contracts.initialize`).
- It applies frozen per-task settings and solver limits (`setting_runtime`).
- It binds the instruction from the language bank by seed. The driver shows each
  task's canonical prompt.
- It writes per-trial receipts and videos.

Scores from this driver are therefore not leaderboard submissions.

## Interface

| | |
|---|---|
| Control | 30 Hz, absolute world-frame commands. No deltas, clipping or rescaling |
| `CARTESIAN` | `ee_targets["right_hand"]` / `["left_hand"]`: the palm pose `[x, y, z, qx, qy, qz, qw]` (m) in the world frame. `joint_target` with `joint_names` sets the 40 finger joints (rad, `right_finger{1-5}_joint{1-4}`, then left); fingers you leave out hold their measured value. HandsOn's own controller solves the arm joints |
| State | `ee_poses`: the two measured palm poses. `joint_pos`: the 40 finger joints. `extra["eef52_state"]`: HandsOn's raw 52-D state (right 26 then left 26; each is xyz, rotation vector, 20 fingers) |
| Images | `images["front"]` (854x480), `["wrist_left"]` and `["wrist_right"]` (848x480): HandsOn's three policy views |

## Options

`hibench run handson -o key=value`:

| Option | Default | Meaning |
|---|---|---|
| `split` | `all` | `all` (66), `core` (50) or `transfer` (16) |
| `trials` | 100 core / 50 transfer | Trials per task, at most the plan |
| `max_steps` | each task's 3xP75 | Step budget |
| `cameras` | `front,wrist_left,wrist_right` | Comma-separated views |
| `device` | `cuda:0` | Isaac Sim device |

## Environment

`hibench setup` does not build this environment. Build it by hand as below;
then `hibench setup handson --check --name <env>` reports what is missing (see
[Install a suite](README.md#install-a-suite)).

Python 3.11 with Isaac Sim 5.1.0.0 and Isaac Lab v2.3.2, in its own environment.
pip cannot resolve these from hiBench, so there is no extra. Build the
environment like this:

1. Install torch 2.7.0 (CUDA 12.8) and `isaacsim[all,extscache]==5.1.0` from
   `https://pypi.nvidia.com`.
2. Clone [Isaac Lab](https://github.com/isaac-sim/IsaacLab) at `v2.3.2` and run
   `./isaaclab.sh --install none`.
3. Clone HandsOn at `c2d39af` and run `pip install -c
   requirements/simulator-constraints.txt -e ./handson`. The robot and scene
   assets come with the checkout.
4. Install hiRobot and hiBench into the same environment.

The downloads are about 13 GB of wheels plus a 6.5 GB HandsOn checkout.

## Smoke run

```bash
hibench run handson --policy idle --tasks 0 -o trials=1 -o max_steps=20
```

## Status

- Tests against a fake backend (`tests/test_handson.py`).
- Real-sim smoke run on one RTX 4090: t01 with the idle policy, 3-step
  budget, ended `max_steps`. The driver renders the three path-traced views on
  every step, which takes about 2.9 s; physics takes about 30 ms.
- No model baseline run through hiBench yet. On HandsOn's leaderboard
  (Core-50 / Transfer-16 task-macro success) the best trained policy, OpenWAM,
  scores 29.1% / 0.4%. The best prompted agent, GPT-6.2 Astra (`move_eef`),
  scores 9.2% / 3.1%.

The task table, budgets and public seeds come from HandsOn (MIT License,
Copyright (c) 2026 HandsOn contributors).
