# EgoBench

English | [简体中文](./egobench.zh-CN.md)

Benchmark: `egobench`. The
[Ego Humanoid Manipulation Benchmark](https://github.com/quincy-u/Ego_Humanoid_Manipulation_Benchmark):
a Unitree H1 with two Inspire hands at a table, in Isaac Lab 1.2 / Isaac Sim 4.2.

> [!WARNING]
> **Not yet run in Isaac Sim.** The IK path, joint order and observation keys
> are unverified; the suite has been tested only against a fake backend.

## Protocol

The protocol follows EgoVLA's evaluation (`human_plan/ego_bench_eval/`, EgoVLA
`09645b9`) and the EgoVLA paper (arXiv 2507.12440, section 5).

- **Tasks:** 12, 7 short-horizon and 5 long-horizon.
- **Backgrounds:** 5 rooms x 5 tables. `seen` is rooms 1-3 with table 1 (the
  demonstration backgrounds), 3 start poses x 3 repeats each: 27 rollouts per
  task. `unseen` is the other 22 backgrounds, 3 start poses x 1: 66 rollouts per
  task.
- **Scenes:** object placements come from EgoVLA's per-task shuffled
  `randomize_idx` list (the first 100 were for training). Start poses are the
  first frame of fixed demonstrations, reached in 100 warm-up ticks outside the
  budget.
- **Step budget:** set per task, 300 to 900 at 30 Hz (EgoVLA `TASK_MAX_HORIZON`).
- **End:** an episode ends as soon as the env reports success.

A hiBench task is one EgoBench task in one background, because the scene's
textures are fixed when it is built. So `seen` has 36 tasks of 9 trials and
`unseen` 264 tasks of 3. Each carries the tags `task`, `room`, `table` and
`horizon`; the summary groups by `task` and `horizon`. Isaac Sim starts one app
per process and rebuilding a scene in it is fragile, so run a few tasks per
process (`--tasks`) and pool the results with `hibench merge`.

## Interface

| | |
|---|---|
| Control | 30 Hz. Legs and torso are held at 0 |
| `CARTESIAN` | `ee_targets["left_hand"]` / `["right_hand"]`: the `L_hand_base_link` / `R_hand_base_link` pose `[x, y, z, qx, qy, qz, qw]` in the robot base frame. The arm joints are solved by differential IK (left `dls`, right `pinv`, as EgoVLA); hand joints ride along by name |
| `POSITION` | All 38 arm and hand joints in embodiment order |
| State | `ee_poses` in the base frame (the pelvis, fixed in this scene); `base_position` / `base_orientation` give the base in the environment frame; `extra` carries what EgoVLA's policy reads in that frame (finger tips, wrist poses); `subtasks` the latest subtask flags |
| Images | `images["main"]` / `depth["main"]`: the head-height camera EgoVLA uses (1280x720, fx = fy = 488.67). The eye and wrist cameras are opt-in |

## Options

`hibench run egobench -o key=value`:

| Option | Default | Meaning |
|---|---|---|
| `split` | `seen` | `seen` or `unseen` |
| `trials` | the split's (9 or 3) | Rollouts per background, at most that |
| `max_steps` | each task's | Step budget |
| `cameras` | `main` | Comma-separated: `main`, `left_eye`, `right_eye`, `left_wrist`, `right_wrist` |
| `device` | `cuda:0` | Simulation device |

## Environment

Python 3.10 with Isaac Sim 4.2.0 and Isaac Lab 1.2.0 (later versions change the
physics), in its own environment. pip cannot resolve these from hiBench, so
there is no extra.

1. Install torch 2.4.0 / torchvision 0.19.0 for CUDA 11.8, then
   `isaacsim[all]==4.2.0.2` and the matching `isaacsim-extscache-*` packages from
   `https://pypi.nvidia.com`.
2. Clone [Isaac Lab](https://github.com/isaac-sim/IsaacLab) at `v1.2.0` and
   `pip install -e` its `omni.isaac.lab`, `omni.isaac.lab_assets` and
   `omni.isaac.lab_tasks` extensions. Copy the benchmark's `source/apps/*.kit`
   into Isaac Lab's `source/apps/`.
3. Download the benchmark's assets (the
   [EgoVLA/Assets](https://huggingface.co/datasets/EgoVLA/Assets) dataset) into
   `source/extensions/humanoid.tasks/humanoid/tasks/data`.
4. Upstream `base_env.py` (`4489a67`) uses `PhysxCfg` without importing it:
   change its import to `from omni.isaac.lab.sim import SimulationCfg, PhysxCfg`.
5. `pip install -e` the benchmark's `humanoid.tasks` extension, hiRobot and hiBench.

The downloads are several GB.

## Smoke run

```bash
hibench run egobench --policy idle --tasks 0 -o trials=1 -o max_steps=20
```

## Status

- Tests against a fake backend (`tests/test_egobench.py`).
- Not yet run in the real simulator (the downloads did not finish).
- No model baseline yet.

The start poses are generated from EgoVLA (MIT License, Copyright (c) 2025 The
EgoVLA Project Developers).
