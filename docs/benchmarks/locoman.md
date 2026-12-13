# LocoMan

English | [简体中文](./locoman.zh-CN.md)

Benchmark: `locoman`. The 36 released evaluation tasks of
[LocoMan](https://github.com/zhutengjie/LocoMan)
([paper](https://arxiv.org/abs/2612.01678),
[site](https://zhutengjie.github.io/LocoMan_page/), data on Hugging Face
`Zhutengjie/LocoMan`): whole-body loco-manipulation for a Unitree G1 with two
Dex3 hands in MuJoCo scenes. A frozen SONIC v1.1 decoder turns one 64-D motion
token per 50 Hz step into body joint targets; each hand opens or closes on a
binary command. The protocol follows LocoMan's synchronous MuJoCo evaluator
at commit `1ccfdde` (`eval/sync_eval_mujoco_gr00t/run.py`, the GR00T N1.7
entry point, and the shared `eval/sync_eval_mujoco/`), and the driver imports
that evaluator's physics, controller, camera and success checkers instead of
re-implementing them. The LocoMan repository states no license; its code is
used from your own checkout and is not redistributed.

- [Protocol](#protocol)
- [Interface](#interface)
- [Options](#options)
- [Environment](#environment)
- [Smoke run](#smoke-run)
- [LocoMan and LocoManiLab](#locoman-and-locomanilab)
- [Status](#status)

## Protocol

- **Tasks:** 36, six in each of six categories (Upper-Body-Manipulation,
  Lower-Body-Control, Long-Horizon-Execution, Bimanual-Coordination,
  Whole-Body-Coordination, Postural-Adaptation), with each task's annotated
  prompt. The paper describes 121 tasks; only these 36, and only the MuJoCo
  half, are released so far. The summary groups by `category`.
- **Trials:** 20 per task, trial `k` on the fixed scene `scene_<k>`. The
  simulation has no randomness: the scene XML fixes the episode. The reset
  seed is GR00T's per-scene model seed `42 + (task_index*100 + k)*100000`
  (`task_index` from upstream's `task_ids.py`), which the driver maps back to
  the scene; a policy can use it to seed its own sampling as upstream's GR00T
  server does.
- **Start:** the dataset stance (the calibrated standing pose of
  `standing_pose.json`, keeping the scene's position and heading), the head
  camera set from the task's `camera.json`, then 0.4 s (20 steps) of SONIC
  standing before the first observation. The task clock starts after it.
- **Step budget:** the task's deadline in `eval_timeouts.json` (`sonic_1_1`,
  10 to 48 s), in 50 Hz control steps (500 to 2400).
- **Success:** the task's checker after every control step (no hold time,
  objects slower than 0.05 m/s); the episode ends at the first success.
- **Failure:** a checker failure, or the pelvis below 0.4 m or tipped over
  for 0.5 s (`robot_fell`; tasks whose checker judges falls itself skip this
  test).
- **Metric `progress`:** the fraction of the task's ordered subtasks completed
  at the end of the episode, in [0, 1] (upstream's "atomic progress"; a
  success scores 1; higher is better).

A MuJoCo error (upstream raises on MuJoCo's bad-state warnings) or a fall
during the warmup ends the episode as a failure; upstream marks such a trial
invalid and leaves it out of the rate.

## Interface

| | |
|---|---|
| Action | `MOTION_LATENT`: `latent` = the 64-D SONIC token, decoded by the SONIC v1.1 decoder (10 frames of history) into the 29 body targets. Values past `|1.25|` are refused, upstream's bound |
| Hands | `gripper` `{"left": g, "right": g}` in [0, 1], 0 closed. Upstream's hands are binary: a hand closes when `g <= 0.5`; a hand not named stays open. The fingers move toward the target at most 0.25 rad every 2 ms |
| Helper | `to_command` turns an Action into upstream's `(token, hands)` |
| Hold | `hold()` makes SONIC's standing token (with the stance's hands) the held command; `idle_step` steps once under the held command, so the `idle` policy reproduces upstream's `--smoke-test` |
| `joint_pos`, `joint_vel` | 43: the 29 body joints, then the left and the right hand (thumb 0-2, index 0-1, middle 0-1), `JOINTS` order. A model that wants another order (GR00T's index-middle-thumb) reorders them itself |
| `base_orientation` | Pelvis quaternion `[x, y, z, w]` |
| `base_angular_velocity` | Free-joint angular velocity (pelvis frame) |
| `base_position` | Pelvis position, world frame (`base_frame="world"`) |
| `extra` | `projected_gravity`: gravity in the pelvis frame, what the decoder reads |
| Images | `head_camera_left`, 672x376 RGB from the calibrated head camera, rendered at the state the observation describes |
| Instruction | The task's annotated prompt |
| Control | 50 Hz; each step runs the scene's physics substeps (0.5 ms timestep, 40 per step in the released scenes); `now()` is simulated time, warmup included |

Upstream's models query every 5 (GR00T) or 10 (WB-WAM) steps and execute an
action chunk in between; a hiBench policy decides that cadence itself.

## Options

`hibench run locoman -o key=value`:

| Option | Default | Meaning |
|---|---|---|
| `trials` | 20 | Scenes per task, from `scene_00` |
| `max_steps` | each task's | One step budget for every task |
| `root` | `$LOCOMAN_ROOT` | The LocoMan code checkout |
| `assets` | `$LOCOMAN_ASSETS`, else `root` | The directory holding `data/`, `mujoco/` and `sonic/` |
| `onnx_threads` | 1 | SONIC decoder threads (upstream's default) |

## Environment

The `locoman` extra pins the evaluator client's requirements
(`eval/requirements.txt`): MuJoCo 3.2.0, NumPy 1.26.4, onnxruntime 1.18.1.
Use its own environment with Python 3.11; it does not share one with
`locomanilab` (MuJoCo 3.3.1, NumPy 2).

```bash
git clone https://github.com/zhutengjie/LocoMan.git
git -C LocoMan checkout 1ccfdde
pip install <hiRobot>                       # see the Quick start in the README
pip install -e '<hiBench checkout>[locoman]'
hf download Zhutengjie/LocoMan --repo-type dataset --local-dir <assets> \
  --include 'data/eval_tasks_six_categories/*' --include 'mujoco/*' --include 'sonic/*'
```

The assets are about 3.9 GB: the scenes (94 MB), the MuJoCo models (3.7 GB,
34k files) and the SONIC v1.1 export (200 MB). The scene XMLs reference the
models by relative path, so keep `data/` and `mujoco/` side by side. No model
checkpoint is needed. Render headless with `MUJOCO_GL=egl` (the default the
driver sets).

## Smoke run

```bash
LOCOMAN_ROOT=/path/to/LocoMan LOCOMAN_ASSETS=/path/to/assets \
  hibench run locoman --policy idle --tasks 2 -o trials=1
```

Task 2 is `Upper-Body-Manipulation/task3` ("Open the top drawer.", 650
steps), upstream's default task. `idle` stands under SONIC's standing token,
as upstream's `--smoke-test`, and never succeeds.

## LocoMan and LocoManiLab

Two separate projects that share the G1 and SONIC v1.1's 64-D token:

| | `locoman` | `locomanilab` |
|---|---|---|
| Upstream | LocoMan (SJTU, HKU, ...) | LocoManiLab (Gamma-Robot) |
| Simulator | Plain MuJoCo 3.2.0, LocoMan's own scenes and loop | robosuite / RoboCasa on MuJoCo 3.3.1 |
| Tasks | 36, 20 fixed scenes each | 234, each one `(env, scene)` with seeded jitter |
| Controller | SONIC v1.1 only | SONIC, HEFT or AMO |
| Hands | Binary open / close | 14 finger position targets |
| Camera | 672x376 calibrated head camera | 320x240 ego view |
| Score | Success, plus ordered-subtask `progress` | Success, plus `genuine` |

## Status

- Tests against a fake upstream (`tests/test_locoman.py`): the task table and
  deadlines, GR00T's seed formula and its inverse, the action conversion, the
  reset / step / judge loop and the run through the evaluator.
- Parity with upstream: on `Upper-Body-Manipulation/task3` `scene_00`, the
  `idle` policy and upstream's `--smoke-test` give the same MuJoCo integration
  state, bit for bit, after the warmup and after each of the 650 control steps,
  and both end at the deadline. `idle` over that task's 20 scenes ends every
  trial at the 650-step deadline with no success and no error.
- No model baseline yet. The leaderboard in LocoMan's README (GR00T N1.7,
  WB-WAM, ...) needs those models served to hiBench; it is not reproduced here.
