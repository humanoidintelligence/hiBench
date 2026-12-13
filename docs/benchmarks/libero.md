# LIBERO

English | [简体中文](./libero.zh-CN.md)

Benchmark: `libero`. The five [LIBERO](https://github.com/Lifelong-Robot-Learning/LIBERO)
manipulation suites: a Franka Panda in robosuite 1.4 under the OSC_POSE
controller, at 20 Hz.

## The LIBERO series

The README gallery shows one tile for the suites built on LIBERO's scenes and tasks:

| Suite | Benchmark | Guide |
|---|---|---|
| LIBERO | `libero` (native), or `vla_eval -o suite=libero` | this page, [vla_eval.md](vla_eval.md) |
| LIBERO-Plus | `libero_plus` (native), or `vla_eval -o suite=libero_plus` | [libero_plus.md](libero_plus.md), [vla_eval.md](vla_eval.md) |
| LIBERO-PRO | `libero_pro` (native), or `vla_eval -o suite=libero_pro` | [libero_pro.md](libero_pro.md), [vla_eval.md](vla_eval.md) |
| LIBERO-Mem | `libero_mem` (native), or `vla_eval -o suite=libero_mem` | [libero_mem.md](libero_mem.md), [vla_eval.md](vla_eval.md) |
| VLA-Arena | `vla_arena` (native) | [vla_arena.md](vla_arena.md) |

## Protocol

The protocol follows openpi's LIBERO eval client (`examples/libero/main.py`),
which the published pi0 / pi0.5 LIBERO numbers come from.

- **Tasks:** the suite's tasks in LIBERO's order (task order 0): 10 per suite and
  90 in `libero_90`.
- **Trials:** 50 per task. Trial `k` starts from `init_states[k % 50]`, and the
  episode seed is the trial index.
- **Reset:** each reset reseeds the env with seed 7 (it moves objects even with a
  fixed init state), restores the init state, then runs 10 no-op ticks
  (`[0]*6 + [-1]`, gripper open) so the objects settle. These ticks are not
  episode steps.
- **Step budget:** set per suite: spatial 220, object 280, goal 300, 10 520, 90 400.
  The settle ticks do not count.
- **End:** an episode ends as soon as LIBERO reports success (the BDDL goal holds).

## Interface

| | |
|---|---|
| Action | `CARTESIAN_DELTA`: `ee_targets["eef"]` = `[dx, dy, dz, dax, day, daz]` and `gripper["eef"]`, concatenated into LIBERO's 7-D OSC_POSE action |
| Action units | The six deltas are the controller's normalised input, not metres or radians. Each is clipped to `[-1, 1]`, so `dz=5` moves as far as `dz=1`. Measured on `libero_spatial` task 0, 1.0 moves the gripper about 0.0126 m per tick (20 ticks/s) once moving, a little less in the first 2-3 ticks, and turns it about 0.06 rad per tick. Axes are the robot base: +z up; in the `agentview` image +x points toward the camera and +y to the left. Every action must carry `gripper["eef"]`; the driver refuses one without it. The driver puts all this in the embodiment's `action_mode_info`, which hiRobot's `describe_robot` shows to agents |
| Gripper | `openness` (default): hiRobot's opening in `[0, 1]` (0 closed, 1 open), sent to LIBERO as `1 - 2g`. `raw`: LIBERO's own `[-1, 1]` (-1 open, +1 closed), passed through, which is what policies trained on LIBERO data emit |
| `joint_pos` | The model state, not the arm joints: `eef_pos (3) \| eef axis-angle (3) \| gripper qpos (2)` (8-D). The 7 arm joints are in `extra["arm_joint_pos"]` |
| Other state | `ee_poses["eef"]` as `[x, y, z, qx, qy, qz, qw]`; `gripper["eef"]` the finger opening |
| Images | `agentview` and `wrist`, 256x256, rotated 180 degrees (`[::-1, ::-1]`) as openpi trained on them |
| `hold()` / `idle_step()` | `hold()` sends nothing (the controller takes only deltas). `idle_step()` steps one tick with a zero delta and the last gripper command |
| `now()` | Simulated time since the last reset |

## Options

`hibench run libero -o key=value`:

| Option | Default | Meaning |
|---|---|---|
| `suite` | `libero_spatial` | `libero_spatial`, `libero_object`, `libero_goal`, `libero_10` or `libero_90` |
| `trials` | 50 | Episodes per task |
| `max_steps` | the suite's | Step budget |
| `gripper` | `openness` | `openness` or `raw`, see above. openpi's LIBERO models (pi0, pi0.5) emit LIBERO's own gripper value, so run them with `raw` |

## Environment

LIBERO needs robosuite 1.4, which conflicts with other suites, so it gets its
own environment. Python 3.11 with the pins of the `libero` extra reproduces the
reference Python 3.8 setup's observations and actions.

`hibench install libero` does all of the steps below (see
[Install a suite](README.md#install-a-suite)). It clones LIBERO into
`$HIBENCH_HOME/src/LIBERO` and writes the config to
`$HIBENCH_HOME/config/libero/config.yaml`. The environment sets
`LIBERO_CONFIG_PATH` to that config. The driver also uses it when the variable is
unset, so `~/.libero` is used only when no installed config exists.

By hand:

1. Create a Python 3.11 environment and install hiRobot.
2. Install the CPU build of torch: `pip install torch==2.1.0 --index-url https://download.pytorch.org/whl/cpu`.
3. `pip install -e '.[libero]'` from the hiBench checkout.
4. LIBERO is not on PyPI and its `setup.py` packages nothing. Clone
   [LIBERO](https://github.com/Lifelong-Robot-Learning/LIBERO) at commit
   `8f1084e3132a39270c3a13ebe37270a43ece2a01` and install it with
   `pip install --no-deps --config-settings editable_mode=compat -e <checkout>`.
5. LIBERO reads its paths from `$LIBERO_CONFIG_PATH/config.yaml` (default
   `~/.libero`) and asks for them interactively when there is none. Write one
   that points `benchmark_root`, `bddl_files`, `init_states`, `datasets` and
   `assets` into the checkout.

Run with `MUJOCO_GL=egl` on a headless GPU machine.

## Smoke run

```bash
LIBERO_CONFIG_PATH=/path/to/config MUJOCO_GL=egl \
  hibench run libero --policy idle --trials 1 --tasks 0 -o max_steps=20
```

## Status

- Tests against a fake env (`tests/test_libero.py`); one real-sim smoke test
  skips when LIBERO is not installed.
- The `idle` smoke run has passed in the real simulator.
- No model baseline yet.

LIBERO is MIT-licensed, Copyright (c) 2023 Lifelong Robot Learning.
