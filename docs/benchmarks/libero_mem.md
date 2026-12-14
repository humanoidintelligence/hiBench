# LIBERO-Mem

English | [简体中文](./libero_mem.zh-CN.md)

Benchmark: `libero_mem`. The 10 [LIBERO-Mem](https://github.com/libero-mem/libero-mem)
tasks ([arXiv 2511.11478](https://arxiv.org/abs/2511.11478)): memory-dependent
manipulation in LIBERO's kitchen scene, where the current frame does not show how far
the task has got (how many times the bowl has been placed, which basket the cream
cheese went into). A Franka Panda in LIBERO-Mem's robosuite 1.4.1 fork, OSC_POSE
controller, 20 Hz.

`vla_eval -o suite=libero_mem` runs the same tasks under vla-evaluation-harness's
protocol instead; see [The two protocols](#the-two-protocols).

## Tasks

| ID | Task | Memory | Subgoals | Step budget |
|---|---|---|---|---|
| 0 | pick up the bowl and place it back on the plate | OM | 1 | 200 |
| 1 | lift the bottle and put it down on the plate | OM | 1 | 290 |
| 2 | lift the bowl and place it back on the plate 3 times | OS | 3 | 320 |
| 3 | pick up the bottle and put it down the plate 3 times | OS | 3 | 370 |
| 4 | lift the bowl and place it back on the plate 5 times | OS | 5 | 450 |
| 5 | pick up the bowl and place it on the plate 7 times | OS | 7 | 655 |
| 6 | swap the 2 bowls on their plates using the empty plate | OR | 3 | 480 |
| 7 | rotate the 3 bowls on their plates from left to right using the empty plate | OR | 4 | 675 |
| 8 | put the cream cheese in the nearest basket and place that basket in the center | OO | 2 | 390 |
| 9 | put the cream cheese in the nearest basket and place the empty basket in the center | OO | 2 | 390 |

Memory dimensions, as the paper groups them: OM object motion, OS object sequence,
OR object relations, OO object occlusion. Each task's `memory` tag carries it, and
results are grouped by it.

## Protocol

The protocol follows LIBERO-Mem's own eval, `scripts/mem_6_run_evaluation_env_pred.py`
at commit `0eee0defa4024e51511b6e15a79f30e9620209de`, which the paper calls the
official evaluator and step budgets.

- **Trials:** 20 per task. `split=seen` (the default) starts trial `k` from init
  state `k` (demonstrations 1-20, which are in the training data); `split=unseen`
  from init state `100 + k` (demonstrations 101-120, held out). The paper's tables
  use the seen split.
- **Reset:** reseed the env with seed 0, reset, restore the init state, clear the
  subgoal tracker, then run 20 no-op ticks (`[0]*6 + [-1]`, gripper open) so the
  objects settle. These ticks are not episode steps.
- **Step budget:** the task's (table above), not counting the settle ticks.
- **Goals:** LIBERO-Mem's BDDL goals are `Sequence` and `Or` nodes over subgoals,
  tracked online. Before each action the driver advances the tracker on the current
  state. A subgoal counts once it has held for 6 ticks after 16 ticks of not
  holding. Once all subgoals are done the final state must keep holding; if it stops
  holding for more than 5 ticks the episode is marked overshot and cannot succeed.
- **End:** the episode runs the full budget; it does not stop at the first success.
- **Success:** the goal holds after the last action, as the eval reads `done`.
- **`tiered_success`** (higher is better): the fraction of the task's ordered
  subgoals reached, 1.0 on success. The paper reports it next to task success.

### Differences from LIBERO-Mem's eval

- **Step budget.** Upstream runs `max(budget, len(demo) + 20)` actions, `demo` being
  the recorded demonstration of that init state with its leading no-ops cut. Here
  the budget is the fixed table alone, so it does not depend on demonstration data.
  Over the 400 seen and unseen episodes, the demonstration is longer in 5 (one each
  in tasks 2 unseen, 3, 5, 7 and 9 seen), by 3 to 12 steps; every other episode
  gets the same budget as upstream.
- **Gripper.** Upstream's policy loop binarises the gripper itself
  (`sign(2g - 1)`). Here the policy sends its own value; see Interface.
- **Env construction.** Upstream builds the task env with depth and segmentation
  cameras (for its annotations) and reward shaping. The driver uses LIBERO-Mem's
  `OffScreenRenderEnv` with the two RGB cameras. It keeps upstream's
  `DeterministicInitWrapper` step, rebuilding the sim from its model XML after each
  reset: without it, replayed demonstrations that succeed upstream fail.
- **Overshoot flag.** Upstream's `reset_subgoal_progress` leaves the overshoot flag
  set from the previous episode on the same env. The driver clears it on each
  reset, so every episode starts the same.

### The two protocols

| | `libero_mem` | `vla_eval -o suite=libero_mem` |
|---|---|---|
| Follows | LIBERO-Mem's eval | vla-evaluation-harness at `b04a26b` |
| Trials | 20, seen (0-19) or unseen (100-119) init states | 50, init states 0-49 |
| Env seed, settle ticks | 0, 20 | 7, 10 |
| Step budget | per task, 200-675 | 1000 |
| End | full budget, success at the end | first success |
| Images | flipped up-down | rotated 180 degrees |
| `tiered_success` | yes | no |

Use `libero_mem` to compare with the LIBERO-Mem paper.

## Interface

As [LIBERO](libero.md#interface), except for the images.

| | |
|---|---|
| Action | `CARTESIAN_DELTA`: `ee_targets["eef"]` = `[dx, dy, dz, dax, day, daz]` and `gripper["eef"]`. The absolute-pose `CARTESIAN` mode from [`libero`](libero.md#interface) also works; it is not LIBERO-Mem's own interface and is recorded in the result's `action_modes` |
| Gripper | `openness` (default): `[0, 1]`, 0 closed, sent as `1 - 2g`. `raw`: LIBERO's `[-1, 1]`, -1 open, passed through |
| `joint_pos` | `eef_pos (3) \| eef axis-angle (3) \| gripper qpos (2)` (8-D); arm joints in `extra["arm_joint_pos"]` |
| Images | `agentview` and `wrist`, 256x256, flipped up-down (`[::-1]`): upstream rotates 180 degrees and then flips left-right, as LIBERO-Mem's training data stores frames. `image_flip=rot180` gives LIBERO's rotation |

## Options

`hibench run libero_mem -o key=value`:

| Option | Default | Meaning |
|---|---|---|
| `split` | `seen` | `seen` or `unseen` init states |
| `trials` | 20 | Episodes per task, 1-20 |
| `max_steps` | the task's | Step budget |
| `gripper` | `openness` | `openness` or `raw` |
| `image_flip` | `vflip` | `vflip` (LIBERO-Mem's) or `rot180` (LIBERO's) |

## Environment

`hibench setup libero_mem` builds this environment, fetches its assets and runs a
short `idle` episode; see [Install a suite](README.md#install-a-suite). The rest
of this section is the setup by hand.

LIBERO-Mem ships its own forks of robosuite and robomimic, so it needs its own
environment (not the `libero` one).

1. Create a Python 3.11 environment, install hiRobot and the CPU build of torch.
2. `pip install -e '.[libero_mem]'` from the hiBench checkout.
3. Clone LIBERO-Mem at `0eee0defa4024e51511b6e15a79f30e9620209de`. Install
   `thirdparty/robomimic` and `thirdparty/robosuite` with `pip install --no-deps -e`,
   then the checkout with
   `pip install --no-deps --config-settings editable_mode=compat -e <checkout>`.
4. Write `$LIBERO_CONFIG_PATH/config.yaml` pointing `benchmark_root`, `bddl_files`,
   `init_states`, `datasets` and `assets` into `<checkout>/libero/libero`.
5. Build the init states. Upstream ships `.pruned_init` files for 4 tasks only. The
   eval restores the `init_state` of each episode of the
   [LIBERO-Mem-Raw](https://huggingface.co/datasets/libero-mem/LIBERO-Mem-Raw)
   demos (410 MB, public). Download the 10 `<task>_demo.hdf5` files and write each
   task's 120 init states, in demo order, to `<init_states>/libero_mem/<task>.pruned_init`:

   ```python
   import h5py, numpy as np, torch
   with h5py.File(f"{raw_dir}/{task}_demo.hdf5") as f:
       keys = sorted(f["data"], key=lambda k: int(k.split("_")[-1]))
       states = np.stack([f["data"][k]["init_state"][()] for k in keys]).astype(np.float64)
   torch.save(states, f"{init_states}/libero_mem/{task}.pruned_init")
   ```

   For the 4 tasks in `<checkout>/scripts/__init_data`, the result equals upstream's file.

Run with `MUJOCO_GL=egl` on a headless GPU machine.

## Smoke run

```bash
LIBERO_CONFIG_PATH=/path/to/config MUJOCO_GL=egl \
  hibench run libero_mem --policy idle --trials 1 --tasks 0 -o max_steps=20
```

## Status

- Tests against a fake env (`tests/test_libero_mem.py`); one real-sim smoke test
  skips when LIBERO-Mem is not installed.
- The `idle` smoke run has passed in the real simulator.
- Replaying the recorded demonstrations of the first 3 seen init states of each task
  gives the same task success as LIBERO-Mem's own eval loop on all 10 tasks (26 of
  30 succeed in both; the demos of tasks 2 and 7 do not all replay upstream either).
- No model baseline yet.

LIBERO-Mem is MIT-licensed, Copyright (c) 2023 Lifelong Robot Learning.
