# RoboDojo

English | [简体中文](./robodojo.zh-CN.md)

Benchmark: `robodojo`. [RoboDojo](https://github.com/RoboDojo-Benchmark/RoboDojo)'s
simulation tasks for two ARX X5 arms in Isaac Sim 5.1. The protocol follows
RoboDojo's own eval (`scripts/eval_policy.sh` and `src/eval_client/main.py` at
commit `c3af1ac`), one env per process, as for a policy without `eval_batch`.

- [Protocol](#protocol)
- [Interface](#interface)
- [Environment](#environment)
- [Status](#status)

## Protocol

- **Tasks:** 54. These are the 42 tasks of RoboDojo's five capability dimensions
  (`scripts/internal/task_inventory.py`, from
  [the task list](https://robodojo-benchmark.com/doc/sim-tasks/)): generalization 12,
  memory 6, precision 8, long-horizon 8, open 8. Each of the 12 generalization tasks
  is followed by its `_random` variant (other tables, grounds, backgrounds and
  objects). The summary groups by `dimension`.
- **Trials:** the task's `eval_nums` (`task/RoboDojo/config/_task.yml`). That is 25
  for each generalization task and 25 for its `_random` variant, which RoboDojo's
  leaderboard pools into one 50-episode score, and 50 for every other task.
- **Episodes:** trial `k` plays RoboDojo's `k`-th eval layout
  (`Assets/Eval_Layout/RoboDojo/arx_x5/<seed>/<task>_<k>.json`). As in RoboDojo's
  eval, a layout whose scene comes out unstable or invalid is skipped and the next
  one is used, so later trials shift by the number skipped. RoboDojo ships 55
  layouts per 50-trial task and 30 per 25-trial task.
- **Layout sets:** `seed` 0, 1 or 2. RoboDojo's leaderboard runs all three and
  averages them, so a full result is three runs.
- **Step budget:** the task's `step_lim`, 200 to 1900 `take_action` calls at 25 Hz.
- **End:** as soon as the task's success check passes, or at the budget.
- **Metric `score`:** RoboDojo's per-episode score, 0 to 100: 100 on success,
  otherwise the task's partial credit for sub-goals. Its mean is RoboDojo's `score`;
  the success rate is RoboDojo's `success_rate`.

RoboDojo's eval also runs a PhysX log monitor for articulated-object tasks and drops
the episodes it flags. hiBench does not run it, so such an episode ends in an error.

Options (`hibench run robodojo -o key=value`):

| Option | Default | Meaning |
|---|---|---|
| `seed` | 0 | Eval-layout set: 0, 1 or 2 |
| `trials` | each task's `eval_nums` | Episodes per task |
| `max_steps` | each task's `step_lim` | One step budget for every task |
| `root` | `$ROBODOJO_ROOT` | The RoboDojo checkout |
| `cartesian` | `false` | `true`: the arms also take `CARTESIAN` / `CARTESIAN_DELTA` end-effector targets, solved by RoboDojo's cuRobo IK (see Interface). Off is RoboDojo's published action space. The option is part of the run's spec, so such runs are never pooled with standard ones |

```bash
ROBODOJO_ROOT=/path/to/RoboDojo OMNI_KIT_ACCEPT_EULA=YES \
  hibench run robodojo --policy idle --trials 1 --tasks 0 -o max_steps=20
```

## Interface

| | |
|---|---|
| Action | `POSITION`: `joint_target` holds the 12 arm joints (left `joint1-6`, then right); `gripper["left"]` / `gripper["right"]` the openings, already hiRobot's convention (`[0, 1]`, 0 closed), passed through. A missing gripper keeps its last commanded value; both start open |
| Cartesian (`-o cartesian=true`) | `CARTESIAN`: `ee_targets["left"]` / `["right"]` is `[x, y, z, qx, qy, qz, qw]` in the frame of `ee_poses`. `CARTESIAN_DELTA`: `[dx, dy, dz, dax, day, daz]` (an axis-angle rotation applied in that frame) added to the arm's last target; targets start from the measured pose after `reset`, `hold()` and a `POSITION` action. Each named arm is solved to 6 joints by RoboDojo's cuRobo IK (`robot_manager.solve_ik`), then sent as a `POSITION` step; an arm not named keeps its last joint command. If the IK finds no solution, `send_action` raises `ValueError` naming the arm and target, and nothing is sent. hiRobot's MCP tools then list `move_to_pose` |
| Step | One `send_action` is one RoboDojo `take_action`: joints and grippers are interpolated to the target over 10 physics steps (0.04 s), then the task's checks run |
| Images | `cam_head`, `cam_left_wrist`, `cam_right_wrist` (480x640 RGB). Rendering is slow, so it happens only when the policy asks for an observation |
| State | `joint_pos` the 12 arm joints, `gripper` the two openings, `ee_poses` the `link6` poses in the env frame as `[x, y, z, qx, qy, qz, qw]`, `extra["qpos"]` the 14-D `[left 6, left gripper, right 6, right gripper]`. RoboDojo's `extra_info["detailed_instruction"]` is not given: it ends in the task's scoring rubric, and a policy sees no scoring data |
| Instruction | Drawn by the env per episode; the language-grounded tasks fill in colours, categories or the target object |
| Reset | Closes the previous scene and relaunches the simulation on the next layout, as RoboDojo's eval loop does; the settling steps are not episode steps |
| `hold()` / `idle_step()` | Send the current arm joints and the last grippers (one `take_action`, so RoboDojo counts it too) |
| `now()` | Physics steps x 0.004 s |

## Environment

`hibench setup` does not build this environment. Build it by hand as below;
then `hibench setup robodojo --check --name <env>` reports what is missing (see
[Install a suite](README.md#install-a-suite)). Its `task-assets` item counts the tasks whose
eval layouts and the objects, rooms, materials and backgrounds they use are under
`$ROBODOJO_ROOT/Assets`; `hibench describe robodojo` gives each task's `assets`.

Python 3.11, Isaac Sim 5.1, CUDA 12.8 torch, RoboDojo's own Isaac Lab and cuRobo
forks. Isaac Sim needs an RTX GPU.

1. Clone RoboDojo at `c3af1ac6ad7302c0c09d17f4b050fd3a5c68c921` with its
   submodules (`third_party/IsaacLab`, `third_party/curobo`, `XPolicyLab`).
2. In a fresh Python 3.11 environment, follow RoboDojo's `scripts/install.sh`:
   torch 2.7.0 / torchvision 0.22.0 from the cu128 index,
   `isaacsim[all,extscache]==5.1.0` from `pypi.nvidia.com`, the Isaac Lab fork
   (`./isaaclab.sh --install none` in `third_party/IsaacLab`), and the cuRobo fork
   (`pip install -e ".[cu12]" --no-build-isolation` in `third_party/curobo`).
3. Install hiRobot and `pip install -e '.[robodojo]'`, which re-applies RoboDojo's
   runtime pins.
4. Download the assets from the
   [RoboDojo dataset](https://huggingface.co/datasets/RoboDojo-Benchmark/RoboDojo)
   into the checkout's `Assets/` (about 41 GB for all tasks), e.g.
   `huggingface-cli download RoboDojo-Benchmark/RoboDojo --repo-type dataset --local-dir <checkout>`.
   Then run `python utils/update_embodiment_config_path.py` from the checkout. The
   dataset ships only the robots' `*_tmp.yml` templates, and this script writes the
   planner configs (`Assets/Robots/<robot>/curobo.yml`) with the checkout's absolute
   path filled in. Run it again if the checkout moves.
5. Point `-o root=` or `$ROBODOJO_ROOT` at the checkout, and set
   `OMNI_KIT_ACCEPT_EULA=YES`.

Isaac Sim allows one simulation app per process. The driver starts it headless with
cameras on, with RoboDojo's Kit extensions and its zero-delay render settings, and
closes it at interpreter exit. RoboDojo imports its packages from the checkout, so
the driver puts the checkout on `sys.path` and changes the working directory to it
while connected.

## Status

- Tests against a fake env (`tests/test_robodojo.py`); the real-sim smoke test skips
  without a checkout.
- The `idle` smoke run has passed in the real simulator (`stack_bowls`, 2 trials of
  5 steps, layout set 0, on an RTX 4090; about 90 s including the Isaac Sim start).
- No model baseline yet.

RoboDojo is MIT-licensed, Copyright (c) 2026 RoboDojo Contributors.
