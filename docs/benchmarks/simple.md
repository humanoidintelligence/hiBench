# SIMPLE G1

English | [简体中文](./simple.zh-CN.md)

Benchmark: `simple`. The 12 whole-body Teleop tasks of
[SIMPLE](https://github.com/USC-PSI-Lab/SIMPLE): a Unitree G1 with hands,
MuJoCo physics and Isaac Sim images. The robot balances itself: SIMPLE's
decoupled whole-body controller (a SONIC RL lower body plus an interpolating
upper body) turns one command per control step into joint targets.

## Protocol

The protocol follows SIMPLE's `eval-decoupled-wbc` client (SIMPLE `5d6c6a8`,
`src/simple/cli/eval_decoupled_wbc.py` with `--data-format=lerobot`, as
`scripts/launch_psi0_eval_pair.sh` launches it).

- **Tasks:** 12, one DR level per run (`-o level=`, default `dr-level-0`). The
  summary groups by `level`. SIMPLE's 5 `*MP-v0` tasks (AMO lower body) are not
  included: their action format differs.
- **Trials:** trial `k` replays episode `k` of the level's eval data
  ([SIMPLE-eval](https://huggingface.co/datasets/USC-PSI-Lab/SIMPLE-eval)),
  which fixes the whole scene; 10 per task.
- **Reset:** the WBC drives the upper body to its default pose for up to 300
  control steps until the robot is stable. These steps do not count; their
  number is the `stabilize_steps` metric.
- **Step budget:** the task's `max_episode_steps` (800, 1000 or 1200; CloseDoor
  450) control steps at 50 Hz.
- **Success:** SIMPLE's `check_success` (task reward >= threshold) on any step;
  the episode ends there. The threshold is each task's own by default, which is
  what the upstream CLI uses when no `--success-criteria` is given.

Not reproduced: upstream's 50 trailing steps after a success (only for the
video; the result is taken before them) and its wall-clock pacing. The driver
gives the WBC simulated time (`ticks * 0.02 s`) instead of `time.monotonic()`,
so the interpolation sees exactly one control period per step and nothing
sleeps. SIMPLE has no fall check, and neither does hiBench.

## Interface

A step is an `Action` with `parts`:

| | |
|---|---|
| `parts["upper"]` | `POSITION`: 31 joint positions (rad): waist (yaw, roll, pitch), left arm, right arm, left hand, right hand |
| `parts["base"]` | `BASE_VELOCITY`: `[vx, vy, wz]`, body-frame m/s. The WBC does not take a yaw rate (it turns toward `target_yaw`), so `wz` is not used |
| `extra` (required) | `base_height` (m, 0.74 standing); `target_yaw` (rad, world frame of `Observation.base_orientation`); `turning` (SIMPLE's flag: with `abs(turning) >= 0.1` the WBC turns toward `target_yaw`) |
| Helpers | `make_action` builds one; `psi0_to_action` converts a Psi0 36-D action and `action_to_psi0` goes back |
| Hold | A plain 43-joint `POSITION` action means "hold this pose standing": the base stands still at its current heading and last base height. The `idle` policy sends that |
| `joint_pos` | SIMPLE's `joint_qpos`, 43 joints; base pose and velocities from the free joint; `extra["base_height_command"]` the last commanded base height |
| Images | `head_stereo_left` / `head_stereo_right`, 640x360 RGB |
| Control | 50 Hz (4 MuJoCo steps of 5 ms) |

## Options

`hibench run simple -o key=value`:

| Option | Default | Meaning |
|---|---|---|
| `level` | `dr-level-0` | `dr-level-0`, `dr-level-1`, `dr-level-2` or `dr-level-hard` |
| `success` | `task` | The task's own threshold, or a number for every task, as upstream's `--success-criteria` |
| `trials` | 10 | Episodes per task, all of the level's eval data |
| `max_steps` | each task's | Overrides every task's budget |
| `isaac_render` | `on-query` | `on-query` renders Isaac only when the policy reads an observation (as the launch script); `always` renders every step. Both give the policy the same images |
| `sim_mode` | `mujoco_isaac` | `mujoco_isaac` (published) or `mujoco` (MuJoCo images, not the published setup) |
| `data_dir` | `<SIMPLE>/data/SIMPLE-eval` | Eval data root. Missing metadata is downloaded (a few hundred KB) |

## Environment

SIMPLE has no extra: it runs from SIMPLE's own uv environment (Isaac Sim 4.5,
MuJoCo 3.3, Python 3.10), and hiBench and hiRobot run inside it.

1. Clone SIMPLE with its submodules and follow its README's uv setup
   (`uv sync --all-groups --index-strategy unsafe-best-match`).
2. Install cuRobo with SIMPLE's `scripts/install_curobo.sh`: SIMPLE's G1 robot
   imports it in every sim mode. Set `TORCH_CUDA_ARCH_LIST` for your GPU.
3. Put hiBench and hiRobot on the environment's path, for example through
   `PYTHONPATH=<hiBench>/src:<hiRobot>/src`.

SIMPLE downloads scene and robot assets on first use; on a slow link, fetch them
before the first run. Isaac Sim starts once per process and closing it ends the
process, so the driver leaves that to interpreter exit: run one task per process
(`--tasks N`).

## Smoke run

From the SIMPLE checkout:

```bash
PYTHONPATH=/path/to/hiBench/src:/path/to/hiRobot/src MUJOCO_GL=egl OMNI_KIT_ACCEPT_EULA=YES \
  .venv/bin/python -m hibench.cli run simple --policy idle --tasks 0 --trials 2 --max-steps 20
```

## Status

- Tests against a fake env (`tests/test_simple.py`).
- The `idle` smoke run has passed in the real simulator (task 0, 2 trials of 20
  steps, `stabilize_steps` 125, about 40 s per process including 11 s of Isaac
  start-up, on an RTX 4090).
- No model baseline yet.
