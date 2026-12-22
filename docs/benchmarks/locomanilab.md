# LocoManiLab

English | [简体中文](./locomanilab.zh-CN.md)

Benchmark: `locomanilab`. The 234 benchmark tasks of
[LocoManiLab](https://github.com/Gamma-Robot/LocoManiLab)
([paper](https://arxiv.org/abs/2610.30876), [site](https://locomanilab.github.io/)):
loco-manipulation for a Unitree G1 in robosuite scenes. The robot balances
itself: a frozen whole-body controller (WBC) runs inside the environment and
turns one command per control step into joint targets, while the fingers are
driven directly. The protocol follows LocoManiLab's own eval (`lab eval --task`,
the task table in `src/locomanilab/benchmark/tasks.yaml` and the client
`src/locomanilab/runtime/sim_client.py` at commit `306d62d`).

- [Protocol](#protocol)
- [Interface](#interface)
- [Options](#options)
- [Environment](#environment)
- [Status](#status)

## Protocol

- **Tasks:** 234, the benchmark table's entries: 102 atomic and 132 composite,
  each tagged `seen` (100), `unseen_task` (123) or `unseen_scene` (11). Each task
  is one `(env, scene)` pair across 13 scenes; the summary groups by `type` and
  `split`.
- **Trials:** each task's own `episodes`, 20 for the seen tasks and 10 for the
  two held-out splits. Trial `k` is episode `k`; its reset jitter is drawn from
  `np.random.default_rng(jitter_seed + k)` with `jitter_seed = 0`, so a scene is
  fixed and perturbed the way data collection did.
- **Reset:** `env.reset()` with the scene pinned (`scene_ids=<scene>`,
  `fixed_scene_seed=0`), then the client's jitter moves the robot within 0.05 m
  and objects within 0.02 m. The per-`(env, scene)` overrides of
  `sim_task_overrides.yaml` are applied to the task class first, so seeded
  initial states match the published ones.
- **Step budget:** the task's own `max_steps` (300 to 5922 control steps), sized
  for the WBC's settling window plus the trajectory.
- **Success:** the env's `_check_success()` after each 50 Hz control step,
  latched; the episode ends at the first success, as upstream.
- **Metric `genuine`:** 1 when a success took at least the task's
  `genuine_min_steps` steps (38 to 873), the way upstream separates genuine
  successes from ones that spawned already in the goal state (higher is better).

An error from the simulator ends the episode as a failure and the next reset
rebuilds the env, as the client counts an error episode as a failure.

## Interface

A step is one WBC command, fixed by the `wbc` option because the training data
was recorded in that controller's command space. Each is an `Action`; the driver
maps it to the dict upstream's `G1BridgeComposite.set_vla_action` takes. A
missing, extra or misshapen field raises `ValueError`.

| | |
|---|---|
| `sonic` (default) | `MOTION_LATENT`: `latent` = SONIC's 64-D motion token, decoded by the SONIC decoder (the encoder is skipped). Tokens past `|1.25|` are outside the training range |
| `heft` | `MOTION_CLIP` with a one-frame joint-space `MotionClip`: `joint_names` = the 29 body joints, `joint_pos` `(1, 29)` rad, `root_pos` `(1, 3)` m, `root_quat` `(1, 4)` `[x, y, z, w]`, the reference root in the episode's own frame (first frame is the origin, yaw 0) |
| `amo` | `parts["base"]` `BASE_VELOCITY` = `[vx, vy, wz]` (torso frame, m/s and rad/s); `parts["upper"]` `POSITION` = 14 arm targets (rad); optional `extra` `target_yaw` (rad, relative to the start heading), `rpy` (3, torso command) and `height` (m), each falling back to the controller default |
| `amo`, plain | For a client that knows no parts (both modes are in `action_modes`, with `action_mode_info` notes). A plain `BASE_VELOCITY` action: the arms keep their last commanded targets (before any, where they were at reset), the hands keep theirs. A plain `POSITION` action over the 43 `joint_pos` joints: the 14 arm and 14 hand values are sent with base velocity 0; the 15 leg and waist values are ignored (the WBC owns them). Recorded commands stay within `|vx| <= 0.6`, `|vy| <= 0.5`, `|wz| <= 0.5`; larger ones pass unclipped |
| Fingers | 14 position targets (rad), left 7 then right 7 in Dex3 order, named in `Action.joint_names` (`direct_joints`); under `amo` they go in `parts["hands"]`. An action without them keeps the hands open, as upstream |
| Helpers | `to_wbc_action` turns an Action into the command dict, `from_wbc_action` goes back; `compose_amo` builds the parts form of a plain amo action |
| Hold | `hold()` clears the command (`set_vla_action(None)`), handing the robot back to the WBC's own standing behaviour; `idle_step` steps once under the held command |
| `joint_pos` | The 43-DoF canonical state (`observation.state`): legs, waist, left arm, left fingers, right arm, right fingers. `joint_vel` is not given |
| `base_position`, `base_orientation` | `robot0_base_pos`; `robot0_base_quat` (robosuite xyzw == hiRobot order) |
| `extra` (observation) | `state` (the WBC's full `observation.state` vector when its layout is not the 43 joints, i.e. `amo`); `torso_rpy`, `torso_height` |
| Images | `ego_view`, the head camera flipped upright, 320x240 RGB (no third-person camera) |
| Instruction | The task sentence from LocoManiLab's task table |
| Control | 50 Hz; the WBC reads the held command each step, so the policy drives from tick 0 (the bridge has no settling window under a policy) |

## Options

`hibench run locomanilab -o key=value`:

| Option | Default | Meaning |
|---|---|---|
| `wbc` | `sonic` | Whole-body controller: `sonic` (`motion_token`), `heft` (`ref_qpos`) or `amo` (`velocity_cmd`); picks the `interface` and the datasets' command space |
| `trials` | each task's | Episodes per task (overrides every task's `episodes`) |
| `max_steps` | each task's | One step budget for every task |
| `root` | `$LOCOMANILAB_ROOT` | The LocoManiLab checkout |
| `inference_backend` | GPU when available | The WBC's onnxruntime backend (`onnx-gpu` / `onnx-cpu`) |

## Environment

LocoManiLab is not on PyPI, so it has no extra. Build its own environment with
Python 3.11:

```bash
git clone https://github.com/Gamma-Robot/LocoManiLab.git
git -C LocoManiLab checkout 306d62d
GIT_LFS_SKIP_SMUDGE=1 git -C LocoManiLab submodule update --init \
  external/humanoid_benchmark external/g1_backend
cd LocoManiLab
pip install mujoco==3.3.1 numpy==2.2.5   # before robosuite, which would pull MuJoCo 4.x
pip install -e external/humanoid_benchmark/robosuite_src -e external/humanoid_benchmark
pip install -e external/g1_backend --no-deps --no-build-isolation --ignore-requires-python
pip install pyzmq==27.1.0 msgpack==1.2.1 msgpack-numpy==0.4.8 onnx==1.17.0 \
  tyro==1.0.15 sshkeyboard==2.3.1 tensordict==0.9.1 'pyarrow>=10' 'zstandard>=0.21'
pip install --no-deps \
  'any4hdmi @ git+https://github.com/EGalahad/any4hdmi.git@5d0ae19' \
  'mjhub @ git+https://github.com/EGalahad/mjhub.git@f118fae'
python -m robocasa.scripts.setup_macros
pip install <hiRobot>                    # see the Quick start in the README
pip install --no-deps -e <hiBench checkout>
```

`external/humanoid_benchmark` is a RoboCasa365 / robosuite fork on MuJoCo 3.3.1
and `external/g1_backend` holds the G1 whole-body controllers. Pinning
`mujoco==3.3.1` first matters: robosuite would otherwise pull MuJoCo 4.x and
leave plugin libraries that break `import mujoco`.

Then fetch the controller weights and the scene assets of the tasks you want,
each from its original host (MolmoSpaces, RoboCasa, NVIDIA PhysicalAI Kitchen
MJCF):

```bash
python external/humanoid_benchmark/robocasa/scripts/download_g1_checkpoints.py \
  --family sonic_v1_1 --dest external/g1_backend/checkpoints -y
python scripts/hf/download.py assets \
  --assets-dir external/humanoid_benchmark/robocasa/models/assets \
  --task HolodeckApproachDesk_scene117        # or --preset all, ~3.4 GB
```

Render headless with `MUJOCO_GL=egl`.

`hibench setup locomanilab --check --name <env>` checks this environment: the imports, and
that `$LOCOMANILAB_ROOT` points at the checkout with the SONIC `v1_1` weights and the AMO
weights (`amo-weights`, for `-o wbc=amo`; fetched with `download_g1_checkpoints.py --family amo`,
18.6 MiB). It does not build anything.

## Smoke run

```bash
LOCOMANILAB_ROOT=/path/to/LocoManiLab MUJOCO_GL=egl \
  hibench run locomanilab --policy idle --tasks 0 -o trials=1 -o max_steps=20
```

Task 0 (`HolodeckApproachDesk_scene117`, "walk to the desk") needs the SONIC
`v1_1` weights and that scene's assets, both fetched by the two commands above.

## Status

- Tests against a fake client (`tests/test_locomanilab.py`): the action
  round-trips for the three WBCs, the task table, and the full driver lifecycle;
  a real-sim test runs when LocoManiLab is installed.
- The gallery tile `assets/benchmarks/locomanilab.jpg` is a real SONIC `v1_1`
  render of task 0's ego view, confirming the env builds, the controller loads
  and the driver resets and observes end to end on an RTX 4090.
- No model baseline yet. LocoManiLab's README notes that not every model
  integration in the upstream repo was re-verified, so no published numbers are
  reproduced here.
