# vla-evaluation-harness suites

English | [简体中文](./vla_eval.zh-CN.md)

Benchmark: `vla_eval`. A bridge that runs the simulators of
[vla-evaluation-harness](https://github.com/allenai/vla-evaluation-harness)
(AllenAI, Apache-2.0, pinned at `b04a26b`) as hiRobot drivers. It covers arm
suites hiBench has no native driver for (SimplerEnv, LIBERO-Mem,
the original arm RoboCasa, CALVIN),
plus vla-eval's own LIBERO, LIBERO-plus and LIBERO-Pro, to compare episode by episode
with the native [`libero`](libero.md), [`libero_plus`](libero_plus.md) and
[`libero_pro`](libero_pro.md) benchmarks.

vla-eval wraps each simulator in a `StepBenchmark` (`reset(task)`,
`step(action)`, `make_obs`, `check_done`, `get_step_result`), and its
orchestrator asks a model server for every action. The bridge calls the same
sync methods from the policy's thread instead. So vla-eval's environment
handling (settle steps, image flips, gripper conversion, success) is unchanged,
and hiBench's Evaluator keeps the verdict. vla-eval is imported, not copied.

## Protocol

Each suite is a profile with the defaults of its vla-eval reference config
(`configs/benchmarks/<x>/*.yaml`):

| `suite` | Simulator | Trials | Control | Step budget | Reference config |
|---|---|---|---|---|---|
| `simpler_widowx` (default) | SimplerEnv, WidowX visual matching | 24 | 5 Hz | the env's own | `simpler/widowx_vm.yaml` |
| `simpler_google_robot` | SimplerEnv, Google Robot visual matching | 24 | 3 Hz | the env's own | `simpler/google_robot_vm.yaml` |
| `libero` | LIBERO | 50 | 20 Hz | per split, as in [`libero`](libero.md) | `libero/all.yaml` |
| `libero_plus` | LIBERO-plus | 1 | 20 Hz | per split | `libero_plus/all.yaml` |
| `libero_pro` | LIBERO-Pro | 50 | 20 Hz | per split | `libero_pro/eval.yaml` |
| `libero_mem` | LIBERO-Mem | 50 | 20 Hz | 1000 | `libero_mem/eval.yaml` |
| `robocasa` | RoboCasa v0.2, PandaOmron, 24 atomic tasks | 50 | 20 Hz | the task's registry horizon, 300-1000 | `robocasa/eval.yaml` |
| `calvin` | CALVIN ABC→D (PyBullet, Franka) | 1 per chain, 1000 chains | 30 Hz | 360 per subtask, 1800 per chain | `calvin/eval.yaml` |

- **Trials:** trial `k` is vla-eval's `episode_idx = k` (the LIBERO init state,
  the SimplerEnv `obj_init_options.episode_id`, the RoboCasa scene seed).
- **Seeding:** for the LIBERO family the env is reseeded with seed 7 before every
  reset, so an episode does not depend on the ones run before it. vla-eval seeds
  once per task. For `robocasa` the bridge sets `seed: 0` where `eval.yaml`
  leaves it `null` (unseeded): vla-eval then draws episode `k`'s kitchen,
  objects and placements from `seed + k`.
- **Success:** vla-eval's `get_step_result()["success"]` on the step where
  `check_done` first holds. A budget cut before that step fails. Reporting
  success only at that step keeps SimplerEnv's `truncation` mode (success is the
  env's `terminated` on the last step) intact under the evaluator, which latches
  any success it sees.

The summary groups by `suite`.

### RoboCasa

`robocasa` is the original RoboCasa release (v0.2 on robosuite v1.5.0), the
PandaOmron mobile manipulator in the five evaluation kitchens, with held-out
object instances (`obj_instance_split: B`). The 24 atomic tasks are robocasa's
single-stage tasks minus `NavigateKitchen`, one hiBench task each. vla-eval
pads the 7-D arm action with zeros for the torso and base, so the robot never
drives. RoboCasa never reports termination: an episode runs to its registry
horizon or to the first step `env._check_success()` holds. The instruction is
the episode's `ep_meta["lang"]` (e.g. "pick the apple from the counter and
place it in the cabinet"). It differs from [`robocasa`](robocasa.md), the
GR-1 humanoid tasks of RoboCasa's GR00T fork, and from [`robocasa365`](robocasa365.md), the v1
successor (365 tasks, 12-D mobile actions).

### CALVIN

CALVIN (Mees et al., RA-L 2022, [mees/calvin](https://github.com/mees/calvin)
at `fa03f01`) scores long-horizon chains: each of its 1000 evaluation chains
is 5 of its 34 subtasks in a row from one initial scene. Models train on scenes
A, B and C and are tested on scene D (`split=abc_d`, the only split; the run spec
records it).

- **Tasks:** one task per chain, `seq_0000` to `seq_0999`, one trial each. The
  chains are CALVIN's `get_sequences(1000)` (numpy seed 0), in the same order
  as CALVIN's `evaluate_policy.py` and vla-eval.
- **Episode:** one chain. The policy gets the first subtask's instruction
  (CALVIN's validation annotation). When a subtask is done, the next
  observation carries the next instruction and `extra["episode_restart"] = True`,
  where CALVIN's eval calls `model.reset()`. A failed subtask ends the chain.
- **Budget:** 360 steps per subtask (CALVIN `evaluate_policy.py:38`),
  enforced by vla-eval; the evaluator's `max_steps` is the chain's 5 × 360.
- **Success:** all 5 subtasks.
- **Metrics:** `completed_subtasks` (0 to 5; its mean is CALVIN's average
  length), `avg_len` (the same value under CALVIN's name), and `success_at_1` to
  `success_at_5` (1 if at least `k` subtasks were done; their means are CALVIN's
  success rates at chain positions 1 to 5). A budget cut keeps the subtasks done
  before it.

Differences from CALVIN's own eval, all from vla-eval:

- CALVIN's models (HULC and others) send normalised relative actions that the
  env scales by 2 cm and 0.05 rad. vla-eval instead keeps an absolute target,
  `[x, y, z, roll, pitch, yaw]` in metres and Euler XYZ radians, adds each action
  to it, and resets it to the measured pose at each new subtask.
- The 84x84 gripper camera is resized to 200x200 by vla-eval's transforms.

## Interface

| | |
|---|---|
| Action | `CARTESIAN_DELTA`: `ee_targets["eef"]` is the 6-D delta `[dx, dy, dz, rx, ry, rz]` and `gripper["eef"]` hiRobot's opening in `[0, 1]` (0 closed, 1 open). The driver builds vla-eval's 7-D action from them |
| Gripper | SimplerEnv takes the opening as it is; the LIBERO family and RoboCasa get `1 - 2g` (`-1` open), as the native `libero` driver; CALVIN gets `2g - 1` (`+1` open), binarised at 0. `-o gripper=raw` passes the value through, for policies that emit the benchmark's own convention |
| Observation | vla-eval's `images` become `Observation.images` (same camera names), `task_description` becomes `instruction`, every other key (`states`, `controller_states`, `base_pose`, `tcp_pose`) goes to `extra` under its vla-eval name |
| Images | SimplerEnv: `primary`, 640x480 (WidowX) or 640x512 (Google Robot). LIBERO family: `agentview` and `wrist`, 256x256. RoboCasa: `robot0_agentview_left` and `robot0_eye_in_hand`, 128x128 (`camera_names`, `camera_size` in `params`). CALVIN: `rgb_static` and `rgb_gripper`, 200x200, plus the 8-D `states` (pose, Euler angles, gripper width and command) |
| Rotation | The convention vla-eval declares for each suite: axis-angle for the LIBERO family, Euler XYZ for SimplerEnv, RoboCasa and CALVIN. In CALVIN the delta is added to the last commanded target |
| `hold()` / `idle_step()` | `hold()` sends nothing (the controllers take deltas). `idle_step()` steps with a zero delta and the last gripper command (SimplerEnv's sticky gripper gets 0.5, its "no change") |
| `now()` | Steps x vla-eval's `step_dt` since reset |

## Options

`hibench run vla_eval -o key=value`:

| Option | Default | Meaning |
|---|---|---|
| `suite` | `simpler_widowx` | A profile from the table above |
| `split` | the profile's | For the LIBERO family, vla-eval's `suite` param (`libero_10`, `libero_spatial_swap`, ...). For CALVIN, `abc_d` only |
| `trials`, `max_steps` | the profile's | Override the reference eval's |
| `gripper` | `openness` | `openness` or `raw` |
| `render` | `gpu` | vla-eval render backend, `gpu` or `cpu` |
| `params` | none | A JSON object merged into the vla-eval benchmark's constructor params, e.g. `-o 'params={"success_mode": "early_stop"}'` |

The keys a model server would send vla-eval as `observation_params`
(SimplerEnv's `success_mode`, `max_episode_steps`, `gripper_mode`, `send_state`;
RoboCasa's `camera_names`, `camera_size`)
go in `params`: in hiBench the run config, not the policy, fixes the protocol.
For CALVIN, `dataset_path` (the validation config, below) comes from
`params` or else from `$CALVIN_DATASET_PATH`, so the machine path stays out of
the run spec.

## Environment

Its own environment with the simulator of the suite installed too. For
SimplerEnv, following vla-eval's `docker/Dockerfile.simpler` (Python 3.11):

1. Clone [ManiSkill2_real2sim](https://github.com/simpler-env/ManiSkill2_real2sim)
   at `ef7a4d4f` and [SimplerEnv](https://github.com/simpler-env/SimplerEnv) at
   `4ab7178e`; `pip install -e` both (with `setuptools<70` and
   `scikit-build-core<0.10`).
2. Install vla-eval at `b04a26b`
   (`pip install 'vla-eval @ git+https://github.com/allenai/vla-evaluation-harness.git@b04a26b064cfb18d0fb751be5a9b5be5ed361184'`),
   then hiRobot and `pip install -e '.[vla_eval]'` (numpy 1.24.4). The extra does
   not install vla-eval. vla-eval derives its version from git tags; for a shallow
   clone, set `SETUPTOOLS_SCM_PRETEND_VERSION`.
3. Point `MS2_REAL2SIM_ASSET_DIR` at `ManiSkill2_real2sim/data`, where the
   SimplerEnv scenes live.

For the LIBERO family, use an environment set up as for [`libero`](libero.md),
plus vla-eval.

For `robocasa`, following `docker/Dockerfile.robocasa` (Python 3.11):
[robosuite](https://github.com/ARISE-Initiative/robosuite) `v1.5.0` and
[robocasa](https://github.com/robocasa/robocasa) `v0.2` (`pip install -e` both,
with mujoco 3.2.6 and numba 0.57.1 pinned throughout), vla-eval, hiRobot and
hiBench, then numpy 1.23.3 last (robocasa asserts it; vla-eval asks for
`>=1.24`). One task needs the textures, fixtures and objaverse objects of
robocasa's asset registry (3.1 GB of archives, 7.5 GB unpacked); robocasa's
`download_kitchen_assets.py` also fetches the generative textures nobody here
uses, so fetching only what the registry lists for this task saves the rest.

For CALVIN, following vla-eval's `docker/Dockerfile.calvin` (Python 3.11):

1. Clone [CALVIN](https://github.com/mees/calvin) at `fa03f01` with its
   submodules. As in the Dockerfile, replace `pyhash` with `fnvhash` in
   `calvin_models/calvin_agent/evaluation/utils.py` and
   `calvin_agent/datasets/base_dataset.py` (pyhash does not build on 3.11), and
   catch any exception, not only `TypeError`, on disconnect in
   `calvin_env/envs/play_table_env.py`.
2. Install CPU torch 2.1.0 and torchvision 0.16.0, numpy 1.24.4,
   `pip install -e calvin_env`, `pip install --no-deps -e calvin_models`, and
   the eval-path dependencies the Dockerfile lists (hydra-core 1.3.2,
   pytorch-lightning 1.8.6, fnvhash and others).
3. Install vla-eval, hiRobot and `pip install -e '.[vla_eval]'`.
4. Copy vla-eval's `docker/calvin_validation_data/` (36 KB: the scene D env config
   and normalisation statistics) to a directory and point
   `CALVIN_DATASET_PATH` at it. The eval needs no CALVIN dataset download: the
   scene URDFs ship in `calvin_env/data`.

Rendering: PyBullet's EGL plugin renders on an NVIDIA GPU
(`CUDA_VISIBLE_DEVICES` picks it; CALVIN maps it to the EGL device).
`-o render=cpu` uses PyBullet's TinyRenderer instead, for machines without a
GPU. Its frames are close to but not the same as EGL's, and it is about 8x
slower.

## Smoke run

```bash
hibench run vla_eval -o suite=simpler_widowx --policy idle --trials 1 --tasks 0
hibench run vla_eval -o suite=calvin --policy idle --tasks 0 --max-steps 20
```

## Status

- Tests against a fake `StepBenchmark` (`tests/test_vla_eval.py`); the real
  SimplerEnv and CALVIN smoke tests skip when their simulator is not installed.
- `libero` (libero_spatial, task 0) has passed an `idle` smoke run in the real
  simulator, and so has `calvin` (chain 0, 20 steps, EGL). SimplerEnv has not
  been run yet.
- `robocasa` (PnPCounterToCab, episode 0) has passed an `idle` smoke run in the
  real simulator: `hibench run vla_eval -o suite=robocasa --policy idle --trials 1
  --tasks 0 -o max_steps=20`, 20 steps, no success.
- No model baseline yet.
