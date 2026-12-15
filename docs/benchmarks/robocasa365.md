# RoboCasa365

English | [简体中文](./robocasa365.zh-CN.md)

Benchmark: `robocasa365`. The 50 `target50` tasks of
[RoboCasa365](https://github.com/robocasa/robocasa) (the v1 successor to RoboCasa
v0.2): one Franka Panda on an Omron mobile base (`PandaOmron`) in procedurally
generated kitchens (robosuite 1.5), at 20 Hz.

## Protocol

The protocol follows RoboCasa365's own eval, the `openpi` fork's
[`examples/robocasa/main.py`](https://github.com/robocasa-benchmark/openpi/blob/main/examples/robocasa/main.py), which builds the
env with `gym.make("robocasa/<Task>", split=...)`.

- **Tasks:** the 50 `target50` tasks (`robocasa`'s `TARGET_TASKS`), one hiBench
  task each, ordered `atomic_seen` (18), `composite_seen` (16),
  `composite_unseen` (16). The summary groups them by `split`.
- **Split:** `pretrain` (the eval's default): held-out-free kitchen layouts and
  object instances.
- **Trials:** 50 per task. Trial `k` uses seed `k` (see Seeding).
- **Step budget:** the task's registry horizon (`get_task_horizon`, 450 to 4350
  control steps at 20 Hz). The env never terminates on its own (`ignore_done`),
  so an episode runs to the horizon or to the first step the env reports success.
- **End:** an episode ends as soon as the env reports success
  (`env._check_success()`).
- **Metric:** success alone (RoboCasa365 reports per-split success rates and
  their mean). The `sim_fault` metric is 1 when the simulator went unstable.
- **Sim faults:** if `env.step` raises (MuJoCo instability), the episode ends a
  failure, `sim_fault` is 1, and the next reset rebuilds the env.

## Interface

| | |
|---|---|
| Action | `CARTESIAN_DELTA`: `ee_targets["eef"]` holds the arm's 6-D delta pose `[dx, dy, dz, dax, day, daz]` (OSC_POSE deltas in the base frame); `gripper["eef"]` is openness in `[0, 1]` (0 closed, 1 open); `base_velocity` is `[vx, vy, wz]` (the Omron base twist); `extra["torso"]` is the torso-height command; `extra["control_mode"]` is robosuite's base/arm switch (>= 0.5 base). The last three default to 0 |
| `joint_pos` | The 16-D openpi state: `end_effector_position_relative`(3) + `rotation_relative`(4, xyzw) + `base_position`(3) + `base_rotation`(4, xyzw) + `gripper_qpos`(2), so it reaches a model unchanged. Also `extra["state"]` |
| `ee_poses["eef"]` | Arm pose in the base frame, pos + quat (xyzw) |
| `base_position` / `base_orientation` | Base pose in the env's world frame (quat xyzw) |
| Images | `agentview_left`, `agentview_right`, `wrist` (robot0_eye_in_hand), 256x256 RGB, no flip (the openpi loop rotates 180 deg model-side) |
| Instruction | As the env gives it (`annotation.human.task_description`); also `extra["lang"]` |
| `hold()` / `idle_step()` | Both step one tick with a zero arm delta, zero base twist and the last gripper command (the robot holds) |
| `now()` | Ticks since reset / 20 Hz |

## Seeding

Trial `k` builds the same scene however the run is ordered, split or resumed: the
driver builds a fresh env per episode with `gym.make(..., seed=k)`, because the
kitchen layout and object instances are drawn from robosuite's per-env generator
at construction, which `env.reset(seed=k)` alone does not re-fix.

This differs from the openpi eval, which seeds `np.random` once (`seed=7`) and
resets order-dependently; its scenes depend on run order, so split or resumed
runs do not reproduce them.

## Options

`hibench run robocasa365 -o key=value`:

| Option | Default | Meaning |
|---|---|---|
| `task_names` | all 50 | Comma-separated task names to keep; `--tasks` selects by id as usual |
| `trials` | 50 | Episodes per task |
| `max_steps` | per-task horizon | One step budget for every task, overriding the registry horizon |
| `split` | `pretrain` | `pretrain`, `target` or `all` (robocasa's split kinds) |
| `gripper` | `openness` | `openness` (hiRobot `[0, 1]`) or `raw` (the env's own value) |
| `resolution` | 256 | Camera square size |

## Environment

Python 3.11, in its own environment. The pins of the `robocasa365` extra are
those of the tested environment:

- robosuite at `5ce6643f` (master, declares 1.5.2);
- robocasa at `e1e5355` (main, declares 1.0.1), installed `--no-deps` (its
  setup.py also pulls lerobot and tianshou, dataset tooling the envs never
  import), with its runtime deps listed in the extra;
- numpy 2.2.5, numba 0.61.2, scipy 1.15.3, mujoco 3.3.1, gymnasium.

`hibench install robocasa365` does all of this (see
[Install a suite](README.md#install-a-suite)):

- clones robosuite and robocasa into `$HIBENCH_HOME/src` and installs them
  editable;
- writes robocasa's private macros;
- downloads the kitchen assets: 11 GB of zips, 24 GB unpacked, into the robocasa
  checkout.

`hibench install robocasa365 --dry-run` lists the steps first.
`hibench fetch robocasa365` reruns only the download.

By hand: install robosuite at `5ce6643f` and robocasa at `e1e5355` from their
checkouts (`pip install -e`, robocasa with `--no-deps`), then hiRobot and
`pip install -e '.[robocasa365]'`. The extra pins only PyPI packages. The tasks also
need robocasa's kitchen assets (about 11 GB;
`python -m robocasa.scripts.download_kitchen_assets --type all`).

## Smoke run

```bash
MUJOCO_GL=egl hibench run robocasa365 --policy idle --trials 1 --tasks 6 -o max_steps=20
```

## Status

- Tests against a fake env (`tests/test_robocasa365.py`); one real-sim smoke test
  skips when robocasa is not installed.
- The `idle` smoke run has passed in the real simulator (OpenDrawer, 2 episodes
  of 3 steps; one episode about 1 s plus scene build).
- No model baseline yet.
