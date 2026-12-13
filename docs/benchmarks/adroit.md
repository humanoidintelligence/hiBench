# Adroit

English | [简体中文](./adroit.zh-CN.md)

Benchmark: `adroit`. The Adroit dexterous-hand tasks (pen, door, hammer;
relocate optional) in Gymnasium-Robotics' `AdroitHand*-v1` (gymnasium-robotics
1.4.2), the MuJoCo port of the mj_envs / D4RL hand manipulation suite
(Rajeswaran et al., RSS 2018).

## Protocol

Two protocols, chosen with `-o protocol=...`. The choice is recorded in the
options, so results of the two never merge.

| | `dp3` (default) | `d4rl` |
|---|---|---|
| Source | DP3 (Ze et al., RSS 2024), `diffusion_policy_3d/env_runner/adroit_runner.py` and its mj_envs fork | D4RL / DAPG, `d4rl/hand_manipulation_suite`, `hand_dapg/dapg/examples/dapg.txt` |
| Tasks | pen, door, hammer (relocate optional) | the same |
| Episodes per task | 20 | 25 |
| Env steps per action | 2 (stops early when the episode ends) | 1 |
| Budget, in actions | pen 50, others 100 (mj_envs' TimeLimit: 100 / 200 env steps) | pen 100, others 200 |
| Success | `goal_achieved` at the episode's last env step | `goal_achieved` held on more than 20 (pen) or 25 (others) steps |
| pen goal | orientation only | distance and orientation (Gymnasium's) |
| door goal | opened past 1.4 rad | Gymnasium's threshold |
| Cameras | DP3's `top` for door / hammer and its `vil_camera` position for pen, 84x84 with depth | Gymnasium's `vil_camera` |

In `dp3`, a dropped pen ends the episode, as mj_envs' `pen_v0` does. DP3 does
not seed each episode (one env, reset 20 times); here trial `k` resets with seed
`k`, so scores compare with DP3's only statistically, not episode by episode.

The verdict comes from the driver's `episode_success()`, not the latched
success: both references run every episode to the end, so the episode does not
stop on success. The `goal_steps` metric counts env steps with the goal met
(DP3's `mean_n_goal_achieved`).

## Interface

| | |
|---|---|
| Embodiment | The Adroit (Shadow-style) hand, 24 wrist and finger joints, on an arm with 0 (pen), 2 (hammer), 4 (door) or 6 (relocate) DoF |
| Action | `POSITION`: absolute joint targets in radians (metres for the arm slides), in actuator order (`qpos[:nu]`). The driver maps a target `q` to the env's normalized action `(q - act_mean) / act_rng`, clipped to `[-1, 1]`. No gripper: the fingers are joints |
| `joint_pos` / `joint_vel` | The actuated joints. DP3's 24-D `agent_pos` is `joint_pos[n_arm:]` |
| `extra` | `state` (Gymnasium's state vector, what D4RL / DAPG policies read), full `qpos` / `qvel`, `act_mean` / `act_rng` (for a model that emits normalized actions), `goal_achieved`, `n_goal_achieved` |
| Images | Each declared camera, plus `depth` in metres, rows top to bottom. `camera_info` gives the intrinsics and pose a point cloud needs; DP3's crop and transform are model-side |
| `now()` | Simulated seconds since reset (`frame_skip` 5 x 2 ms per env step) |

## Options

`hibench run adroit -o key=value`:

| Option | Default | Meaning |
|---|---|---|
| `protocol` | `dp3` | `dp3` or `d4rl` |
| `task_names` | pen, door, hammer | A list of task names; `relocate` too |
| `trials` | the protocol's | Episodes per task |
| `max_steps` | the protocol's | Budget, in actions |
| `cameras` | the protocol's | List of cameras; `[]` for none |
| `resolution` | 84 | Render size |
| `depth` | true | Render depth too |

## Environment

`hibench setup adroit` builds this environment, fetches its assets and runs a
short `idle` episode; see [Install a suite](README.md#install-a-suite). The rest
of this section is the setup by hand.

Its own environment, verified with Python 3.11:

```bash
pip install -e '.[adroit]'     # gymnasium-robotics 1.4.2, gymnasium 1.4.0, mujoco 4.0.1
```

The driver sets `MUJOCO_GL=egl` in `connect` by default. Gymnasium-Robotics
prints a warning that the v1 dense reward changed in 1.2.1; it affects only the
reward, which hiBench does not score.

## Smoke run

```bash
MUJOCO_GL=egl hibench run adroit --policy idle --trials 1 --tasks 0 -o max_steps=20
```

## Status

- Tests against a fake env (`tests/test_adroit.py`); real-sim tests (smoke run,
  joint table against the model) skip when gymnasium-robotics is not installed.
- The `idle` smoke run has passed in the real simulator (3 tasks, 2 trials each,
  all `ended=max_steps`, about 0.3 s per episode). The budgets were measured
  against mj_envs' TimeLimit.
- No model baseline yet.
