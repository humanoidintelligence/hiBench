# Meta-World MT50

English | [简体中文](./metaworld.zh-CN.md)

Benchmark: `metaworld`. [Meta-World](https://github.com/Farama-Foundation/Metaworld)
MT50: a Sawyer arm with a mocap end-effector, 50 tabletop tasks with language
instructions (Meta-World 3.1, mujoco 3.3).

## Protocol

The protocol follows starVLA's MT50 eval client
(`examples/simBenchmarks/MetaWorld/eval_files/eval_metaworld.py`), the setup VLA
papers report Meta-World by difficulty bucket with. Evo-1
(`MetaWorld_evaluation/mt50_evo1_client_prompt.py`) and FabriVLA
(arXiv 2607.08575) use the same seed, budget and episode count.

- **Tasks:** the 50 MT50 tasks in Meta-World's MT50 order, tagged with the
  difficulty bucket of Seo et al. 2022 (28 easy, 11 medium, 6 hard, 5 very hard).
  Instructions are starVLA's.
- **Trials:** 10 per task. Trial `k` gets the goal starVLA's episode `k` gets
  under seed 4042: the driver replays goal draw `k + 1` of
  `np.random.default_rng(4042)`, as `make_vec("Meta-World/MT50", seed=4042)`
  draws it, so episode `k` matches whatever ran before.
- **Reset:** 1 zero action after each reset, as starVLA sends one for
  stabilization. It is not an episode step.
- **Step budget:** 400. Meta-World's own truncation is at 500.
- **End:** an episode ends as soon as Meta-World reports success.

The papers' headline number is the mean of the four bucket success rates. The
summary groups by `bucket`; `groups()["bucket"]` gives each bucket's pooled
rate, as starVLA computes it.

## Interface

| | |
|---|---|
| Action | `CARTESIAN_DELTA`: `ee_targets["hand"]` = `[dx, dy, dz]` (or 6 values with zero rotation; the hand cannot rotate) in Meta-World's units, `[-1, 1]` per axis, 1 = 1 cm of mocap motion per step; values outside are clipped. `gripper["hand"]` gives the fourth action entry |
| Gripper | `openness` (default): hiRobot's `[0, 1]` (0 closed), sent as `1 - 2g`. `raw`: Meta-World's own `[-1, 1]` (+1 closes), passed through |
| `joint_pos` | The 7 Sawyer arm joints (`right_j0` .. `right_j6`) |
| Other state | `ee_poses["hand"]` as `[x, y, z, qx, qy, qz, qw]`; `gripper["hand"]` the finger distance (0 closed, 1 open); `extra["state"]` the full 39-D Meta-World observation. LeRobot gives policies `state[:4]`, Evo-1 `state[:8]` |
| Images | `corner2`, 480x480, rotated 180 degrees as starVLA and LeRobot feed it. starVLA's center crop and resize to 224 are model-side and belong to the policy |
| `hold()` / `idle_step()` | `hold()` sends nothing; `idle_step()` steps once with a zero delta and the last gripper command |
| `now()` | Simulated time since reset, 80 Hz control ticks |

## Options

`hibench run metaworld -o key=value`:

| Option | Default | Meaning |
|---|---|---|
| `trials` | 10 | Episodes per task |
| `max_steps` | 400 | Step budget |
| `bucket` | all | Keep one difficulty bucket: `easy`, `medium`, `hard`, `very_hard`. Task ids stay the MT50 indices |
| `gripper` | `openness` | `openness` or `raw`, see above |
| `camera` | `corner2` | Camera rendered into `images` |
| `camera_pos` | none | Move the camera first, e.g. `[0.75,0.075,0.7]`, LeRobot's moved `corner2` |
| `resolution` | 480 | Render size |
| `goal_seed` | 4042 | Seed of the MT50 goal set and of the goal draws |
| `settle_steps` | 1 | Zero actions after reset |

## Environment

Its own environment, verified with Python 3.11. `hibench install metaworld`
builds it (see [Install a suite](README.md#install-a-suite)). By hand:

```bash
pip install -e '.[metaworld]'     # metaworld 3.1.1, mujoco 3.3.0, gymnasium 1.4.0
```

Run with `MUJOCO_GL=egl` on a headless GPU machine.

## Smoke run

```bash
MUJOCO_GL=egl hibench run metaworld --policy idle --trials 1 --tasks 0 -o max_steps=20
```

## Status

- Tests against a fake env (`tests/test_metaworld.py`); one real-sim smoke test
  skips when Meta-World is not installed.
- The `idle` smoke run has passed in the real simulator. Meta-World's own
  scripted expert policies, driven through the driver, solved 20 of 20 episodes
  over 4 tasks.
- No model baseline yet.
