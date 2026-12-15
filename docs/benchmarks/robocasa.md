# RoboCasa GR-1

English | [简体中文](./robocasa.zh-CN.md)

Benchmark: `robocasa`. The 24
[RoboCasa GR-1 tabletop](https://github.com/robocasa/robocasa-gr1-tabletop-tasks)
tasks: a Fourier GR-1 with arms, waist and hands (robosuite 1.5), at 20 Hz.

## Protocol

The protocol follows NVIDIA's GR00T RoboCasa eval, which the published GR00T
numbers come from (Isaac-GR00T `examples/RoboCasa/README.md`:
`--max_episode_steps 720 --n_episodes 50`; the loop is in
`gr00t/eval/simulation.py`).

- **Tasks:** the 24 `gr1_unified/*_GR1ArmsAndWaistFourierHands_Env` tasks, 6
  `pnp_close` and 18 `posttrain`. The summary groups them by `category`.
- **Trials:** 50 per task. Trial `k` uses env seed `k` (see `seed_mode`).
- **Step budget:** 720 env steps at 20 Hz (36 s). The env's own horizon (1000)
  is not used.
- **End:** an episode ends as soon as the env reports success (`reward > 0`).
- **Sim faults:** if `env.step` raises (MuJoCo instability, robosuite
  `SimulationError`), the episode ends as a failure, the `sim_fault` metric is 1,
  and the next reset rebuilds the env.

GR00T's eval runs 16-step action chunks and executes 8 of them per query. That
is the policy's business here, not the benchmark's.

## Interface

| | |
|---|---|
| Action | `POSITION`: `joint_target` holds 29 absolute joint positions in GR00T's group order: left arm 7, right arm 7, left hand 6, right hand 6, waist 3. The hands are joint targets too, so there is no `Action.gripper` |
| `joint_pos` | The same 29 joints in the same order, so the vector goes to a GR00T model unchanged |
| Images | `ego_view`, 256x256 RGB, GR00T's input; no flip |
| Instruction | As the env gives it, `"unlocked_waist: " + lang`; GR00T was trained with the prefix. `extra["lang"]` holds the bare sentence |
| `hold()` / `idle_step()` | `hold()` makes the measured pose the command `idle_step()` repeats; `idle_step()` steps one tick under the last command |
| `now()` | Ticks since reset / 20 Hz |

## Options

`hibench run robocasa -o key=value`:

| Option | Default | Meaning |
|---|---|---|
| `task_names` | all 24 | Comma-separated task names to keep; `--tasks` selects by id as usual |
| `trials` | 50 | Episodes per task |
| `max_steps` | 720 | Step budget |
| `seed_mode` | `trial` | `trial`: the trial seed alone fixes the scene. `groot`: the GR00T eval's seeding, see below |

By default trial `k` builds the same scene however the run is ordered, split or
resumed: the driver resets robosuite's own generator to `default_rng(k)` before
`env.reset`, because `env.reset(seed=k)` alone leaves the scene generator
running from construction. `-o seed_mode=groot` seeds the way the GR00T eval
does instead (once when the env is built). Use it only to compare with
published GR00T numbers: the scene of each episode then depends on run order,
so split or resumed runs do not reproduce it. The two modes never merge.

`GrootRoboCasaEnv.reset` also seeds the global `np.random`, so parallel workers
must be separate processes.

## Environment

`hibench setup robocasa` builds this environment, fetches its assets and runs a
short `idle` episode; see [Install a suite](README.md#install-a-suite). The rest
of this section is the setup by hand.

Python 3.10, in its own environment. The pins of the `robocasa` extra are those
of the tested environment:

- robocasa (robocasa-gr1-tabletop-tasks) at `4840e671`;
- robosuite at `a071383d` (not the v1.5.1 tag), with one local line in
  `robosuite/examples/third_party_controller/mink_controller.py`:
  `from mink.exceptions import TargetNotSet`
  ([robocasa-gr1-tabletop-tasks issue #2](https://github.com/robocasa/robocasa-gr1-tabletop-tasks/issues/2)).
  pip cannot apply it, so patch the checkout by hand;
- mujoco 3.2.6, numpy 1.26.4, gymnasium 1.0.0, mink 1.1.0, numba 0.58.1.

Install robocasa-gr1-tabletop-tasks by its README, check robosuite out at
`a071383d` and patch it, then install hiRobot and `pip install -e '.[robocasa]'`.
The extra pins only the PyPI packages above: robocasa and robosuite come from
their checkouts.
The tasks also need robocasa's assets
(`python robocasa/scripts/download_tabletop_assets.py -y`).

## Smoke run

```bash
MUJOCO_GL=egl hibench run robocasa --policy idle --trials 1 --tasks 0 -o max_steps=20
```

## Status

- Tests against a fake env (`tests/test_robocasa.py`); one real-sim smoke test
  skips when robocasa is not installed.
- The `idle` smoke run has passed in the real simulator (tasks 0, 1 and 21,
  20 steps, about 0.3 to 0.4 s per episode).
- No model baseline yet.
