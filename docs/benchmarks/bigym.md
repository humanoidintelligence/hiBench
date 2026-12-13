# BiGym 2.0

English | [简体中文](./bigym.zh-CN.md)

Benchmark: `bigym`. The 20 benchmark tasks of
[BiGym 2.0](https://github.com/swirl-uk/BiGym2) ([paper](https://arxiv.org/abs/2610.07594)):
household loco-manipulation for a Unitree G1 with Dex1 grippers, in MuJoCo. The
robot balances itself: BiGym's frozen GR00T-WBC lower body (legs and waist) runs
inside the environment and turns a base command into leg targets every control
step. The protocol follows BiGym 2.0's frozen evaluation protocol
(`bigym/loco/eval/protocol.py` and `eval/runner.py` at commit `db8c137`).

- [Protocol](#protocol)
- [Interface](#interface)
- [Options](#options)
- [Environment](#environment)
- [Published numbers](#published-numbers)
- [Status](#status)

## Protocol

- **Tasks:** 20, the `data_derived` entries of `bigym/loco/tasks.py`: the tasks
  with 60 published demonstrations each. BiGym registers 20 more, whose budgets
  are placeholders from the original BiGym; they are not part of the benchmark
  and not included. Each task runs in its official configuration
  (`bigym.loco.make(task)`). Six tasks were recorded before the torso-pitch
  command existed and have no pitch slot; the summary groups by `torso_pitch`.
- **Trials:** 100 per task. Trial `i` resets with seed `620000 + i`
  (`EVAL_SEED_BASE`). `dishwasher_close` resets to one fixed state whatever the
  seed, as upstream.
- **Reset:** BiGym settles the robot for 200 control steps under its hold
  action and restores the controller's canonical state, so an episode is a
  function of its seed alone. These steps do not count.
- **Step budget:** the task's `episode_length` / 10 control steps at 50 Hz, from
  700 (`reach_target_multi_modal`, `reach_target_dual`) to 8750 (`stack_blocks`).
- **Success:** BiGym's `is_success`: the task's success, held for 1 s, and the
  robot never fell. The task's success (or its failure condition) ends the
  episode; a fall does not, as upstream.
- **Metric `fell`:** 1 when the controller's fall latch tripped during the
  episode (lower is better).

The paper scores a learned policy as the mean over its last five checkpoints
and three training runs. That aggregation is done on the policy side; the suite
evaluates one checkpoint at a time.

## Interface

A step is an `Action` with `parts`, in physical units. The driver maps it to
BiGym's raw outer action and normalizes it to `[-1, 1]` with BiGym's own
`normalize_action` over the bounds of `wholebody_action_layout()`. A value past a
bound is held at the bound, as BiGym's agent tooling does.

| | |
|---|---|
| `parts["upper"]` | `POSITION`: `joint_target` = 14 arm joints in absolute radians (left arm, right arm; shoulder pitch / roll / yaw, elbow, wrist roll / pitch / yaw); `gripper` = `{"left", "right"}` openness (0 closed, 1 open). BiGym's gripper command is closure, so the driver sends `1 - g` |
| `parts["base"]` | `BASE_VELOCITY`: `[vx, vy, wz]`, body-frame m/s and rad/s, each within `[-1, 1]` |
| `extra` | `base_height` (m, `[0.4, 1.0]`, 0.74 standing), always; `torso_pitch` (rad, `[-0.2, 0.8]`, + leans forward) on the 14 tasks with the pitch slot, absent on the other six |
| Checks | A missing, extra or misshapen field raises `ValueError`; nothing is guessed |
| Helpers | `make_action` builds one, `bigym_command` checks and unpacks one |
| Hold | A plain 14-joint `POSITION` action means "hold these arm targets standing": zero base velocity, last height, pitch and grippers. The `idle` policy sends that, and `hold()` sends it with the current arm joints |
| `joint_pos`, `joint_vel` | The 14 arm joints; `gripper` = openness; `base_position` = pelvis `[x, y, z]` |
| `extra` (observation) | `low_dim_obs` (BiGym's raw 50- or 56-float vector, what the paper's learned policies get); `base_yaw`; `finger_pos` (4); `waist_pos` (3, pitch tasks only, where BiGym observes the waist); `base_height_command` and `torso_pitch_command` (last commanded) |
| Images | `head`, `right_wrist`, `left_wrist`, 84x84 RGB |
| Instruction | The task sentence from BiGym's `task_instructions.yaml` |
| Control | 50 Hz (10 physics steps of 2 ms; BiGym doubles them at a 1 ms compiled timestep to stay at 50 Hz) |

The coding-agent track of the paper (an LLM writes a frozen controller program
against BiGym's tool server) is not part of this suite.

## Options

`hibench run bigym -o key=value`:

| Option | Default | Meaning |
|---|---|---|
| `trials` | 100 | Episodes per task |
| `max_steps` | each task's | Overrides every task's budget |
| `resolution` | 84 | Camera side in pixels. Any other value is BiGym's `camera_shape` override, which BiGym counts as result-affecting; the paper's pi0.5 used 224x224 views |

## Environment

`hibench setup bigym` builds this environment, fetches its assets and runs a
short `idle` episode; see [Install a suite](README.md#install-a-suite). The rest
of this section is the setup by hand.

BiGym is not on PyPI, so it has no extra. Build its own environment with
Python 3.12 (what official results use):

```bash
git clone https://github.com/swirl-uk/BiGym2.git && git -C BiGym2 checkout db8c137
(cd BiGym2 && uv export --frozen --no-dev --no-hashes --no-emit-project \
  --format requirements-txt) > bigym-requirements.txt
pip install -r bigym-requirements.txt    # BiGym's uv.lock pins: MuJoCo 3.8.1, onnxruntime 1.28.0
pip install --no-deps -e BiGym2
pip install <hiRobot>                    # see the Quick start in the README
pip install --no-deps -e .               # from the hiBench checkout
```

About 0.5 GB of wheels; the GR00T-WBC policy weights ship in the BiGym
repository. Render headless with `MUJOCO_GL=egl`.

## Smoke run

```bash
MUJOCO_GL=egl hibench run bigym --policy idle --tasks 0 -o trials=1 -o max_steps=20
```

## Published numbers

Table II of the [BiGym 2.0 paper](https://arxiv.org/abs/2610.07594): success rate
(%) on nine of the 20 tasks. Learned policies are scored on the protocol above
(seeds 620000 to 620099) with three 84x84 views, proprioception and the frozen
GR00T-WBC. ACT, DP, CQN-AS, DrQ-v2+ and DEAS: mean +- standard error over three
training runs, each the mean of its last five checkpoints. pi0.5: one run per
task, its last five checkpoints pooled at 50 episodes each. Opus 5.5 and Astra:
coding agents under the strict interface, three sessions, each frozen program on
100 episodes.

| Task | pi0.5 | ACT | DP | CQN-AS | DrQ-v2+ | DEAS | Opus 5.5 | Astra |
|---|---|---|---|---|---|---|---|---|
| `pick_box` | 19 | 61 +- 4 | 10 +- 3 | 48 +- 2 | 0 +- 0 | 14 +- 3 | 71 +- 16 | 54 +- 22 |
| `reach_target_multi_modal` | 90 | 81 +- 1 | 84 +- 1 | 19 +- 16 | 0 +- 0 | 79 +- 2 | 100 +- 0 | 89 +- 7 |
| `reach_target_dual` | 58 | 30 +- 0 | 27 +- 0 | 3 +- 1 | 0 +- 0 | 34 +- 1 | 78 +- 10 | 89 +- 7 |
| `drawer_top_close` | 100 | 100 +- 0 | 100 +- 0 | 100 +- 0 | 99 +- 0 | 100 +- 0 | 100 +- 0 | 99 +- 1 |
| `drawer_top_open` | 99 | 92 +- 0 | 98 +- 0 | 89 +- 2 | 0 +- 0 | 79 +- 4 | 99 +- 1 | 99 +- 1 |
| `move_plate` | 65 | 60 +- 1 | 62 +- 4 | 48 +- 3 | 0 +- 0 | 27 +- 3 | 20 +- 2 | 14 +- 11 |
| `move_two_plates` | 68 | 39 +- 0 | 18 +- 4 | 21 +- 3 | 0 +- 0 | 2 +- 1 | 15 +- 4 | 16 +- 11 |
| `dishwasher_close` | 79 | 93 +- 5 | 51 +- 2 | 78 +- 1 | 0 +- 0 | 27 +- 3 | 33 +- 33 | 100 +- 0 |
| `dishwasher_load_cups` | 92 | 56 +- 3 | 51 +- 0 | 47 +- 7 | 0 +- 0 | 6 +- 2 | 28 +- 27 | 21 +- 4 |
| Mean | 75 | 68 | 56 | 50 | 11 | 41 | 61 | 65 |

## Status

- Tests against a fake env (`tests/test_bigym.py`); a real-sim test runs when
  BiGym is installed and `MUJOCO_GL` is set.
- The `idle` smoke run has passed in the real simulator (task 0, 1 trial of 20
  steps, on an RTX 4090). A standing hold on `flip_cup` stays up for 100 steps,
  and two resets with one seed give bit-identical observations and images.
- No model baseline yet.
