# BEHAVIOR

English | [简体中文](./behavior.zh-CN.md)

Benchmark: `behavior`. The 100 household activities (B100) of the
[BEHAVIOR Challenge 2026](https://behavior.stanford.edu/challenge/), from
[BEHAVIOR-1K](https://github.com/StanfordVL/BEHAVIOR-1K) at `fe66cc745` (tag v3.9.4):
a Galaxea R1Pro (holonomic base, 4-joint torso, two 7-DoF arms with parallel grippers)
in full house scenes, OmniGibson on Isaac Sim 5.1, at 30 Hz. Activities are long (63 to
869 s of mean human demonstration) and judged by their BDDL goal.

## Protocol

The protocol follows the challenge's own evaluator, `omnigibson/eval/eval.py` and
`omnigibson/eval/evaluator.py` (`BatchedEvaluator`), as described in
[`docs/challenge/evaluation.md`](https://github.com/StanfordVL/BEHAVIOR-1K/blob/fe66cc745/docs/challenge/evaluation.md).
The driver builds that evaluator in-process with one environment and steps it one action
at a time, so instance loading, settling, the controllers, observations, success and the
metrics are upstream's own code.

- **Tasks:** the 100 B100 activities, one hiBench task each, in upstream's task-index
  order. Each task is tagged with its scene model.
- **Instances:** every task has 40 test instances, ids 301 to 340. `public_test` index
  `i` is instance `301 + i` (20 of them); `hidden_test` index `i` is `321 + i` (20).
  The default is `public_test` indices 0 to 9 (ids 301 to 310), the challenge's
  self-evaluation set.
- **Trials:** one rollout per instance. Trial `k` runs instance `instances[k]`, so a
  task has as many trials as instances.
- **Step budget:** upstream's: 1.5x the task's mean human-demo length in 30 Hz steps,
  from the dataset's `task.jsonl`. The env truncates the episode itself.
  `-o max_steps=` overrides it as `eval.py --max-steps` does.
- **Observations:** `RGBDFullResWrapper`, the official RGB-D track (head 720x720,
  wrists 480x480). `-o wrapper=default` gives `DefaultWrapper`'s 224x224 RGB.
- **End:** an episode ends at the BDDL success, or when the env truncates it.
- **Metrics:** success (the BDDL goal) is the primary score. Upstream's `TaskMetric`
  and `AgentMetric` give `q_score` (partial success: the best fraction of goal
  predicates newly satisfied), `normalized_time` (human steps / steps taken) and
  `normalized_distance` (human base distance / base distance traveled).

Not reproduced:

- **Wall-clock budget.** The challenge charges policy query time against a budget of
  `max_steps` seconds and fails a rollout that runs over it. hiBench counts simulator
  steps only, so a slow policy is not failed here.
- **Hidden-test instances.** They need the organisers' `hidden_test` task instances,
  which are not public; `-o mode=hidden_test` runs only where those are installed.

## Interface

| | |
|---|---|
| Action | `BASE_VELOCITY` with `base_velocity` `[vx, vy, wz]` (m/s, m/s, rad/s, body frame) and, through `joint_names` / `joint_target`, any of the 18 torso and arm joints; or `POSITION` with all 18 in embodiment order. Torso and arm targets are absolute joint positions (rad). Joints not named hold their last target; the base stops unless the action moves it. The base controller clips at 0.75 m/s and 1 rad/s |
| Gripper | `gripper["left"]` / `["right"]`: openness in `[0, 1]` (0 closed, 1 open), mapped to the smooth gripper controller's `[-1, 1]`. `-o gripper=raw` passes the env's value through. A gripper not given holds its last command |
| `joint_pos` / `joint_vel` | 18 joints: `torso_joint1-4`, `left_arm_joint1-7`, `right_arm_joint1-7` |
| `ee_poses` | `left` / `right` end-effector, pos + quat (xyzw), in the robot base frame |
| `gripper` | Measured opening in `[0, 1]` from the finger joints (0 to 0.05 m) |
| `base_position` / `base_orientation` | Robot pose in the world frame (quat xyzw) |
| Images / depth | `head`, `left_wrist`, `right_wrist`; RGB, plus linear depth in metres with the `rgbd` wrapper |
| `extra["obs"]` | Upstream's flattened observation dict (`robot_r1::proprio`, `robot_r1::cam_rel_poses`, `task_id`, camera keys), exactly what its websocket server sends a policy, so a BEHAVIOR-trained model reads its own inputs unchanged |
| Instruction | The task's instruction from upstream's `task_data.json`. Only 50 of the 100 tasks have one; the others use the display name (`tasks.json` `instruction_source`) |
| `hold()` / `idle_step()` | One tick holding the last joint and gripper targets with the base still |
| `now()` | Ticks since reset / 30 Hz |

## Seeding

The episode seed is the task-instance id. Before every instance the driver re-seeds
Python, NumPy and Torch with the eval seed 0, so a rollout does not depend on the ones
before it. `eval.py` seeds once per process.

## Options

`hibench run behavior -o key=value`:

| Option | Default | Meaning |
|---|---|---|
| `instances` | `0-9` | Instance indices, comma-separated, ranges allowed (`0,3,5-7`) |
| `mode` | `public_test` | `public_test`, `hidden_test` or `train` (`train` indices are instance ids) |
| `max_steps` | upstream's per task | One step budget for every task |
| `wrapper` | `rgbd` | `rgbd` (`RGBDFullResWrapper`) or `default` (`DefaultWrapper`) |
| `gripper` | `openness` | `openness` (hiRobot `[0, 1]`) or `raw` (the env's `[-1, 1]`) |
| `task_names` | all 100 | Comma-separated activity names to keep; `--tasks` selects by id as usual |

## Environment

`hibench setup` does not build this environment. Build it by hand as below;
then `hibench setup behavior --check --name <env>` reports what is missing (see
[Install a suite](README.md#install-a-suite)).

Python 3.11, in its own environment, following BEHAVIOR-1K's `setup.sh --omnigibson
--bddl --joylo --eval` at `fe66cc745`:

- torch 2.7.0 (CUDA 12.8 wheels), numpy < 2;
- `bddl3` and `OmniGibson[eval]` installed editable from the BEHAVIOR-1K checkout
  (OmniGibson declares 3.9.3 at that commit);
- Isaac Sim 5.1.0 (`isaacsim[all,extscache]==5.1.0` from `pypi.nvidia.com`), with the
  clean-ups `setup.sh` applies to its prebundled packages;
- `joylo` and `torch-cluster`;
- then hiRobot and this hiBench.

Set `OMNI_KIT_ACCEPT_EULA=YES` to accept the Isaac Sim EULA. The runs need three
datasets, downloaded into `$OMNIGIBSON_DATA_PATH` as `setup.sh --dataset` does: the
robot assets, the BEHAVIOR-1K assets (all scenes and objects) and the 2026 challenge
task instances. The BEHAVIOR-1K assets require accepting the
[BEHAVIOR Dataset ToS](https://behavior.stanford.edu/). The demonstrations and raw
data are not needed.

Isaac Sim can start once per process and OmniGibson's shutdown ends the process, so run
one task per process (`--tasks N`); the env closes at interpreter exit.

## Smoke run

```bash
OMNI_KIT_ACCEPT_EULA=YES hibench run behavior --policy idle --tasks 0 -o instances=0 -o max_steps=20
```

## Status

- Tests against a fake evaluator backend (`tests/test_behavior.py`).
- The `idle` smoke run has passed in the real simulator (`turning_on_radio`, instances
  301 and 302, 20 steps each; about 1 s per episode after 1.5 to 4 min of Isaac Sim
  start-up and scene loading on one RTX 4090). Both episodes report `q_score`,
  `normalized_time` and `normalized_distance`. With a robot that barely moves,
  `normalized_distance` (human distance / distance traveled) is very large.
- Isaac Sim logs many `Failed to create change watch ... errno=28` errors when the host's
  inotify watch limit (`fs.inotify.max_user_watches`) is low. They do not affect the run.
- No model baseline yet.
