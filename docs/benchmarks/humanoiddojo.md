# HumanoidDojo

English | [简体中文](./humanoiddojo.zh-CN.md)

Benchmark: `humanoiddojo`. The 40 Main tasks of
[HumanoidDojo](https://github.com/HumanoidDojo/HumanoidDojo-Benchmark)
([paper](https://arxiv.org/abs/2612.11989), [site](https://humanoiddojo.github.io/)):
whole-body loco-manipulation for a Unitree G1 with two Dex3 hands in four
scenes (Apartment, Office, Retail, Industry). MuJoCo runs the physics, the
official NVIDIA GEAR-SONIC controller turns one 64-D motion token per 50 Hz
step into body joint targets, and Isaac Sim 5.1 renders the policy camera.
The protocol follows HumanoidDojo at commit `93aa863`: the Main evaluator
(`evaluate.py`, `portable/evaluation/`) running the XR1-741 runtime's
`collect_trial.collect` (release `outcome_compact_v2_20261202`). The driver
imports that runtime's physics, controller, outcome rules and phase scorer
instead of re-implementing them, and runs upstream's Isaac render server.
HumanoidDojo's code is MIT and its scenes Apache-2.0; both are used from your
own installation and are not redistributed. One exception in the Office scene:
the Wilkhahn AT office chair (the chair task `O07` pushes) is a
manufacturer CAD model whose redistribution permission upstream lists as
pending (`resources/office-chair-external-dependency.json`). Upstream's
released scene bundle `full40-render-control` includes the chair geometry, and
hiBench uses that bundle as shipped.

- [Protocol](#protocol)
- [Interface](#interface)
- [Options](#options)
- [Environment](#environment)
- [Smoke run](#smoke-run)
- [Status](#status)

## Protocol

- **Tasks:** the 40 Main tasks, ten per scene, with each task's prompt.
  Tasks keep HumanoidDojo's public IDs (`H01`-`H10` Apartment, `O01`-`O10`
  Office, `R01`-`R10` Retail, `I01`-`I10` Industry); the runtime numbers
  some differently (public `H04` is runtime `H07`), kept in the task tag
  `runtime_id`. The summary groups by `scene`.
- **Trials:** 20 per task, trial `k` on state `k` of the task's fixed
  initial-state bank (the paper protocol); the reset seed is `k`. Upstream's
  `evaluate.py run` draws a fresh spatial randomization per episode instead;
  `-o init=fresh` does that, seeded by the trial.
- **Start:** the bank state is restored, then SONIC stands the robot for 2 s
  (100 control steps) before the first observation. The outcome monitor and
  the step budget start after the stance.
- **Step budget:** 9000 control steps at 50 Hz (180 s).
- **Success:** upstream's terminal outcome rules
  (`humanoiddojo-outcome-only-40-v1`) give `SUCCESS`. The monitor checks every
  2 ms physics step and ends the episode on `SUCCESS` or `FAILURE` (a fall
  included); at the deadline without a success the verdict is `FAILURE`.
  `INVALID` (a bad start, a scene binding error or a simulation error) and
  `REVIEW` (the episode stopped before the deadline, or a rule could not be
  resolved) also count as not successful; the metrics `invalid` and `review`
  report them.
- **Metric `ps`:** the phase score in [0, 100]. Each task has 1 to 6 ordered
  phases with fixed budgets summing to 100; `ps` sums the budgets of the
  phases upstream's phase observer saw completed. It is reported next to
  success, as upstream does, and never changes the verdict.

## Interface

| | |
|---|---|
| Action | `MOTION_LATENT`: `latent` = the 64-D SONIC token; optional `joint_target` = 14 hand joint targets in `HAND_JOINTS` order. Without `joint_target` the hands keep their last targets |
| Helper | `to_command` turns an Action into upstream's `(token, hands)` |
| Hold | `hold()` keeps the held command; after a reset that is the stance's standing token and hand pose, so the `idle` policy stands still |
| `joint_pos`, `joint_vel` | 43: the 29 body joints, then the left and the right hand (thumb 0-2, index 0-1, middle 0-1), `JOINTS` order |
| `extra` | `gravity_direction`: the 3 values a 46-D upstream state appends (`native_gravity_direction` of the pelvis quaternion); `sample_seed`: upstream's per-trial seed for a policy's own sampling |
| `base_orientation` | Pelvis quaternion `[x, y, z, w]` |
| `base_position`, `base_angular_velocity` | The free joint, world frame |
| Images | `ego`, 640x480 RGB from the Isaac renderer, rendered at the state the observation describes. The camera is the scene's; 24 tasks override it with their training camera (torso-mounted, 35° or 50° pitch, 70° FOV), as upstream does |
| Instruction | The task's prompt |
| Control | 50 Hz; each step runs 10 physics steps of 2 ms; `now()` is simulated time, stance included |

Upstream's models return an action chunk and execute 10 control steps of it
per query; a hiBench policy decides that cadence itself.

## Options

`hibench run humanoiddojo -o key=value`:

| Option | Default | Meaning |
|---|---|---|
| `trials` | 20 | Bank states per task, from state 0 |
| `max_steps` | 9000 | One step budget for every task |
| `init` | `bank` | `bank` (fixed states) or `fresh` (new spatial randomization per episode) |
| `renderer` | `isaac` | `none` skips Isaac (no images; physics checks only) |
| `root` | `$HUMANOIDDOJO_ROOT` | The HumanoidDojo checkout |
| `config` | `$HUMANOIDDOJO_EVAL_CONFIG`, else `<root>/runs/evaluation-config.json` | Upstream's evaluation config, written by `evaluate.py configure` |
| `output` | a temporary directory | Per-episode evidence: outcome stream, verdict, phase events |

## Environment

The driver runs in HumanoidDojo's own simulation environment (Python 3.11.18,
MuJoCo 3.3.1, onnxruntime 1.32.0); install hiRobot and hiBench into it. There
is no pip extra: upstream pins that environment from its own wheelhouse. The
Isaac Sim 5.1 renderer runs in upstream's second environment, which the
driver starts as a subprocess. Follow upstream's README, section 6:

```bash
git clone https://github.com/HumanoidDojo/HumanoidDojo-Benchmark.git
git -C HumanoidDojo-Benchmark checkout 93aa863
cd HumanoidDojo-Benchmark
python3 tools/setup_evaluation.py sim --sim-runtime "$SIM_RUNTIME_ZIP"
python3 tools/setup_evaluation.py isaac
# fetch + install the XR1-741 runtime, download + assemble the full40 scene bundle
python3 -I -B evaluate.py configure --backend conda --reference-runtime ... \
  --scene-bundle ... --workspace ... --sim-python ... --isaac-python ... --gpu 0
python3 -I -B evaluate.py prepare --tasks H01      # or every task you will run
<eval-sim>/bin/pip install <hiRobot> -e <hiBench checkout>
```

`prepare` compiles each task's model and initial-state bank into the
workspace; the driver refuses a task that is not prepared. The renderer takes
about a minute to start and is shared by every task in the process.

## Smoke run

```bash
HUMANOIDDOJO_ROOT=/path/to/HumanoidDojo-Benchmark \
HUMANOIDDOJO_EVAL_CONFIG=/path/to/evaluation-config.json \
  <eval-sim>/bin/hibench run humanoiddojo --policy idle --tasks 0 -o trials=1 -o max_steps=100
```

Task 0 is `H01` ("Pick up the cardboard box from the table."). `idle`
stands under the stance's standing token and never succeeds: at the 100-step
deadline the outcome rules give `FAILURE` (the box is neither lifted nor held).

## Status

- Tests against a fake upstream (`tests/test_humanoiddojo.py`): the task
  table and phase budgets, upstream's sampling-seed formula, the action
  conversion, the reset / step / close loop (the stance, 10 physics steps per
  control step, the monitor on every physics step, `deadline` vs `manual`
  closing, a fault closing as `INVALID`) and the run through the evaluator.
- Real runs on this machine (RTX 4090), task `H01`: without the renderer,
  reset 1.8 s and 150 standing steps in 2.9 s, the robot upright (pelvis
  0.76 m), outcome `REVIEW` (stopped before the 9000-step deadline), `ps` 0.
  The smoke run above (`renderer=none`) ends at its 100-step deadline with
  `FAILURE` in 1.9 s. With Isaac: renderer start 46 s; bank
  states 0 and 1 reset in about 2.5 s; 640x480 frames; 20 steps with a frame
  each in 3.4 s (about 6 Hz).
- Parity with upstream, `H01` bank state 0, 300 control steps, rendering
  excluded: upstream's `collect_trial.collect`, unmodified, driven by a policy
  that returns the stance's standing token and hand pose (the transport,
  recorder and renderer modules replaced through `sys.modules`, as upstream's
  own entry points do), against hiBench's `idle`. The MuJoCo integration state
  at the start and after each of the 400 control steps (100 stance, 300
  scored) is bit-identical, and both runs end in `FAILURE`.
- `idle` on all 20 trials of `H01` (`--tasks 0 -o renderer=none`): success
  0/20 (95% CI 0-16.1%). Every trial reached the 9000-step deadline and ended
  `FAILURE` on the `location` and `control` rules (the box is neither lifted
  nor held); `ps` 0, no `INVALID` or `REVIEW`. 160-173 s per trial.
- Not yet checked: the `init=fresh` path. No model baseline yet; the
  HumanoidDojo leaderboard needs those models served to hiBench.
