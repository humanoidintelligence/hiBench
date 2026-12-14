# LIBERO-Plus

English | [简体中文](./libero_plus.zh-CN.md)

Benchmark: `libero_plus`. [LIBERO-Plus](https://github.com/sylvestf/LIBERO-plus)
("In-depth Robustness Analysis for Vision-Language-Action Models",
[arXiv 2510.13626](https://arxiv.org/abs/2510.13626)), pinned at `4976dc3`. It turns
the 40 tasks of `libero_spatial`, `libero_object`, `libero_goal` and `libero_10`
into 10,030 perturbed variants along seven axes, each rated at a difficulty level
from 1 to 5:

| Axis | What changes |
|---|---|
| Objects Layout | confounding objects added, target object displaced |
| Camera Viewpoints | camera position, orientation and field of view |
| Robot Initial States | the arm's initial pose |
| Language Instructions | the instruction rewritten by an LLM |
| Light Conditions | light intensity, direction, color and shadows |
| Background Textures | scene and surface appearance |
| Sensor Noise | motion, Gaussian, zoom, fog or glass blur on the third-person image |

The driver is the native [`libero`](libero.md) driver (same robot, controller,
observations, actions and reset). Only the task lookup differs. The fork encodes
each perturbation in the variant and its env applies it.

The Robot Initial States perturbation mostly does not survive the reset. The fork's
env builds the perturbed arm pose in `env.reset()`, but the protocol then calls
`set_init_state` with the base task's init file, which restores the base arm pose.
hiBench does the same, as do LIBERO's eval, vla-evaluation-harness and the fork's own
`libero/lifelong/evaluate.py`. On `libero_spatial` variant 258, after the settle ticks
each arm joint is within about 0.05 rad of the base task's. Published scores for this
axis share the effect.

## Protocol

LIBERO-Plus ships no eval script of its own. Its README says to run LIBERO's eval
unchanged with `num_trials_per_task` set to 1. vla-evaluation-harness does the same
(`configs/benchmarks/libero_plus/all.yaml` at `b04a26b`). So:

- **Tasks:** every variant of the four suites, in the fork's task order 0. Ids run
  across suites: spatial 0-2401, object 2402-4919, goal 4920-7510, 10 7511-10029.
  Within a suite the fork lists the variants grouped by axis.
- **Trials:** 1 per variant. Trial `k` starts from the variant's `init_states[k % n]`,
  and the episode seed is the trial index.
- **Reset, step budget, end:** as in [`libero`](libero.md#protocol): env seed 7,
  10 settle ticks, a per-suite budget (spatial 220, object 280, goal 300, 10 520),
  and the episode ends on success.
- **Instruction:** the fork's `task.language`. For every axis except language, the
  fork builds it from the variant's file name, so the perturbation suffix stays in
  (`"... place it on the plate table 1"`). That is what LIBERO-style eval clients,
  including vla-evaluation-harness, send the model. Language variants take the
  rewritten instruction from their BDDL file, lowercased by the BDDL parser.

The paper reports success per axis and overall. `report_groups` gives
`category` (the axis), `suite` and `level` (`L1` to `L5`). 121 `libero_goal`
light variants have no level upstream and are tagged `unknown`.

## Interface

The same as [`libero`](libero.md#interface): `CARTESIAN_DELTA` actions (and
the absolute-pose `CARTESIAN` mode, which is not LIBERO-Plus's own interface and
is recorded in the result's `action_modes`),
`openness` / `raw` gripper modes, the 8-D model state in `joint_pos`, and
`agentview` / `wrist` images at 256x256, rotated 180 degrees. Sensor-noise variants
blur `agentview` only.

## Options

`hibench run libero_plus -o key=value`:

| Option | Default | Meaning |
|---|---|---|
| `suite` | `all` | `all`, `libero_spatial`, `libero_object`, `libero_goal` or `libero_10` |
| `category` | all | Keep one axis, named as in the table above (`"Camera Viewpoints"`) |
| `level` | all | Keep one difficulty level, 1 to 5 |
| `trials` | 1 | Episodes per variant |
| `max_steps` | the suite's | Step budget |
| `gripper` | `openness` | `openness` or `raw`, see [`libero`](libero.md#interface) |

Filters keep the ids of the full list, so a variant has the same id under any
filter. `hibench tasks libero_plus -o category="Sensor Noise"` lists them.

## Environment

`hibench setup libero_plus` builds this environment, fetches its assets and runs a
short `idle` episode; see [Install a suite](README.md#install-a-suite). The rest
of this section is the setup by hand.

The fork installs under the same `libero` package as LIBERO and registers the same
suite names, so it needs an environment of its own, separate from `libero`. The pins
of the `libero_plus` extra follow vla-evaluation-harness's
`docker/Dockerfile.libero_plus` (Python 3.11, CPU torch 2.1.0, robosuite 1.4.0,
mujoco 3.2.3). Paths below are your own choice; keep the checkout and its assets
outside the hiBench source tree or in an ignored directory.

1. Create a Python 3.11 environment, install hiRobot, and install ImageMagick, which
   `wand` needs for the sensor-noise blur (`conda install -c conda-forge imagemagick`,
   or the system `libmagickwand-dev`).
2. Install CPU torch: `pip install torch==2.1.0 --index-url https://download.pytorch.org/whl/cpu`.
3. `pip install -e '.[libero_plus]'` from the hiBench checkout.
4. Clone [LIBERO-Plus](https://github.com/sylvestf/LIBERO-plus) at commit
   `4976dc30028e805ff8094b55501d532c48fec182` and install it with
   `pip install --no-deps --config-settings editable_mode=compat -e <checkout>`.
5. Download `assets.zip` (6.4 GB) from the
   [Sylvest/LIBERO-plus](https://huggingface.co/datasets/Sylvest/LIBERO-plus) dataset
   and move its `assets/` directory to `<checkout>/libero/libero/assets`.
6. Write `$LIBERO_CONFIG_PATH/config.yaml` with `benchmark_root`, `bddl_files`,
   `init_states`, `datasets` and `assets` pointing into the checkout. Do not reuse
   LIBERO's `~/.libero`.

With a conda-forge ImageMagick, the driver sets `MAGICK_HOME` to the environment
prefix and imports `wand` before torch. wand fails to load the library once torch is
loaded. Run with `MUJOCO_GL=egl` on a headless GPU machine.

## Smoke run

```bash
LIBERO_CONFIG_PATH=/path/to/config MUJOCO_GL=egl \
  hibench run libero_plus --policy idle --tasks 0 -o max_steps=20
```

## Status

- Tests against a fake env (`tests/test_libero_plus.py`). The real-sim smoke tests
  run the first `libero_spatial` variant of each axis and skip when LIBERO-Plus is
  not installed or configured.
- All 10,030 names and instructions in the bundled task table match the installed
  fork's `get_task(i)`.
- The `idle` smoke run passes in the real simulator.
- No model baseline yet.
- The same variants also run through the [`vla_eval`](vla_eval.md) bridge
  (`-o suite=libero_plus`).

LIBERO-Plus builds on LIBERO (MIT, Copyright (c) 2023 Lifelong Robot Learning).
