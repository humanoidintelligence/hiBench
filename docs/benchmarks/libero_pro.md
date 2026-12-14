# LIBERO-PRO

English | [简体中文](./libero_pro.zh-CN.md)

Benchmark: `libero_pro`. [LIBERO-PRO](https://github.com/Zxy-MLlab/LIBERO-PRO)
([paper](https://arxiv.org/abs/2510.03827)) re-runs the four LIBERO suites under
perturbations, on LIBERO's own simulator: a Franka Panda in robosuite 1.4 under the
OSC_POSE controller, at 20 Hz. This native driver runs it without the
vla-evaluation-harness bridge (`vla_eval -o suite=libero_pro`, see [vla_eval.md](vla_eval.md)).

## Suites

Each suite is `<base suite>_<perturbation>`, with base suite `libero_spatial`,
`libero_object`, `libero_goal` or `libero_10`, and 10 tasks:

| Perturbation | Paper | What changes |
|---|---|---|
| `object` | Obj | The objects' colour, texture or scale |
| `swap` | Pos | The objects' starting positions |
| `lan` | Sem | The instruction, paraphrased (see [Instructions](#instructions)) |
| `task` | Task | A new task and goal in the same scene |
| `with_<object>` | | An extra object in the scene: `mug`, `yellow_book` or `milk`, e.g. `libero_goal_with_mug` |

That is 16 perturbation suites and 9 `with_<object>` suites: `with_mug` for all four
bases, `with_yellow_book` for spatial, object and goal, `with_milk` for spatial and goal.
`hibench tasks libero_pro -o suite=<suite>` lists a suite's tasks.

Left out, because they cannot run from the pinned commit plus the Hugging Face files:

- the paper's environment perturbation (`_env`): no files;
- the `with_<object>` suites using the red or blue sticker, the red box or the green mug
  (`with_red_stick`, `with_blue_stick`, `with_diffpos_stick`, `with_rotated_stick`,
  `with_red_box`, `with_green_mug`): LIBERO-PRO reads these objects from
  `notebooks/custom_assets/`, which holds only the yellow mug, so building the scene
  fails with `FileNotFoundError`;
- `libero_10_with_milk` (one task has no init states) and `*_with_alphabet_soup` (files missing);
- the trigger and episode-pair suites, which are not LIBERO-PRO perturbations.

## Protocol

LIBERO's protocol (see [libero.md](libero.md)), as LIBERO-PRO's evaluation runs it:
openvla-oft's `run_libero_eval.py` with the suite name swapped. vla-evaluation-harness's
`libero_pro` does the same.

- **Tasks:** the suite's 10 tasks in LIBERO-PRO's order.
- **Trials:** one per init state: 50 per task, as in the paper, except the two
  `with_milk` suites, which ship 10. Trial `k` starts from `init_states[k]` and the
  episode seed is the trial index.
- **Reset:** env seed 7, restore the init state, then 10 no-op settle ticks that are not
  episode steps.
- **Step budget:** the base suite's: spatial 220, object 280, goal 300, 10 520.
- **End:** as soon as LIBERO reports success, that is the suite's BDDL goal holds
  (for `_task`, the new goal).

Results group by `base_suite` and `perturbation` (the tags `report_groups` uses).

## Instructions

LIBERO-PRO writes the paraphrase (`_lan`) and the new task's instruction (`_task`)
into each BDDL file's `(:language ...)`, but keeps the original file names. LIBERO's
task object takes its `language` from the file name, and LIBERO-PRO's evaluation
sends that. So in the reference setup a `_lan` or `_task` episode gets the original
LIBERO instruction. The `instruction` option chooses:

| `instruction` | What the policy sees | `libero_goal_lan`, task 0 |
|---|---|---|
| `filename` (default) | `task.language`, from the file name, as LIBERO-PRO's evaluation sends | open the middle drawer of the cabinet |
| `bddl` | The BDDL's `(:language ...)`, lowercased as LIBERO's BDDL parser reads it | open the cabinet’s middle drawer |

Use `filename` to compare with published LIBERO-PRO numbers. Use `bddl` to test what the
`_lan` and `_task` perturbations describe. For `_task`, `filename` asks for the old
task while success is judged on the new goal.

## Interface

The same as LIBERO's (see [libero.md](libero.md#interface)): `CARTESIAN_DELTA` actions on
`ee_targets["eef"]` and `gripper["eef"]` (and the absolute-pose `CARTESIAN` mode, which is
not LIBERO-PRO's own interface and is recorded in the result's `action_modes`), the 8-D model state in `joint_pos`, and
256x256 `agentview` and `wrist` images rotated 180 degrees. The driver
(`LiberoProRobot`, hiRobot body `libero_pro`) is LIBERO's driver on a LIBERO-PRO suite.

## Options

`hibench run libero_pro -o key=value`:

| Option | Default | Meaning |
|---|---|---|
| `suite` | `libero_spatial_object` | A suite from [Suites](#suites) |
| `trials` | the task's init-state count (50 or 10) | Episodes per task |
| `max_steps` | the base suite's | Step budget |
| `gripper` | `openness` | `openness` or `raw`, as in `libero` |
| `instruction` | `filename` | `filename` or `bddl`, see [Instructions](#instructions) |

## Environment

`hibench setup libero_pro` builds this environment, fetches its assets and runs a
short `idle` episode; see [Install a suite](README.md#install-a-suite). The rest
of this section is the setup by hand.

LIBERO-PRO is a fork of LIBERO that installs the same `libero` package, so it needs
its own environment, apart from the `libero` one:

1. Create a Python 3.11 environment, install hiRobot and the CPU build of torch
   (`pip install torch==2.1.0 --index-url https://download.pytorch.org/whl/cpu`).
2. `pip install -e '.[libero_pro]'` from the hiBench checkout.
3. Clone [LIBERO-PRO](https://github.com/Zxy-MLlab/LIBERO-PRO) at commit
   `eafdb809426b13153aa1e4c42d6601844217dfec` (about 900 MB with assets) and install
   it with `pip install --no-deps --config-settings editable_mode=compat -e <checkout>`.
4. The `lan`, `object`, `swap` and `task` files are not in the git repository.
   Download `bddl_files/libero_*_{lan,object,swap,task}` and the matching
   `init_files/` folders from the Hugging Face dataset
   [zhouxueyang/LIBERO-Pro](https://huggingface.co/datasets/zhouxueyang/LIBERO-Pro)
   (a few MB, not gated) and copy them into `libero/libero/bddl_files/` and
   `libero/libero/init_files/` of the checkout, as LIBERO-PRO's README says.
5. Write `$LIBERO_CONFIG_PATH/config.yaml` pointing `benchmark_root`, `bddl_files`,
   `init_states`, `datasets` and `assets` into `<checkout>/libero/libero`, as for LIBERO.

Run with `LIBERO_CONFIG_PATH=<config dir> MUJOCO_GL=egl hibench run libero_pro ...`.
If the installed `libero` is plain LIBERO, or the perturbation files are missing,
`connect` fails with a message saying so.

The task table (`src/hibench/benchmarks/libero_pro/tasks.py`) is generated from such a
prepared checkout, so `hibench tasks libero_pro` works without LIBERO-PRO installed.

## Smoke run

```bash
LIBERO_CONFIG_PATH=/path/to/config MUJOCO_GL=egl \
  hibench run libero_pro --policy idle -o suite=libero_goal_lan --tasks 0 --trials 1 -o max_steps=20
```

## Status

- Tests against a fake env (`tests/test_libero_pro.py`). The real-sim smoke tests
  run `libero_goal_lan` and `libero_spatial_swap` and skip when LIBERO-PRO is not
  installed or configured.
- Each of the 25 suites builds its last task in the real simulator, and its BDDL
  instruction and init-state count match the bundled task table.
- The `idle` smoke run passes in the real simulator.
- No model baseline yet.
- The same suites also run through the [`vla_eval`](vla_eval.md) bridge
  (`-o suite=libero_pro`).
