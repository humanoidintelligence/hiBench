# VLN-CE

English | [简体中文](./vln_ce.zh-CN.md)

Benchmark: `vln_ce`. Vision-and-language navigation in continuous environments
(R2R-CE, RxR-CE). The agent follows a natural-language route instruction through
a Matterport3D house from first-person RGB-D and calls STOP where it thinks the
route ends.

This scores the navigation decision that sits above a humanoid's walking
controller. It does not score locomotion: the agent is habitat's cylinder, and
its moves are instantaneous.

## Protocol

The protocol follows the official VLN-CE code
([jacobkrantz/VLN-CE](https://github.com/jacobkrantz/VLN-CE) at `729d141`,
habitat-sim / habitat-lab 0.1.7), where the published R2R-CE / RxR-CE numbers
come from. It runs on habitat-sim alone; habitat-lab is not imported.

- **Tasks:** one per episode of the split (`val_unseen` by default, the papers'
  main table), sorted by `(scene_id, episode_id)` so a scene's episodes run
  together. With one episode per task, hiBench's micro average is VLN-CE's
  per-episode mean.
- **Trials:** 1. Episodes are fixed and the simulator is deterministic, so the
  episode seed (always 0) changes nothing.
- **Budget:** 500 simulator steps, STOP included (`MAX_EPISODE_STEPS`). The
  driver enforces it, because one skill call can take several steps.
- **Success:** STOP within 3 m geodesic of the goal, judged once, at STOP. An
  episode cut off at the budget has not stopped and fails.
- **Metrics:** `spl`, `ne`, `osr`, `tl`, `ndtw`, `sdtw` and `steps_taken`,
  ported from habitat-lab and VLN-CE.
- **RxR:** the guide annotations, languages `en-US` and `en-IN`, and the RxR
  task config (640x480, 30-degree turns and tilts, smaller agent). The test split
  is `test_challenge`.

## Interface

| | |
|---|---|
| Skills | `run_robot_skill`: `move_forward` (0.25 m) / `turn_left` / `turn_right` (15 degrees in R2R, 30 in RxR) with `steps`, one simulator step each; `look_up` / `look_down` (RxR's official profile only); `stop` |
| Action | `BASE_VELOCITY`, one simulator step per action: `base_velocity` must be exactly `[0.25, 0, 0]` (forward), `[0, 0, +turn]` (left), `[0, 0, -turn]` (right), `turn` in radians, or `[0, 0, 0]`, which is **STOP** (VLN-CE has no wait action). Anything else raises `ValueError`; quantizing a continuous command is the model's business. Actions in other modes do nothing |
| `hold()` / `idle_step()` | Do nothing: hold must not turn into STOP, and time does not pass by itself in a discrete world |
| Images | `images["rgb"]` (uint8) and `depth["rgb"]` (float32 metres, clipped to the sensor range). In R2R depth is 256x256 and RGB 224x224, from the same viewpoint |
| State | None: no GPS, compass or pose, as in the official task. `pose_obs` adds `base_position` and `base_orientation`, which makes results incomparable with the leaderboards |
| Embodiment | No joints and a floating base: hiRobot has no mobile-base embodiment kind |

## Options

`hibench run vln_ce -o key=value`:

| Option | Default | Meaning |
|---|---|---|
| `dataset` | `r2r` | `r2r` or `rxr` |
| `split` | `val_unseen` | `val_unseen`, `val_seen`, `train` or `test`. `test` has no goals: success is always false and no metrics are reported; set `predictions` and submit the file to the leaderboard |
| `profile` | `official` | `official`, or `navila`: the evaluation config of NaVILA and StarVLA (RGB 512x512, 15-degree turns, no tilt, both datasets) |
| `languages` | `en-US,en-IN` | RxR languages, a list or comma-separated |
| `data_dir` | `data` | The VLN-CE `data/` directory, holding `datasets/R2R_VLNCE_v1-3_preprocessed`, `datasets/RxR_VLNCE_v0` and `scene_datasets/mp3d` |
| `predictions` | none | JSONL file to append each episode's trajectory to, in the official inference format |
| `resolution` | the profile's | RGB size, `N` or `[W, H]` |
| `pose_obs` | false | Also give the agent's pose (not the official task) |
| `max_steps` | 500 | Simulator steps per episode |
| `gpu` | 0 | GPU device id for rendering |

## Environment

`hibench setup` does not build this environment. Build it by hand as below;
then `hibench setup vln_ce --check --name <env>` reports what is missing (see
[Install a suite](README.md#install-a-suite)).

habitat-sim 0.1.7 is not on PyPI and has no conda build for Python 3.9 or later.
In its own environment (tested with Python 3.10):

1. Build habitat-sim from source at `v0.1.7` (`python setup.py install --headless`),
   with numpy below 2.
2. Install hiRobot and `pip install -e '.[vln_ce]'` (fastdtw 0.3.4).
3. Download the data into `data_dir`: the R2R (`R2R_VLNCE_v1-3_preprocessed.zip`)
   and RxR (`RxR_VLNCE_v0.zip`) episodes linked from the VLN-CE README into
   `datasets/`, and the Matterport3D scenes (which need the MP3D license
   agreement) into `scene_datasets/mp3d/`. `tasks()` names what is missing.

## Smoke run

```bash
hibench run vln_ce --policy idle -o data_dir=/path/to/VLN-CE/data -o max_steps=20 --tasks 0-5
```

The `idle` policy never calls STOP, so every episode runs to its budget.

## Status

- Tests against a fake world (`tests/test_vln_ce.py`); one habitat-sim smoke test
  skips when the test scenes are missing.
- A real-sim smoke run passed on habitat's free test scenes with 6 synthetic
  episodes: `idle` ran every episode to its budget, and a cheating oracle that
  follows the ground-truth path scored SR 1.0, SPL 1.0, nDTW 0.98. No run on the
  real R2R / RxR data yet (the MP3D scenes were not downloaded).
- No model baseline yet.
