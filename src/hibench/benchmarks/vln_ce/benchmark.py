"""``vln_ce``: vision-and-language navigation in continuous environments (R2R-CE, RxR-CE).

The agent follows a natural-language route instruction through a Matterport3D
house from first-person RGB-D and calls STOP where it thinks the route ends.
This scores the navigation-decision layer that sits above a humanoid's walking
controller (scale L5, scene level). It does not score locomotion: the
agent is habitat's cylinder, and its moves are instantaneous.

Protocol, following the official VLN-CE code (``jacobkrantz/VLN-CE@729d141``,
habitat-sim / habitat-lab 0.1.7), where the published R2R-CE / RxR-CE numbers
come from:

* tasks: one per episode of the split (``val_unseen`` by default, the papers'
  main table), sorted by ``(scene_id, episode_id)`` so a scene's episodes run
  together. With one episode per task, hiBench's micro average is VLN-CE's
  per-episode mean (``base_il_trainer.py`` ``_eval_checkpoint``);
* trials: 1. Episodes are fixed and the simulator is deterministic, so the
  episode seed (always 0) changes nothing; ``trials > 1`` repeats the same result;
* budget: 500 simulator steps, STOP included (``vlnce_task.yaml``
  ``MAX_EPISODE_STEPS``), enforced by the driver because one skill call can take
  several steps;
* success: STOP within 3 m geodesic of the goal. :meth:`judge` reads the
  driver's verdict, since skills do not pass the evaluator's success latch;
* metrics: SPL, NE, OSR, TL, nDTW, SDTW and steps taken, ported from
  habitat-lab and VLN-CE (see :mod:`.measures`);
* RxR: the guide annotations, languages ``en-US`` and ``en-IN``
  (``vlnce_baselines/config/default.py``), the RxR task config (640x480, 30
  degree turns and tilts, smaller agent). The test split is ``test_challenge``.

Options (``hibench run vln_ce -o key=value``):

* ``dataset``: ``r2r`` (default) or ``rxr``;
* ``split``: ``val_unseen`` (default), ``val_seen``, ``train`` or ``test``.
  ``test`` has no goals: success is always false and no metrics are reported;
  set ``predictions`` and submit the file to the EvalAI / RxR leaderboard;
* ``profile``: ``official`` (default) or ``navila``, the evaluation config of
  NaVILA and StarVLA (RGB 512x512, 15 degree turns, no tilt, for both datasets);
* ``languages``: RxR languages, a list or comma-separated (``en-US,en-IN``);
* ``data_dir``: the VLN-CE ``data/`` directory (``data``), holding
  ``datasets/R2R_VLNCE_v1-3_preprocessed``, ``datasets/RxR_VLNCE_v0`` and
  ``scene_datasets/mp3d``;
* ``predictions``: path of a JSONL file to append each episode's trajectory to,
  in the official inference format (one ``{episode_id: [steps]}`` object per line
  for R2R, ``{"instruction_id", "path"}`` for RxR);
* ``resolution``: RGB size, ``N`` or ``[W, H]`` (the profile's);
* ``pose_obs``: also give the agent's pose (not in the official task; such
  results do not compare with published ones);
* ``max_steps``: simulator steps per episode (500);
* ``gpu``: GPU device id for rendering (0).
"""

from __future__ import annotations

import dataclasses
import gzip
import json
import os
from typing import Any

from hibench.benchmark import Benchmark
from hibench.benchmarks.vln_ce.driver import (
    MAX_EPISODE_STEPS,
    PROFILES,
    SimSettings,
    VlnCeRobot,
    VlnEpisode,
)
from hibench.benchmarks.vln_ce.measures import METRICS
from hibench.registry import register_benchmark
from hibench.types import Task

#: Prefix VLN-CE strips from an episode's ``scene_id`` (``habitat_extensions/task.py``).
SCENE_PREFIX = "data/scene_datasets/"

DATASETS = ("r2r", "rxr")
SPLITS = ("train", "val_seen", "val_unseen", "test")
DEFAULT_LANGUAGES = ("en-US", "en-IN")

_DOWNLOAD = {
    "r2r": ("datasets/R2R_VLNCE_v1-3_preprocessed",
            ("R2R_VLNCE_v1-3_preprocessed.zip from https://github.com/jacobkrantz/VLN-CE "
             "(README, 'Episodes: Room-to-Room')")),
    "rxr": ("datasets/RxR_VLNCE_v0",
            ("RxR_VLNCE_v0.zip from https://github.com/jacobkrantz/VLN-CE "
             "(README, 'Episodes: Room-Across-Room')")),
}
_SCENES_HELP = ("Matterport3D scenes need the signed MP3D terms of use "
                "(https://niessner.github.io/Matterport/); then "
                "`python download_mp.py --task habitat -o <data_dir>/scene_datasets/mp3d/`.")


def _read_json_gz(path: str) -> Any:
    with gzip.open(path, "rt") as f:
        return json.load(f)


def _episode_sort_key(ep: VlnEpisode) -> tuple:
    eid = ep.episode_id
    return (ep.scene_id, (0, int(eid), "") if eid.isdigit() else (1, 0, eid))


@register_benchmark("vln_ce")
class VlnCeBenchmark(Benchmark):
    __doc__ = __doc__

    version = 1

    #: ``(scene_path, settings) -> world``; ``None`` for habitat-sim. Tests set a fake.
    world_factory: Any = None

    def __init__(self, **options: Any) -> None:
        super().__init__(**options)
        self.dataset = str(self.options.get("dataset", "r2r"))
        if self.dataset not in DATASETS:
            raise ValueError(f"dataset must be one of {DATASETS}, got {self.dataset!r}")
        self.split = str(self.options.get("split", "val_unseen"))
        if self.split not in SPLITS:
            raise ValueError(f"split must be one of {SPLITS}, got {self.split!r}")
        self.profile = str(self.options.get("profile", "official"))
        if (self.dataset, self.profile) not in PROFILES:
            raise ValueError(f"profile must be 'official' or 'navila', got {self.profile!r}")
        self.data_dir = str(self.options.get("data_dir", "data"))
        self._episodes: list[VlnEpisode] | None = None

    # ----------------------------------------------------------- settings

    @property
    def settings(self) -> SimSettings:
        s = PROFILES[(self.dataset, self.profile)]
        res = self.options.get("resolution")
        if res is not None:
            w, h = (int(res), int(res)) if isinstance(res, (int, str)) else map(int, res)
            s = dataclasses.replace(s, rgb_size=(w, h))
        if "gpu" in self.options:
            s = dataclasses.replace(s, gpu_device_id=int(self.options["gpu"]))
        return s

    @property
    def languages(self) -> list[str]:
        langs = self.options.get("languages", list(DEFAULT_LANGUAGES))
        if isinstance(langs, str):
            langs = [x.strip() for x in langs.split(",") if x.strip()]
        return list(langs)

    @property
    def _file_split(self) -> str:
        return "test_challenge" if self.dataset == "rxr" and self.split == "test" else self.split

    def _paths(self) -> tuple[str, str | None]:
        """Episode file and ground-truth path file of the split."""
        root = os.path.join(self.data_dir, _DOWNLOAD[self.dataset][0], self._file_split)
        s = self._file_split
        if self.dataset == "r2r":
            data, gt = f"{s}.json.gz", f"{s}_gt.json.gz"
        else:
            data, gt = f"{s}_guide.json.gz", f"{s}_guide_gt.json.gz"
        gt_path = os.path.join(root, gt)
        return os.path.join(root, data), gt_path if os.path.exists(gt_path) else None

    def scene_path(self, scene_id: str) -> str:
        return os.path.join(self.data_dir, "scene_datasets", scene_id)

    # ----------------------------------------------------------- episodes

    def episodes(self) -> list[VlnEpisode]:
        """The split's episodes in task order; read once.

        Raises:
            FileNotFoundError: If the episode file or a scene is missing, saying
                what to download and where to put it.
        """
        if self._episodes is not None:
            return self._episodes
        data_path, gt_path = self._paths()
        if not os.path.exists(data_path):
            folder, how = _DOWNLOAD[self.dataset]
            raise FileNotFoundError(
                f"vln_ce: episode file {data_path} not found. Download {how} and unzip it "
                f"to {os.path.join(self.data_dir, folder)}, or point -o data_dir= at your "
                f"VLN-CE data/ directory. {_SCENES_HELP}")
        raw = _read_json_gz(data_path)["episodes"]
        gt = _read_json_gz(gt_path) if gt_path else {}
        episodes = []
        for e in raw:
            ins = e["instruction"]
            if self.dataset == "rxr" and ins.get("language") not in self.languages:
                continue
            eid = str(e["episode_id"])
            scene = e["scene_id"]
            scene = scene.removeprefix(SCENE_PREFIX)
            goals = [list(map(float, g["position"])) for g in (e.get("goals") or [])] or None
            ref = gt.get(eid, {}).get("locations")
            episodes.append(VlnEpisode(
                episode_id=eid,
                scene_id=scene,
                start_position=list(map(float, e["start_position"])),
                start_rotation=list(map(float, e["start_rotation"])),
                instruction=str(ins["instruction_text"]),
                goals=goals,
                gt_locations=ref,
                instruction_id=None if ins.get("instruction_id") is None
                else str(ins["instruction_id"]),
                language=ins.get("language"),
            ))
        episodes.sort(key=_episode_sort_key)
        missing = sorted({ep.scene_id for ep in episodes
                          if not os.path.exists(self.scene_path(ep.scene_id))})
        if missing:
            shown = ", ".join(missing[:3]) + (f" and {len(missing) - 3} more" if len(missing) > 3
                                              else "")
            raise FileNotFoundError(
                f"vln_ce: {len(missing)} scene(s) missing under "
                f"{os.path.join(self.data_dir, 'scene_datasets')}: {shown}. {_SCENES_HELP}")
        self._episodes = episodes
        return episodes

    def tasks(self) -> list[Task]:
        trials = int(self.options.get("trials", 1))
        max_steps = int(self.options.get("max_steps", MAX_EPISODE_STEPS))
        out = []
        for i, ep in enumerate(self.episodes()):
            tags = {"dataset": self.dataset, "split": self.split,
                    "scene": os.path.splitext(os.path.basename(ep.scene_id))[0],
                    "scale": "L5", "capability": "long-horizon-planning",
                    "interface": "skill"}
            if ep.language:
                tags["language"] = ep.language
            out.append(Task(i, ep.episode_id, ep.instruction, max_steps=max_steps,
                            trials=trials, tags=tags))
        return out

    # ----------------------------------------------------------- protocol

    def make_robot(self, task: Task) -> VlnCeRobot:
        ep = self.episodes()[task.task_id]
        return VlnCeRobot(
            ep, self.scene_path(ep.scene_id), settings=self.settings,
            max_steps=task.max_steps or MAX_EPISODE_STEPS,
            pose_obs=bool(self.options.get("pose_obs", False)),
            world_factory=self.world_factory,
        )

    def episode_seed(self, task: Task, trial: int) -> int:
        """Always 0: the episode is fixed and the simulator deterministic."""
        return 0

    def judge(self, robot, task: Task, ended: str) -> bool:
        """The driver's verdict: STOP within 3 m of the goal.

        Read from the driver, not the evaluator's latch: skill calls do not pass
        the latch. Also appends the trajectory to ``predictions`` when set.
        """
        self._write_prediction(robot)
        return bool(robot.episode_success)

    def metrics(self) -> dict[str, bool]:
        return dict(METRICS)

    def episode_metrics(self, robot, task: Task, ended: str) -> dict[str, float]:
        return robot.measure_values()

    def _write_prediction(self, robot) -> None:
        path = self.options.get("predictions")
        if not path or not robot.trajectory:
            return
        ep = robot.vln_episode
        if self.dataset == "r2r":
            line = {ep.episode_id: robot.trajectory}
        else:  # RxR leaderboard: the positions that changed (base_il_trainer.py inference)
            pts = [robot.trajectory[0]["position"]]
            for step in robot.trajectory[1:]:
                if step["position"] != pts[-1]:
                    pts.append(step["position"])
            iid = ep.instruction_id
            line = {"instruction_id": int(iid) if iid and iid.isdigit() else iid, "path": pts}
        with open(path, "a") as f:
            f.write(json.dumps(line) + "\n")
