"""``domino``: DOMINO's 35 dynamic dual-arm tasks (a RoboTwin 2.0 fork, aloha-agilex, SAPIEN).

Protocol, following DOMINO's fixed-episode eval (``script/eval_policy.py`` at commit
``9c94f2d3`` with ``--episode_manifest``):

* tasks: the 35 tasks of ``envs/*.py``, in name order (DOMINO has no eval task list);
* settings: ``easy`` runs ``demo_clean_dynamic``, ``hard`` runs ``demo_random_dynamic``
  (cluttered table, random backgrounds, lighting and table height). Both use dynamic
  level 1 and coefficient 0.1, as the shipped configs do;
* episodes: trial ``k`` is entry ``k`` of the task's episode manifest, the
  expert-solved seeds ``script/screen_episodes.py`` keeps from 100000 on, with the
  moving object's saved motion. hiBench does not ship manifests: make them with
  ``python script/screen_episodes.py --task_name <task> --task_config <config> --seed 0``
  in the DOMINO checkout (it writes ``eval_manifest/<task>/<config>/seed0.pkl`` and a
  ``.json`` summary). DOMINO's default online mode re-runs the expert at eval time and
  may accept other seeds (its planner is random); the manifest fixes them;
* instructions: ``unseen``, drawn per episode as DOMINO does (every DOMINO policy
  config sets ``instruction_type: unseen``);
* trials: 100 per task (``test_num``); a manifest with fewer entries is refused;
* step budget: the task's ``step_lim`` (``_eval_step_limit.yml``, same as RoboTwin);
* an episode ends on success, on the moving object leaving the table before it is
  grasped (a failure), or at the budget; a task with a lift threshold fails if its
  success comes without the lift.

Metrics: ``manipulation_score`` and ``route_completion`` (0-100, DOMINO's
``EvalMetricsTracker``): route completion, times 0.5 when the object left the table
and 0.8 per clutter object hit.

Options (``hibench run domino -o key=value``): ``setting`` (``easy``), ``trials``
(100), ``max_steps`` (each task's own), ``instruction`` (``unseen`` or ``seen``),
``root`` (``$DOMINO_ROOT``), ``manifest_dir`` (``<root>/eval_manifest``),
``manifest_seed`` (0, the ``--seed`` the manifests were screened with).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from hibench.benchmark import Benchmark
from hibench.benchmarks.robotwin.domino_driver import DominoRobot
from hibench.benchmarks.robotwin.domino_tasks import TASKS
from hibench.benchmarks.robotwin.driver import resolve_root
from hibench.registry import register_benchmark
from hibench.types import Task

#: Setting -> DOMINO task config.
SETTINGS = {"easy": "demo_clean_dynamic", "hard": "demo_random_dynamic"}

#: Episodes per task in DOMINO's eval (``test_num``).
TRIALS = 100


@register_benchmark("domino")
class DominoBenchmark(Benchmark):
    """DOMINO, one setting, on episode manifests; see the module docstring for options."""

    report_groups = ("setting",)

    def __init__(self, **options: Any) -> None:
        super().__init__(**options)
        self.setting = str(self.options.get("setting", "easy"))
        if self.setting not in SETTINGS:
            raise ValueError(f"setting must be one of {sorted(SETTINGS)}, got {self.setting!r}")
        self.task_config = SETTINGS[self.setting]
        self.trials = int(self.options.get("trials", TRIALS))
        if self.trials < 1:
            raise ValueError("trials must be at least 1")
        self.instruction = str(self.options.get("instruction", "unseen"))
        if self.instruction not in ("seen", "unseen"):
            raise ValueError(f"instruction must be 'seen' or 'unseen', got {self.instruction!r}")
        self.manifest_seed = int(self.options.get("manifest_seed", 0))
        self._seeds: dict[str, list[int]] = {}

    def tasks(self) -> list[Task]:
        override = self.options.get("max_steps")
        return [
            Task(i, name, description,
                 max_steps=int(override) if override is not None else limit,
                 trials=self.trials,
                 tags={"setting": self.setting, "scale": "L2", "interface": "position"})
            for i, (name, limit, description) in enumerate(TASKS)
        ]

    def metrics(self) -> dict[str, bool]:
        return {"manipulation_score": True, "route_completion": True}

    def episode_metrics(self, robot: Any, task: Task, ended: str) -> dict[str, float]:
        return dict(robot.episode_scores())

    # ------------------------------------------------------------- manifests

    def manifest_path(self, task: Task) -> Path:
        """``<manifest_dir>/<task>/<config>/seed<manifest_seed>.pkl``."""
        base = self.options.get("manifest_dir")
        if base is None:
            base = resolve_root(self.options.get("root"), DominoRobot.root_env) / "eval_manifest"
        return (Path(base).expanduser() / task.name / self.task_config
                / f"seed{self.manifest_seed}.pkl")

    def seeds(self, task: Task) -> list[int]:
        """The task's manifest seeds, from the JSON summary next to the pickle."""
        if task.name not in self._seeds:
            summary = self.manifest_path(task).with_suffix(".json")
            if not summary.is_file():
                raise FileNotFoundError(
                    f"no DOMINO episode manifest {summary}; make it in the DOMINO checkout with "
                    f"python script/screen_episodes.py --task_name {task.name} "
                    f"--task_config {self.task_config} --seed {self.manifest_seed}")
            with open(summary, encoding="utf-8") as f:
                seeds = [int(s) for s in json.load(f)["accepted_seeds"]]
            if len(seeds) < self.trials:
                raise ValueError(f"{summary} holds {len(seeds)} episodes, {self.trials} trials "
                                 f"asked; screen more (--test_num) or lower trials")
            self._seeds[task.name] = seeds[: self.trials]
        return self._seeds[task.name]

    def episode_seed(self, task: Task, trial: int) -> int:
        """The ``trial``-th seed of the task's manifest."""
        return self.seeds(task)[trial]

    def make_robot(self, task: Task) -> DominoRobot:
        return DominoRobot(task.name, self.task_config, self.manifest_path(task),
                           seeds=self.seeds(task), instruction_kind=self.instruction,
                           root=self.options.get("root"))
