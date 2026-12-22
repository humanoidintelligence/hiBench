"""``robodojo``: RoboDojo's 54 dual-arm simulation tasks (two ARX X5 arms, Isaac Sim 5.1).

Protocol, following RoboDojo's own eval (``scripts/eval_policy.sh`` and
``src/eval_client/main.py`` at commit ``c3af1ac``):

* tasks: the 42 tasks of RoboDojo's five capability dimensions (generalization,
  memory, precision, long-horizon, open), plus the 12 ``_random`` variants of the
  generalization tasks (other tables, grounds, backgrounds and objects), 54 in all;
* trials: the task's ``eval_nums`` (``task/RoboDojo/config/_task.yml``): 25 for each
  generalization task and its ``_random`` variant (RoboDojo's leaderboard pools the
  two into 50), 50 for the rest;
* episodes: trial ``k`` plays RoboDojo's ``k``-th eval layout of the chosen layout
  set (``seed`` 0, 1 or 2), skipping layouts whose scene comes out unstable, as
  RoboDojo's eval does;
* step budget: the task's ``step_lim`` (200 to 1900 ``take_action`` calls, 25 Hz);
* an episode ends as soon as the task's success check passes;
* metric ``score``: RoboDojo's per-episode score (0-100, partial credit for
  sub-goals), whose mean is RoboDojo's ``score``.

Options (``hibench run robodojo -o key=value``):

* ``seed``: eval-layout set, 0 (default), 1 or 2; RoboDojo's leaderboard averages all three;
* ``trials``: episodes per task (default: each task's ``eval_nums``);
* ``max_steps``: one step budget for every task (default: each task's own);
* ``root``: the RoboDojo checkout (default ``$ROBODOJO_ROOT``);
* ``cartesian``: ``true`` to let the arms also take ``CARTESIAN`` /
  ``CARTESIAN_DELTA`` end-effector targets, solved by RoboDojo's cuRobo IK (default
  ``false``: joint position only, RoboDojo's published action space). It is part of
  the run's spec, so such runs are never pooled with ones without it; ``false`` is
  dropped from the options, so it is the same run as leaving it out.
"""

from __future__ import annotations

from typing import Any

from hirobot import ControlMode

from hibench.benchmark import Benchmark
from hibench.benchmarks.robodojo.driver import RoboDojoRobot, missing_assets, resolve_root
from hibench.benchmarks.robodojo.tasks import TASKS
from hibench.registry import register_benchmark
from hibench.types import Task


def _flag(name: str, value: Any) -> bool:
    """A boolean option: ``true`` / ``false`` (``-o`` parses them as JSON), 1 / 0, or a string."""
    if isinstance(value, bool):
        return value
    if isinstance(value, int) and value in (0, 1):
        return bool(value)
    if isinstance(value, str) and value.strip().lower() in ("true", "1", "yes", "on",
                                                             "false", "0", "no", "off", ""):
        return value.strip().lower() in ("true", "1", "yes", "on")
    raise ValueError(f"{name} must be true or false, got {value!r}")


#: Eval config RoboDojo ships (``env_cfg/arx_x5.yml``) and its layout sets.
CONFIG = "arx_x5"
SEEDS = (0, 1, 2)


@register_benchmark("robodojo")
class RoboDojoBenchmark(Benchmark):
    """RoboDojo, one layout set; options ``seed``, ``trials``, ``max_steps``, ``root``, ``cartesian``."""

    version = 1
    report_groups = ("dimension",)

    def __init__(self, **options: Any) -> None:
        super().__init__(**options)
        self.seed = int(self.options.get("seed", 0))
        if self.seed not in SEEDS:
            raise ValueError(f"seed must be one of {SEEDS}, got {self.seed}")
        trials = self.options.get("trials")
        self.trials = int(trials) if trials is not None else None
        if self.trials is not None and self.trials < 1:
            raise ValueError(f"trials must be at least 1, got {self.trials}")
        self.cartesian = _flag("cartesian", self.options.get("cartesian", False))
        if not self.cartesian:
            # Off is the default: the run's spec is then the same as one without it.
            self.options.pop("cartesian", None)

    def tasks(self) -> list[Task]:
        override = self.options.get("max_steps")
        return [
            Task(i, name, description,
                 max_steps=int(override) if override is not None else limit,
                 trials=self.trials if self.trials is not None else eval_nums,
                 tags={"dimension": dimension, "seed": self.seed, "scale": "L2",
                       "interface": ControlMode.POSITION.value})
            for i, (name, dimension, limit, eval_nums, description) in enumerate(TASKS)
        ]

    def make_robot(self, task: Task) -> RoboDojoRobot:
        return RoboDojoRobot(task.name, CONFIG, seed=self.seed, root=self.options.get("root"),
                             cartesian=self.cartesian)

    def task_assets(self, task: Task) -> bool | None:
        """Whether every eval layout's objects, room, materials and background are on disk.

        ``None`` when the checkout is not set or not a RoboDojo checkout.
        """
        try:
            root = resolve_root(self.options.get("root"))
        except RuntimeError:
            return None
        return not missing_assets(root, CONFIG, self.seed, task.name)

    def metrics(self) -> dict[str, bool]:
        return {"score": True}

    def episode_metrics(self, robot: Any, task: Task, ended: str) -> dict[str, float]:
        return {"score": float(robot.episode_score())}
