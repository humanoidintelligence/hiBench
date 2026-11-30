"""``robotwin``: RoboTwin 2.0's 50 dual-arm tasks (aloha-agilex, SAPIEN), Easy and Hard.

Protocol, following RoboTwin's own eval (``scripts/eval_policy_xpolicylab.py`` at
commit ``ea8b2112``, ``eval_remote_policy``), which the RoboTwin 2.0 leaderboard
numbers come from:

* tasks: the 50 tasks of ``env_cfg/eval/all_tasks.yml``, in that order;
* settings: ``easy`` runs task config ``demo_clean`` (clean table, seen
  instructions), ``hard`` runs ``demo_randomized`` (cluttered table, random
  backgrounds, lighting and table height, unseen instructions). Hard is the
  setting most papers headline;
* trials: 100 per task (``test_num``), trial ``k`` on the ``k``-th seed from 100000
  on that RoboTwin's expert (``play_once``) solves. RoboTwin finds these by running
  the expert at eval time; hiBench reads the lists vla-evaluation-harness ships
  (``src/vla_eval/benchmarks/robotwin/expert_seeds/``, Apache-2.0), each seed with
  the seen and unseen instruction RoboTwin's ``build_instruction`` draws for it.
  The driver checks their fingerprint (resolved configs plus the task's code)
  against the checkout at connect;
* step budget: the task's ``step_lim`` (``_eval_step_limit.yml``, 400 to 1700
  ``take_action`` calls);
* an episode ends as soon as RoboTwin reports success.

RoboTwin's eval skips a seed whose scene breaks before the first action and moves
to the next one; hiBench's seed lists are fixed, so such an episode fails instead.

Options (``hibench run robotwin -o key=value``):

* ``setting``: ``easy`` (default) or ``hard``;
* ``trials``: episodes per task (100, at most 100);
* ``max_steps``: one step budget for every task (default: each task's own);
* ``root``: the RoboTwin checkout (default ``$ROBOTWIN_ROOT``).

End-effector actions (RoboTwin's ``take_action(..., "ee")``, 16-D, planned by
CuRobo) are not offered yet; RoboTwin's published numbers use joint actions.
"""

from __future__ import annotations

import gzip
import json
from functools import cache
from pathlib import Path
from typing import Any

from hibench.benchmark import Benchmark
from hibench.benchmarks.robotwin.driver import RoboTwinRobot
from hibench.benchmarks.robotwin.tasks import TASKS
from hibench.registry import register_benchmark
from hibench.types import Task

#: Setting -> RoboTwin task config.
SETTINGS = {"easy": "demo_clean", "hard": "demo_randomized"}
#: Setting -> which of a seed's instructions is used (the config's ``eval_instruction``).
INSTRUCTION_KIND = {"easy": "seen", "hard": "unseen"}

#: Episodes per task in RoboTwin's eval (``test_num``), and the length of the seed lists.
TRIALS = 100

_SEEDS_DIR = Path(__file__).parent / "seeds"


@cache
def seed_list(task_config: str) -> dict[str, Any]:
    """The shipped expert-seed list for ``task_config``: task -> fingerprint and episodes.

    Each episode is ``[seed, seen_instruction, unseen_instruction]``.
    """
    with gzip.open(_SEEDS_DIR / f"{task_config}.json.gz", "rt", encoding="utf-8") as f:
        return json.load(f)["tasks"]


@register_benchmark("robotwin")
class RoboTwinBenchmark(Benchmark):
    """RoboTwin 2.0, one setting; options ``setting``, ``trials``, ``max_steps``, ``root``."""

    report_groups = ("setting",)

    def __init__(self, **options: Any) -> None:
        super().__init__(**options)
        self.setting = str(self.options.get("setting", "easy"))
        if self.setting not in SETTINGS:
            raise ValueError(f"setting must be one of {sorted(SETTINGS)}, got {self.setting!r}")
        self.task_config = SETTINGS[self.setting]
        self.trials = int(self.options.get("trials", TRIALS))
        if not 1 <= self.trials <= TRIALS:
            raise ValueError(f"trials must be in 1..{TRIALS} (the seed lists hold {TRIALS})")

    def tasks(self) -> list[Task]:
        override = self.options.get("max_steps")
        return [
            Task(i, name, description,
                 max_steps=int(override) if override is not None else limit,
                 trials=self.trials,
                 tags={"setting": self.setting, "scale": "L2", "interface": "position"})
            for i, (name, limit, description) in enumerate(TASKS)
        ]

    def _entry(self, task: Task) -> dict[str, Any]:
        return seed_list(self.task_config)[task.name]

    def episode_seed(self, task: Task, trial: int) -> int:
        """The ``trial``-th expert-solvable RoboTwin seed of the task (100000 and up)."""
        return int(self._entry(task)["episodes"][trial][0])

    def make_robot(self, task: Task) -> RoboTwinRobot:
        entry = self._entry(task)
        column = 1 if INSTRUCTION_KIND[self.setting] == "seen" else 2
        episodes = [(e[0], e[column]) for e in entry["episodes"][: self.trials]]
        return RoboTwinRobot(task.name, self.task_config, episodes=episodes,
                             root=self.options.get("root"), fingerprint=entry["fingerprint"])
