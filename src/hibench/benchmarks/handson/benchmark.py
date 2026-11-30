"""``handson``: HandsOn, 66 bimanual dexterous tasks (ROKAE AR5 + Wuji Hand, Isaac Sim 5.1).

Protocol, following HandsOn's frozen leaderboard protocol ``handson-eval-v1``
(TsinghuaC3I/HandsOn commit ``c2d39af``, MIT; ``leaderboard/README.md`` and
``handson/handson/evaluation/leaderboard.py``):

* tasks: the 66 released tasks, Core-50 (``t01``..``t50``, with demos and
  execution tests) and Transfer-16 (``eval_*``, evaluation-only: 6 compositional,
  3 deformable, 7 generalization);
* trials: the ``multi_task`` track plans Core-50 x 100 and Transfer-16 x 50
  (5,800 trials). ``-o trials=N`` caps trials per task for a cheaper run;
* seeds: trial ``k`` uses HandsOn's public seed
  ``sha256(["handson-eval-v1","public",task,k])`` (``tasks.public_seed``), which
  selects the task setting, reset layout, camera jitter, goal and instruction;
* step budget: each task's frozen 3xP75 budget from ``budgets.json`` (222..7200
  control steps at 30 Hz; the three deformable Transfer tasks use native
  duration);
* an episode ends as soon as the native checker reports ``info['succeed']``;
* metric ``success`` (task-macro). HandsOn reports Core-50, Transfer-16 and the
  66-task Overall mean ``(50*Core + 16*Transfer)/66``; group by the ``suite``
  tag and pool with ``hibench merge``.

Each HandsOn env starts its own Isaac Sim app, and closing it ends the process,
so run one task per process (``--tasks N``; its trials reuse the app) and pool
with ``hibench merge``.

Options (``hibench run handson -o key=value``):

* ``split``: ``all`` (default, 66), ``core`` (50) or ``transfer`` (16);
* ``trials``: trials per task (default 100 core / 50 transfer; at most 100);
* ``max_steps``: one step budget for every task (default: each task's 3xP75);
* ``cameras``: comma-separated views (``front,wrist_left,wrist_right``);
* ``device``: Isaac Sim device (``cuda:0``).
"""

from __future__ import annotations

from typing import Any

from hirobot import ControlMode

from hibench.benchmark import Benchmark
from hibench.benchmarks.handson.tasks import TASKS, TRACKS
from hibench.registry import register_benchmark
from hibench.types import Task

_SPLITS = ("all", "core", "transfer")
#: multi_task planned trials per suite (handson-eval-v1).
_TRIALS = TRACKS["multi_task"]


@register_benchmark("handson")
class HandsOnBenchmark(Benchmark):
    """HandsOn; options ``split``, ``trials``, ``max_steps``, ``cameras``, ``device``."""

    version = 1
    #: Core-50 vs Transfer-16 (the paper's two headline scores), and the finer
    #: Transfer category (compositional / deformable / generalization).
    report_groups = ("suite", "category")

    def __init__(self, **options: Any) -> None:
        super().__init__(**options)
        self.split = str(self.options.get("split", "all"))
        if self.split not in _SPLITS:
            raise ValueError(f"split must be one of {_SPLITS}, got {self.split!r}")
        trials = self.options.get("trials")
        self.trials = int(trials) if trials is not None else None
        if self.trials is not None and not 0 < self.trials <= 100:
            raise ValueError(f"trials must be 1-100, got {self.trials}")
        cams = self.options.get("cameras", "front,wrist_left,wrist_right")
        self.cameras = tuple(c for c in (cams.split(",") if isinstance(cams, str) else cams) if c)
        self.device = str(self.options.get("device", "cuda:0"))

    def tasks(self) -> list[Task]:
        override = self.options.get("max_steps")
        out: list[Task] = []
        for t in TASKS:
            if self.split != "all" and t.split != self.split:
                continue
            planned = _TRIALS[t.split]
            trials = self.trials if self.trials is not None else planned
            out.append(Task(
                len(out), t.name, t.prompt,
                max_steps=int(override) if override is not None else t.steps,
                trials=min(trials, planned),
                tags={"suite": t.split, "category": t.category,
                      "scale": "L2", "interface": ControlMode.CARTESIAN.value},
            ))
        return out

    def episode_seed(self, task: Task, trial: int) -> int:
        """HandsOn's public ``handson-eval-v1`` seed for this ``(task, trial)``."""
        from hibench.benchmarks.handson.tasks import public_seed

        return public_seed(task.name, trial)

    def make_robot(self, task: Task):
        from hibench.benchmarks.handson.driver import HandsOnRobot

        return HandsOnRobot(task.name, cameras=self.cameras, device=self.device,
                            instruction=task.instruction, max_steps=task.max_steps)

    def metrics(self) -> dict[str, bool]:
        return {"success": True}
