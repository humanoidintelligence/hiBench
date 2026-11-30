"""``egobench``: the Ego Humanoid Manipulation Benchmark (Unitree H1 + Inspire hands, Isaac Lab).

Protocol, following EgoVLA's evaluation (``human_plan/ego_bench_eval/``) and the
EgoVLA paper (arXiv 2507.12440, section 5):

* 12 tasks, 7 short-horizon and 5 long-horizon (:data:`~.tasks.TASKS`);
* 5 rooms x 5 tables. ``seen`` is rooms 1-3 with table 1 (the demonstration
  backgrounds), 3 start poses x 3 repeats each: 27 rollouts per task.
  ``unseen`` is the other 22, 3 start poses x 1: 66 rollouts per task;
* object placements from EgoVLA's per-task shuffled ``randomize_idx`` list
  (the first 100 were for training), start poses from the first frame of
  fixed demonstrations, reached in 100 warm-up ticks outside the budget;
* step budget per task (300-900 at 30 Hz, EgoVLA ``TASK_MAX_HORIZON``);
* an episode ends as soon as the env reports success.

A hiBench task is one EgoBench task in one background (the scene's textures
are fixed when it is built), so ``seen`` has 36 tasks of 9 trials and
``unseen`` 264 tasks of 3. Each carries ``tags`` ``task`` / ``room`` /
``table`` / ``horizon`` for pooling per EgoBench task. Isaac Sim starts one app
per process and rebuilding a scene in it is fragile, so run a few tasks per
process (``--tasks``) and pool the results with ``hibench merge``.

Options (``hibench run egobench -o key=value``):

* ``split``: ``seen`` (default) or ``unseen``;
* ``trials``: rollouts per background (the split's 9 or 3; at most that);
* ``max_steps``: step budget (each task's, above);
* ``cameras``: comma-separated cameras to render (``main``; also ``left_eye``,
  ``right_eye``, ``left_wrist``, ``right_wrist``);
* ``device``: simulation device (``cuda:0``).
"""

from __future__ import annotations

from hibench.benchmark import Benchmark
from hibench.benchmarks.egobench.tasks import (
    INSTRUCTIONS,
    LONG_HORIZON,
    MAX_STEPS,
    SPLITS,
    TASKS,
)
from hibench.registry import register_benchmark
from hibench.types import Task


@register_benchmark("egobench")
class EgoBenchBenchmark(Benchmark):
    """EgoBench in one split; options ``split``, ``trials``, ``max_steps``, ``cameras``, ``device``."""

    #: Per EgoBench task (pooled over backgrounds) and short / long horizon, as the paper reports.
    report_groups = ("task", "horizon")

    def __init__(self, **options) -> None:
        super().__init__(**options)
        self.split = str(self.options.get("split", "seen"))
        if self.split not in SPLITS:
            raise ValueError(f"split must be one of {sorted(SPLITS)}, got {self.split!r}")
        backgrounds, episodes, repeats = SPLITS[self.split]
        self.backgrounds = backgrounds
        self.per_background = episodes * repeats
        cams = self.options.get("cameras", "main")
        self.cameras = tuple(c for c in (cams.split(",") if isinstance(cams, str) else cams) if c)
        self.device = str(self.options.get("device", "cuda:0"))

    def tasks(self) -> list[Task]:
        trials = int(self.options.get("trials", self.per_background))
        if not 0 < trials <= self.per_background:
            raise ValueError(f"trials must be 1-{self.per_background} for the {self.split} split")
        out = []
        for name in TASKS:
            steps = int(self.options.get("max_steps", MAX_STEPS[name]))
            for room, table in self.backgrounds:
                out.append(Task(
                    len(out), f"{name}/room{room}-table{table}", INSTRUCTIONS[name],
                    max_steps=steps, trials=trials,
                    tags={"task": name, "room": str(room), "table": str(table),
                          "split": self.split,
                          "horizon": "long" if name in LONG_HORIZON else "short",
                          "scale": "L2", "interface": "cartesian"},
                ))
        return out

    def episode_seed(self, task: Task, trial: int) -> int:
        """The trial index: rollout ``trial`` of the background's schedule."""
        return trial

    def make_robot(self, task: Task):
        from hibench.benchmarks.egobench.driver import EgoBenchRobot

        return EgoBenchRobot(task=task.tags["task"], split=self.split,
                             room=int(task.tags["room"]), table=int(task.tags["table"]),
                             cameras=self.cameras, device=self.device)
