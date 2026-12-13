"""``libero_plus``: LIBERO-Plus, LIBERO's 40 tasks under seven perturbation axes.

LIBERO-Plus ("In-depth Robustness Analysis for Vision-Language-Action Models",
arXiv 2510.13626; https://github.com/sylvestf/LIBERO-plus at 4976dc3) replaces the
tasks of ``libero_spatial`` / ``_object`` / ``_goal`` / ``_10`` with 10,030 perturbed
variants: objects layout, camera viewpoints, robot initial states, language
instructions, light conditions, background textures and sensor noise, each with a
difficulty level 1-5.

Protocol. The fork ships no eval script; its README says to run LIBERO's eval
unchanged with ``num_trials_per_task`` 1 instead of 50. So, as in hiBench's
``libero`` (openpi's LIBERO client) and vla-evaluation-harness
(``configs/benchmarks/libero_plus/all.yaml`` at b04a26b):

* tasks: every variant of the four suites, in the fork's task order 0, numbered
  across suites (spatial 0-2401, object 2402-4919, goal 4920-7510, 10 7511-10029);
* trials: 1 per variant, trial ``k`` starting from the variant's
  ``init_states[k % n]`` (the episode seed is the trial index);
* env seed 7 and 10 settle no-op ticks after each reset, in the driver;
* step budget per suite (spatial 220, object 280, goal 300, 10 520), LIBERO's;
* the instruction is the fork's ``task.language``, which for every axis but
  language keeps the variant's suffix (``"... on the plate table 1"``); that is what
  a LIBERO eval client sends the model, here and in vla-evaluation-harness;
* an episode ends as soon as LIBERO reports success.

The paper reports success per category and in total, which ``report_groups``
gives (``category``), next to ``suite`` and ``level``.

Options (``hibench run libero_plus -o key=value``):

* ``suite``: ``all`` (default, the four suites) or one of ``libero_spatial``,
  ``libero_object``, ``libero_goal``, ``libero_10``;
* ``category``: keep one perturbation axis (as named in
  :data:`~hibench.benchmarks.libero_plus.tasks.CATEGORIES`);
* ``level``: keep one difficulty level (1-5);
* ``trials``, ``max_steps``, ``gripper``: as in ``libero``.

Filters keep the task ids of the full list, so a variant has one id whatever the
filter (``hibench tasks libero_plus -o category=...`` lists them).
"""

from __future__ import annotations

from hibench.benchmark import Benchmark
from hibench.benchmarks._gripper import gripper_mode
from hibench.benchmarks.libero.driver import MAX_STEPS
from hibench.benchmarks.libero_plus.driver import SUITES, LiberoPlusRobot
from hibench.benchmarks.libero_plus.tasks import CATEGORIES, suite_variants
from hibench.registry import register_benchmark
from hibench.types import Task

#: Episodes per variant: LIBERO-Plus's README (``num_trials_per_task`` 1).
TRIALS = 1


@register_benchmark("libero_plus")
class LiberoPlusBenchmark(Benchmark):
    """LIBERO-Plus; options ``suite``, ``category``, ``level``, ``trials``, ``max_steps``,
    ``gripper``."""

    version = 1
    report_groups = ("category", "suite", "level")

    def __init__(self, **options) -> None:
        super().__init__(**options)
        suite = str(self.options.get("suite", "all"))
        if suite != "all" and suite not in SUITES:
            raise ValueError(f"unknown LIBERO-Plus suite {suite!r}; 'all' or one of {SUITES}")
        self.suites = SUITES if suite == "all" else (suite,)
        self.category = self.options.get("category")
        if self.category is not None and self.category not in CATEGORIES:
            raise ValueError(f"unknown LIBERO-Plus category {self.category!r}; one of {CATEGORIES}")
        level = self.options.get("level")
        self.level = None if level is None else int(level)
        self.gripper = gripper_mode(self.options.get("gripper", "openness"))
        self._index: dict[int, tuple[str, int]] = {}

    def tasks(self) -> list[Task]:
        trials = int(self.options.get("trials", TRIALS))
        budget = self.options.get("max_steps")
        out, tid = [], 0
        variants = suite_variants()
        for suite in SUITES:  # fixed order: the ids must not depend on the file
            for i, (name, instruction, category, level) in enumerate(variants[suite]):
                task_id, tid = tid, tid + 1
                if suite not in self.suites:
                    continue
                if self.category is not None and category != self.category:
                    continue
                if self.level is not None and level != self.level:
                    continue
                self._index[task_id] = (suite, i)
                out.append(Task(
                    task_id, name, instruction,
                    max_steps=int(budget) if budget is not None else MAX_STEPS[suite],
                    trials=trials,
                    tags={"suite": suite, "category": category,
                          "level": "unknown" if level is None else f"L{level}",
                          "scale": "L2", "interface": "cartesian_delta"}))
        return out

    def episode_seed(self, task: Task, trial: int) -> int:
        """The trial index: the driver starts from ``init_states[trial % n]``."""
        return trial

    def make_robot(self, task: Task) -> LiberoPlusRobot:
        if task.task_id not in self._index:
            self.tasks()
        suite, index = self._index[task.task_id]
        return LiberoPlusRobot(suite=suite, task_id=index, gripper=self.gripper)
