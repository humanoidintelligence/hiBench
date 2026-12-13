"""``libero_pro``: LIBERO-PRO, LIBERO with perturbed objects, positions, instructions and tasks.

LIBERO-PRO (Zhou et al., 2025, arXiv:2510.03827) re-runs the four LIBERO suites
(spatial, object, goal, 10) under perturbations. Each perturbed suite is named
``<base suite>_<perturbation>``:

* ``object``: objects get a new colour, texture or scale (the paper's "Obj");
* ``swap``: objects start from changed positions (the paper's "Pos");
* ``lan``: the instruction is paraphrased (the paper's "Sem");
* ``task``: a new task and goal in the same scene (the paper's "Task");
* ``with_<object>`` (``libero_goal_with_mug``, ...): an extra mug, yellow book or milk
  carton in the scene.

The paper's fifth perturbation, the environment (``_env``), ships no files at the
pinned commit and is not offered; nor are the ``with_<object>`` suites whose object
asset is missing there (see :mod:`.tasks`).

Protocol: LIBERO's, as LIBERO-PRO's evaluation runs it (openvla-oft's
``run_libero_eval.py`` with the suite name swapped; vla-evaluation-harness's
``libero_pro`` the same):

* tasks: the suite's 10 tasks in LIBERO-PRO's order;
* trials: one per init state, trial ``k`` starting from ``init_states[k]``. That
  is 50 per task, as in the paper, except the ``with_milk`` suites, which ship 10.
  The episode seed is the trial index;
* env seed 7 and 10 settle no-op ticks after each reset, in the driver;
* step budget: the base suite's (spatial 220, object 280, goal 300, 10 520), not
  counting the settle ticks;
* an episode ends as soon as LIBERO reports success (the suite's BDDL goal holds,
  so for ``_task`` the new goal).

Options (``hibench run libero_pro -o key=value``):

* ``suite``: a LIBERO-PRO suite (default ``libero_spatial_object``);
* ``trials``: episodes per task (the task's init-state count);
* ``max_steps``: step budget (the base suite's);
* ``gripper``: ``openness`` (default) or ``raw``, as in ``libero``;
* ``instruction``: which instruction the policy sees. ``filename`` (default) is
  what LIBERO-PRO's evaluation sends: the task's ``language``, from the BDDL file
  name, which LIBERO-PRO leaves unchanged, so ``_lan`` and ``_task`` episodes get
  the *original* instruction. ``bddl`` sends the file's ``(:language ...)``
  (lowercased, as the env reads it), the paraphrase or new task the perturbation
  describes.

Reporting: ``report_groups`` gives the summary per ``base_suite`` and per
``perturbation``.
"""

from __future__ import annotations

from hibench.benchmark import Benchmark
from hibench.benchmarks._gripper import gripper_mode
from hibench.benchmarks.libero.driver import MAX_STEPS
from hibench.benchmarks.libero_pro.driver import (
    INSTRUCTION_SOURCES,
    LiberoProRobot,
    base_suite,
    perturbation,
)
from hibench.benchmarks.libero_pro.tasks import SUITE_TASKS
from hibench.registry import register_benchmark
from hibench.types import Task


@register_benchmark("libero_pro")
class LiberoProBenchmark(Benchmark):
    """One LIBERO-PRO suite; options ``suite``, ``trials``, ``max_steps``, ``gripper``,
    ``instruction``."""

    version = 1
    report_groups = ("base_suite", "perturbation")

    def __init__(self, **options) -> None:
        super().__init__(**options)
        self.suite = str(self.options.get("suite", "libero_spatial_object"))
        if self.suite not in SUITE_TASKS:
            raise ValueError(f"unknown LIBERO-PRO suite {self.suite!r}; "
                             f"one of {sorted(SUITE_TASKS)}")
        self.gripper = gripper_mode(self.options.get("gripper", "openness"))
        self.instruction = str(self.options.get("instruction", "filename"))
        if self.instruction not in INSTRUCTION_SOURCES:
            raise ValueError(f"instruction must be one of {INSTRUCTION_SOURCES}, "
                             f"got {self.instruction!r}")

    def tasks(self) -> list[Task]:
        base = base_suite(self.suite)
        max_steps = int(self.options.get("max_steps", MAX_STEPS[base]))
        tags = {"suite": self.suite, "base_suite": base, "perturbation": perturbation(self.suite),
                "scale": "L2", "interface": "cartesian_delta"}
        tasks = []
        for i, (name, from_name, from_bddl, n_init) in enumerate(SUITE_TASKS[self.suite]):
            trials = int(self.options.get("trials", n_init))
            instruction = from_bddl if self.instruction == "bddl" else from_name
            tasks.append(Task(i, name, instruction, max_steps=max_steps, trials=trials,
                              tags=dict(tags)))
        return tasks

    def episode_seed(self, task: Task, trial: int) -> int:
        """The trial index: the driver starts from ``init_states[trial % n]``."""
        return trial

    def make_robot(self, task: Task) -> LiberoProRobot:
        return LiberoProRobot(suite=self.suite, task_id=task.task_id, gripper=self.gripper,
                              instruction=self.instruction)
