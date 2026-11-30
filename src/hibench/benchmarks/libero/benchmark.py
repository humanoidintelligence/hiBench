"""``libero``: the LIBERO manipulation suites (Franka Panda in robosuite 1.4).

Protocol, following openpi's LIBERO eval client (``examples/libero/main.py``),
which the published pi0 / pi0.5 LIBERO numbers come from:

* tasks: the suite's tasks in LIBERO's order (task order 0), 10 per suite and
  90 in ``libero_90``;
* trials: 50 per task, trial ``k`` starting from ``init_states[k % 50]``
  (the episode seed is the trial index);
* env seed 7 and 10 settle no-op ticks after each reset, in the driver;
* step budget per suite (spatial 220, object 280, goal 300, 10 520, 90 400),
  not counting the settle ticks;
* an episode ends as soon as LIBERO reports success.

Options (``hibench run libero -o key=value``):

* ``suite``: ``libero_spatial`` (default), ``libero_object``, ``libero_goal``,
  ``libero_10`` or ``libero_90``;
* ``trials``: episodes per task (50);
* ``max_steps``: step budget (the suite's, above);
* ``gripper``: how the policy's ``Action.gripper`` is read. ``openness``
  (default) is hiRobot's opening in ``[0, 1]`` (0 closed, 1 open); ``raw``
  is LIBERO's own ``[-1, 1]`` (-1 open, +1 closed), what policies trained on
  LIBERO data emit unconverted.
"""

from __future__ import annotations

from hibench.benchmark import Benchmark
from hibench.benchmarks._gripper import gripper_mode
from hibench.benchmarks.libero.driver import MAX_STEPS, LiberoRobot
from hibench.benchmarks.libero.tasks import SUITE_TASKS
from hibench.registry import register_benchmark
from hibench.types import Task

#: Episodes per task in the reference eval; LIBERO ships 50 init states per task.
TRIALS = 50


@register_benchmark("libero")
class LiberoBenchmark(Benchmark):
    """One LIBERO suite; options ``suite``, ``trials``, ``max_steps``, ``gripper``."""

    def __init__(self, **options) -> None:
        super().__init__(**options)
        self.suite = str(self.options.get("suite", "libero_spatial"))
        if self.suite not in SUITE_TASKS:
            raise ValueError(f"unknown LIBERO suite {self.suite!r}; one of {sorted(SUITE_TASKS)}")
        self.gripper = gripper_mode(self.options.get("gripper", "openness"))

    def tasks(self) -> list[Task]:
        trials = int(self.options.get("trials", TRIALS))
        max_steps = int(self.options.get("max_steps", MAX_STEPS[self.suite]))
        return [
            Task(i, name, instruction, max_steps=max_steps, trials=trials,
                 tags={"suite": self.suite, "scale": "L2", "interface": "cartesian_delta"})
            for i, (name, instruction) in enumerate(SUITE_TASKS[self.suite])
        ]

    def episode_seed(self, task: Task, trial: int) -> int:
        """The trial index: the driver starts from ``init_states[trial % 50]``."""
        return trial

    def make_robot(self, task: Task) -> LiberoRobot:
        return LiberoRobot(suite=self.suite, task_id=task.task_id, gripper=self.gripper)
