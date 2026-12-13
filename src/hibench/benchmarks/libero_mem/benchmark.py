"""``libero_mem``: LIBERO-Mem, 10 memory-dependent manipulation tasks (Franka Panda, robosuite 1.4).

Protocol, following LIBERO-Mem's own eval (``scripts/mem_6_run_evaluation_env_pred.py``
at commit ``0eee0de``, the paper's "official step budgets"):

* tasks: the 10 ``libero_mem`` tasks in LIBERO-Mem's order;
* trials: 20 per task. ``split=seen`` (default) starts trial ``k`` from init state
  ``k`` (demos 1-20, whose demonstrations are in the training data); ``split=unseen``
  from init state ``100 + k`` (demos 101-120, held out);
* env seed 0 and 20 settle no-op ticks after each reset, in the driver;
* step budget per task, ``TASK_LENGTHS`` (200 to 675), not counting the settle ticks;
* the episode runs the full budget: success is judged at the end (LIBERO-Mem's
  subgoal tracker still holds the final goal, not overshot), so ``stop_on_success``
  is off;
* ``tiered_success`` (higher is better): the fraction of the task's ordered subgoals
  reached, 1.0 on success, which the paper reports next to task success.

Differences from LIBERO-Mem's eval, all in the docs page:

* upstream runs ``max(TASK_LENGTHS[task], len(demo) + 20)`` actions per episode, the
  demo being that init state's recorded demonstration; the budget here is
  ``TASK_LENGTHS`` alone, so it does not depend on demonstration data;
* upstream's policy loop binarises the gripper to ``sign(2g - 1)`` itself; here the
  policy sends its own gripper value (``gripper=raw`` for LIBERO's ``[-1, 1]``).

Differences from the vla-eval bridge (``hibench run vla_eval -o suite=libero_mem``):
that one follows vla-evaluation-harness (seed 7, 10 settle ticks, 50 trials over init
states 0-49, a 1000-step budget, stop at first success, LIBERO's 180-degree image
rotation); this one follows LIBERO-Mem.

Options (``hibench run libero_mem -o key=value``):

* ``split``: ``seen`` (default) or ``unseen``;
* ``trials``: episodes per task (20, at most 20 per split);
* ``max_steps``: step budget (the task's, above);
* ``gripper``: ``openness`` (default, hiRobot's ``[0, 1]``, 0 closed) or ``raw``
  (LIBERO's ``[-1, 1]``, -1 open);
* ``image_flip``: ``vflip`` (default, LIBERO-Mem's) or ``rot180`` (LIBERO's).
"""

from __future__ import annotations

from hibench.benchmark import Benchmark
from hibench.benchmarks._gripper import gripper_mode
from hibench.benchmarks.libero_mem.driver import IMAGE_FLIPS, LiberoMemRobot
from hibench.benchmarks.libero_mem.tasks import TASKS
from hibench.registry import register_benchmark
from hibench.types import Task

#: Episodes per task and split in LIBERO-Mem's eval (``--eval_runs 20``).
TRIALS = 20

#: First init state of each split: demos 1-20 are seen, 101-120 unseen.
SPLIT_OFFSET = {"seen": 0, "unseen": 100}


@register_benchmark("libero_mem")
class LiberoMemBenchmark(Benchmark):
    """LIBERO-Mem; options ``split``, ``trials``, ``max_steps``, ``gripper``, ``image_flip``."""

    stop_on_success = False
    report_groups = ("memory",)

    def __init__(self, **options) -> None:
        super().__init__(**options)
        self.split = str(self.options.get("split", "seen"))
        if self.split not in SPLIT_OFFSET:
            raise ValueError(f"unknown LIBERO-Mem split {self.split!r}; one of "
                             f"{sorted(SPLIT_OFFSET)}")
        trials = int(self.options.get("trials", TRIALS))
        if not 1 <= trials <= TRIALS:
            raise ValueError(f"LIBERO-Mem has {TRIALS} init states per split, got trials={trials}")
        self.gripper = gripper_mode(self.options.get("gripper", "openness"))
        self.image_flip = str(self.options.get("image_flip", "vflip"))
        if self.image_flip not in IMAGE_FLIPS:
            raise ValueError(f"image_flip must be one of {IMAGE_FLIPS}, got {self.image_flip!r}")

    def tasks(self) -> list[Task]:
        trials = int(self.options.get("trials", TRIALS))
        override = self.options.get("max_steps")
        return [
            Task(i, name, instruction,
                 max_steps=int(override) if override is not None else budget, trials=trials,
                 tags={"suite": "libero_mem", "split": self.split, "memory": memory,
                       "scale": "L2", "interface": "cartesian_delta"})
            for i, (name, instruction, budget, _, memory) in enumerate(TASKS)
        ]

    def episode_seed(self, task: Task, trial: int) -> int:
        """The init-state index: ``trial`` (seen) or ``100 + trial`` (unseen)."""
        return SPLIT_OFFSET[self.split] + trial

    def make_robot(self, task: Task) -> LiberoMemRobot:
        return LiberoMemRobot(task_id=task.task_id, gripper=self.gripper,
                              image_flip=self.image_flip)

    def judge(self, robot, task: Task, ended: str) -> bool:
        """Whether the goal holds after the last step, not whether it ever held."""
        return bool(robot.goal_holds)

    def metrics(self) -> dict[str, bool]:
        return {"tiered_success": True}

    def episode_metrics(self, robot, task: Task, ended: str) -> dict[str, float]:
        return {"tiered_success": float(robot.tiered_success)}
