"""``bigym``: BiGym 2.0's 20 humanoid household tasks (Unitree G1 + frozen GR00T-WBC, MuJoCo).

Protocol, following BiGym 2.0's frozen evaluation protocol
(``bigym/loco/eval/protocol.py`` and ``eval/runner.py`` at BiGym2 ``db8c137``;
arXiv 2610.07594, Sec. "Evaluation protocol"):

* tasks: the 20 benchmark tasks, the ``data_derived`` entries of
  ``bigym/loco/tasks.py`` (:mod:`.tasks`); each runs in its official
  configuration (``bigym.loco.make(task)``);
* trials: 100 per task; trial ``i`` resets with seed ``620000 + i``
  (``EVAL_SEED_BASE``). ``dishwasher_close`` resets to one fixed state whatever
  the seed (the paper says so; upstream does too);
* step budget: the task's ``episode_length`` / 10 control steps at 50 Hz
  (700 to 8750), after BiGym's 200-step controller warmup, which does not count;
* success: BiGym's ``is_success``: the task's success held for 1 s and the
  robot never fell. Success ends the episode; a fall does not;
* metric ``fell``: the controller's fall latch, per episode (lower is better).

The paper reports a run as the mean over its last five checkpoints and three
training runs; that aggregation is the policy side's, not the suite's.

Options (``hibench run bigym -o key=value``):

* ``trials``: episodes per task (default 100);
* ``max_steps``: one step budget for every task (default: each task's own);
* ``resolution``: camera side in pixels (default 84, the official value). Other
  values are BiGym's ``camera_shape`` override and make a run unofficial; the
  paper's pi0.5 used a 224x224 view of the same cameras.
"""

from __future__ import annotations

from typing import Any

from hibench.benchmark import Benchmark
from hibench.benchmarks.bigym.driver import BiGymRobot
from hibench.benchmarks.bigym.tasks import TASKS
from hibench.registry import register_benchmark
from hibench.types import Task

#: First evaluation seed (``bigym.loco.eval.protocol.EVAL_SEED_BASE``).
SEED_BASE = 620000
#: Episodes per task (``EVAL_EPISODES``).
TRIALS = 100


@register_benchmark("bigym")
class BiGymBenchmark(Benchmark):
    """BiGym 2.0, the 20 benchmark tasks; options ``trials``, ``max_steps``, ``resolution``."""

    version = 1
    report_groups = ("torso_pitch",)

    def __init__(self, **options: Any) -> None:
        super().__init__(**options)
        self.trials = int(self.options.get("trials", TRIALS))
        if self.trials < 1:
            raise ValueError(f"trials must be at least 1, got {self.trials}")

    def tasks(self) -> list[Task]:
        override = self.options.get("max_steps")
        return [
            Task(i, name, instruction,
                 max_steps=int(override) if override is not None else budget,
                 trials=self.trials,
                 tags={"torso_pitch": pitch, "scale": "L4",
                       "interface": "position+base_velocity"})
            for i, (name, budget, pitch, instruction) in enumerate(TASKS)
        ]

    def make_robot(self, task: Task) -> BiGymRobot:
        return BiGymRobot(task.name, resolution=int(self.options.get("resolution", 84)))

    def episode_seed(self, task: Task, trial: int) -> int:
        return SEED_BASE + trial

    def metrics(self) -> dict[str, bool]:
        return {"fell": False}

    def episode_metrics(self, robot: Any, task: Task, ended: str) -> dict[str, float]:
        return {"fell": float(robot.episode_fell())}
