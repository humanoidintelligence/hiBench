"""``locoman``: LocoMan's 36 G1 loco-manipulation tasks in MuJoCo, under SONIC v1.1.

Protocol, following LocoMan's synchronous MuJoCo evaluator at commit ``1ccfdde``
(``eval/sync_eval_mujoco_gr00t/run.py`` and the shared ``eval/sync_eval_mujoco``):

* tasks: the 36 released tasks, six per category (:mod:`.tasks`), with each
  task's annotated prompt;
* trials: 20 per task, trial ``k`` on the fixed scene ``scene_<k>``; the reset
  seed is GR00T's per-scene seed ``42 + (task_index*100 + k)*100000``, which the
  driver maps back to the scene (:func:`~.driver.scene_for_seed`) and a policy
  can use to seed its sampling the way upstream's GR00T server does;
* start: the calibrated dataset stance, then 0.4 s of SONIC standing before the
  first observation; the task clock starts after it;
* step budget: the task's ``eval_timeouts.json`` deadline (``sonic_1_1``) in
  50 Hz control steps, e.g. 13 s = 650 steps;
* an episode ends at the first success, at a checker failure, or when the robot
  has been fallen for 0.5 s;
* metric ``progress``: the task's ordered-subtask score in [0, 1] at the end
  of the episode (upstream's "atomic progress", reported next to success; a
  success scores 1).

Options (``hibench run locoman -o key=value``):

* ``trials``: scenes per task, from ``scene_00`` (default 20);
* ``max_steps``: one step budget for every task (default: each task's deadline);
* ``root``: the LocoMan code checkout (default ``$LOCOMAN_ROOT``);
* ``assets``: the directory with ``data/``, ``mujoco/``, ``sonic/`` (default
  ``$LOCOMAN_ASSETS``, else ``root``);
* ``onnx_threads``: SONIC decoder threads (default 1, upstream's).
"""

from __future__ import annotations

from typing import Any

from hibench.benchmark import Benchmark
from hibench.benchmarks.locoman.driver import CONTROL_DT, SCENES, episode_seed
from hibench.benchmarks.locoman.tasks import TASKS
from hibench.registry import register_benchmark
from hibench.types import Task


@register_benchmark("locoman")
class LocoManBenchmark(Benchmark):
    """LocoMan: Unitree G1 loco-manipulation in MuJoCo under the SONIC v1.1 controller.

    Options ``trials``, ``max_steps``, ``root``, ``assets``, ``onnx_threads``.
    """

    name = "locoman"
    version = 1
    report_groups = ("category",)

    def __init__(self, **options: Any) -> None:
        super().__init__(**options)
        self.trials = int(options.get("trials", SCENES))
        if not 1 <= self.trials <= SCENES:
            raise ValueError(f"trials must be 1-{SCENES} (the fixed scenes), got {self.trials}")
        self.step_override = options.get("max_steps")
        self.root = options.get("root")
        self.assets = options.get("assets")
        self.onnx_threads = int(options.get("onnx_threads", 1))

    def tasks(self) -> list[Task]:
        override = self.step_override
        return [
            Task(task_id=i, name=name, instruction=prompt,
                 max_steps=int(override) if override is not None
                 else round(timeout_s / CONTROL_DT),
                 trials=self.trials,
                 tags={"category": category, "source": source,
                       "scale": "L4", "interface": "motion_latent"})
            for i, (name, source, category, timeout_s, prompt) in enumerate(TASKS)
        ]

    def episode_seed(self, task: Task, trial: int) -> int:
        """GR00T's per-scene seed for ``scene_<trial>``; the driver maps it back to the scene."""
        return episode_seed(task.tags["source"], trial)

    def make_robot(self, task: Task) -> Any:
        from hibench.benchmarks.locoman.driver import LocoManRobot

        return LocoManRobot(task=task.name, source=task.tags["source"],
                            prompt=task.instruction, root=self.root, assets=self.assets,
                            onnx_threads=self.onnx_threads)

    def metrics(self) -> dict[str, bool]:
        return {"progress": True}

    def episode_metrics(self, robot: Any, task: Task, ended: str) -> dict[str, float]:
        return {"progress": 1.0 if robot.success else float(robot.progress)}
