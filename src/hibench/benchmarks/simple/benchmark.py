"""SIMPLE G1 whole-body Teleop suite, as SIMPLE's ``eval-decoupled-wbc`` client runs it.

Protocol (SIMPLE 5d6c6a8, ``src/simple/cli/eval_decoupled_wbc.py`` with
``--data-format=lerobot``, as ``scripts/launch_psi0_eval_pair.sh`` launches it):

* 12 tasks (:mod:`.tasks`), one DR level per run (``-o level=``, default
  ``dr-level-0``). Trial ``k`` is episode ``k`` of the level's eval data
  (``USC-PSI-Lab/SIMPLE-eval``), which fixes the whole scene; 10 per task.
* Budget: the task's ``max_episode_steps`` (800 / 1000 / 1200, CloseDoor 450)
  control steps at 50 Hz, after up to 300 stabilisation steps that do not count
  (upstream steps them on the unwrapped env, outside its ``TimeLimit``).
* Success: SIMPLE's ``check_success`` (task reward >= threshold) on any step;
  the episode ends there. The threshold is each task's own (``-o success=task``,
  default), which is what the upstream CLI uses when no ``--success-criteria``
  is given; ``-o success=0.5`` (any number) applies one threshold to every task,
  as ``--success-criteria`` does. The choice is in the run's spec (options).
* Rendering: Isaac Sim, ``-o isaac_render=on-query`` (default, as the launch
  script) or ``always``. Both give the policy the same Isaac images for every
  observation it asks for.

Not reproduced: upstream's 50 "trailing" steps after a success (only for the
video; the result is taken before them) and its wall-clock pacing (this driver
runs the WBC on simulated time, see :mod:`.driver`). No fall check: SIMPLE has none.
"""

from __future__ import annotations

from typing import Any

from hirobot import Robot

from hibench.benchmark import Benchmark
from hibench.benchmarks.simple.tasks import EPISODES, LEVELS, TASKS
from hibench.registry import register_benchmark
from hibench.types import Task


def _threshold(value: Any) -> float | None:
    """``-o success=``: ``"task"`` -> ``None`` (each task's own), a number -> that number."""
    if value == "task":
        return None
    if isinstance(value, bool):
        raise TypeError("success must be 'task' or a number")
    try:
        return float(value)
    except (TypeError, ValueError):
        raise ValueError(f"success must be 'task' or a number, got {value!r}") from None


@register_benchmark("simple")
class SimpleBenchmark(Benchmark):
    """SIMPLE (USC PSI Lab): Unitree G1 loco-manipulation with the SONIC whole-body controller.

    Options:
        level: DR level of the eval data: ``dr-level-0`` (default), ``dr-level-1``,
            ``dr-level-2``, ``dr-level-hard``.
        success: ``"task"`` (default, the task's own threshold) or a number.
        trials: Episodes per task (default 10, all of the level's eval data).
        max_steps: Overrides every task's budget.
        isaac_render: ``on-query`` (default) or ``always``.
        sim_mode: ``mujoco_isaac`` (default, published) or ``mujoco`` (MuJoCo images).
        data_dir: Eval data root (default ``<SIMPLE>/data/SIMPLE-eval``).
    """

    name = "simple"
    version = 1
    report_groups = ("level",)

    def __init__(self, **options: Any) -> None:
        super().__init__(**options)
        self.level = str(options.get("level", "dr-level-0"))
        if self.level not in LEVELS:
            raise ValueError(f"level must be one of {LEVELS}, got {self.level!r}")
        self.success = _threshold(options.get("success", "task"))
        self.trials = int(options.get("trials", EPISODES))
        if not 1 <= self.trials <= EPISODES:
            raise ValueError(f"trials must be 1..{EPISODES} (eval episodes per level)")
        self.step_override = options.get("max_steps")
        self.isaac_render = str(options.get("isaac_render", "on-query"))
        self.sim_mode = str(options.get("sim_mode", "mujoco_isaac"))
        self.data_dir = options.get("data_dir")

    def tasks(self) -> list[Task]:
        return [
            Task(
                task_id=i,
                name=t.env_id[len("G1Wholebody"):-len("Teleop-v0")],
                instruction=t.instruction,
                max_steps=int(self.step_override or t.max_steps),
                trials=self.trials,
                tags={"env_id": t.env_id, "level": self.level,
                      "success": str(t.success if self.success is None else self.success),
                      "scale": "L4", "interface": "position+base_velocity"},
            )
            for i, t in enumerate(TASKS)
        ]

    def make_robot(self, task: Task) -> Robot:
        from hibench.benchmarks.simple.driver import SimpleRobot

        return SimpleRobot(
            env_id=task.tags["env_id"],
            level=self.level,
            data_dir=self.data_dir,
            success_criteria=self.success,
            isaac_render=self.isaac_render,
            sim_mode=self.sim_mode,
        )

    def metrics(self) -> dict[str, bool]:
        return {"stabilize_steps": False}

    def episode_metrics(self, robot: Robot, task: Task, ended: str) -> dict[str, float]:
        return {"stabilize_steps": float(robot.stabilize_steps)}  # type: ignore[attr-defined]
