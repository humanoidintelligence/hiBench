"""``robocasa365``: RoboCasa365's 50 ``target50`` mobile-manipulation kitchen tasks.

RoboCasa365 is the v1 successor to RoboCasa v0.2: one Franka Panda on an Omron
mobile base (``PandaOmron``) in procedurally generated kitchens, 365 tasks in all.
This suite is the 50-task ``target50`` set the RoboCasa365 leaderboard scores,
split 18 / 16 / 16 into ``atomic_seen`` (single-stage), ``composite_seen`` and
``composite_unseen`` (multi-stage).

Protocol, following RoboCasa365's own eval (the ``openpi`` fork's
``examples/robocasa/main.py`` in ``robocasa-benchmark/openpi``, with ``robocasa``
at commit ``e1e5355``):

* tasks: the 50 ``target50`` tasks (``robocasa``'s ``TARGET_TASKS``), one hiBench
  task each, ordered atomic_seen, composite_seen, composite_unseen;
* split: ``pretrain`` (the eval's default), i.e. held-out-free layouts and object
  instances;
* trials: 50 episodes per task (``num_trials`` default);
* step budget: the task's registry horizon (``get_task_horizon``, 450-4350 control
  steps at 20 Hz); the env never terminates on its own (``ignore_done``), so an
  episode runs to the horizon or to the first step ``env._check_success()`` holds;
* seeding: episode ``k`` uses seed ``k`` (``episode_seed`` default); the driver
  builds a fresh env per episode seeded by it, so the scene is reproducible across
  split/resumed runs (``driver.py`` for why ``gym.make(seed=)`` rather than
  ``env.reset(seed=)``). This differs from the openpi eval, which seeds ``np.random``
  once (``seed=7``) and resets order-dependently.
* metric: ``success`` alone (RoboCasa365 reports per-split success rates and their
  mean); ``report_groups=("split",)`` averages each split when all its tasks ran.

Options (``hibench run robocasa365 -o key=value``):

* ``trials``: episodes per task (default 50);
* ``max_steps``: one step budget for every task (default: each task's registry horizon);
* ``split``: ``pretrain`` (default), ``target`` or ``all``;
* ``gripper``: ``openness`` (default) or ``raw``;
* ``task_names``: comma-separated subset of task names (default: all 50);
* ``resolution``: camera square size (default 256).
"""

from __future__ import annotations

from typing import Any

from hirobot import ControlMode

from hibench.benchmark import Benchmark
from hibench.benchmarks._gripper import gripper_mode
from hibench.benchmarks.robocasa365.driver import RoboCasa365Robot
from hibench.benchmarks.robocasa365.tasks import TASK_INDEX, TASKS
from hibench.registry import register_benchmark
from hibench.types import Task

#: Default episodes per task (openpi eval ``num_trials``).
TRIALS = 50

#: RoboCasa365's control interface: arm Cartesian delta + base velocity + torso.
INTERFACE = f"{ControlMode.CARTESIAN_DELTA.value}+{ControlMode.BASE_VELOCITY.value}"

#: RoboCasa365 is mobile loco-manipulation within a local workspace: L4.
SCALE = "L4"


def _task_names_option(value: Any) -> list[str]:
    names = [n.strip() for n in str(value).split(",") if n.strip()]
    unknown = [n for n in names if n not in TASK_INDEX]
    if unknown:
        raise ValueError(f"unknown RoboCasa365 task(s) {unknown}; known: {sorted(TASK_INDEX)}")
    return names


@register_benchmark("robocasa365")
class RoboCasa365Benchmark(Benchmark):
    """RoboCasa365 ``target50``; options ``trials``, ``max_steps``, ``split``, ``gripper``,
    ``task_names``, ``resolution``."""

    version = 1
    report_groups = ("split",)

    def __init__(self, **options: Any) -> None:
        super().__init__(**options)
        trials = self.options.get("trials")
        self.trials = int(trials) if trials is not None else TRIALS
        if self.trials < 1:
            raise ValueError(f"trials must be at least 1, got {self.trials}")
        self.split = str(self.options.get("split", "pretrain"))
        if self.split not in ("pretrain", "target", "all"):
            raise ValueError(f"split must be pretrain, target or all, got {self.split!r}")
        self.gripper = gripper_mode(self.options.get("gripper", "openness"))
        self.resolution = int(self.options.get("resolution", 256))
        names = self.options.get("task_names")
        self.task_names = _task_names_option(names) if names is not None else None

    def tasks(self) -> list[Task]:
        override = self.options.get("max_steps")
        wanted = set(self.task_names) if self.task_names is not None else None
        tasks = []
        for i, (name, split, horizon, instruction) in enumerate(TASKS):
            if wanted is not None and name not in wanted:
                continue
            tasks.append(Task(
                task_id=i, name=name, instruction=instruction,
                max_steps=int(override) if override is not None else horizon,
                trials=self.trials,
                tags={"split": split, "scale": SCALE, "interface": INTERFACE},
            ))
        return tasks

    def make_robot(self, task: Task) -> RoboCasa365Robot:
        return RoboCasa365Robot(task.name, split=self.split, gripper=self.gripper,
                                resolution=self.resolution)

    def metrics(self) -> dict[str, bool]:
        # Lower is better: 1 when MuJoCo went unstable and the episode ended a failure.
        return {"sim_fault": False}

    def episode_metrics(self, robot: Any, task: Task, ended: str) -> dict[str, float]:
        return {"sim_fault": float(getattr(robot, "sim_fault", None) is not None)}
