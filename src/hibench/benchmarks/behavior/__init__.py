"""BEHAVIOR Challenge 2026: the benchmark (:mod:`.benchmark`) and its OmniGibson driver (:mod:`.driver`).

Importing this package needs no OmniGibson; the driver imports it in
:meth:`~.driver.BehaviorBackend.connect`.
"""

from hibench.benchmarks._gripper import GRIPPER_MODES
from hibench.benchmarks.behavior.benchmark import (
    DEFAULT_INSTANCES,
    INTERFACE,
    SCALE,
    BehaviorBenchmark,
    parse_instances,
)
from hibench.benchmarks.behavior.driver import (
    ACTION_DIM,
    JOINTS,
    PROPRIO_DIM,
    WRAPPERS,
    BehaviorRobot,
    behavior_embodiment,
    gripper_opening,
    to_env_gripper,
)
from hibench.benchmarks.behavior.tasks import CONTROL_HZ, TASK_INDEX, TASKS, instance_id

__all__ = [
    "ACTION_DIM",
    "CONTROL_HZ",
    "DEFAULT_INSTANCES",
    "GRIPPER_MODES",
    "INTERFACE",
    "JOINTS",
    "PROPRIO_DIM",
    "SCALE",
    "TASKS",
    "TASK_INDEX",
    "WRAPPERS",
    "BehaviorBenchmark",
    "BehaviorRobot",
    "behavior_embodiment",
    "gripper_opening",
    "instance_id",
    "parse_instances",
    "to_env_gripper",
]
