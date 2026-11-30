"""VLA-Arena: the benchmark (protocol) and its robosuite driver.

Importing this package needs neither VLA-Arena nor robosuite; the driver
imports them in ``connect``.
"""

from hibench.benchmarks.vla_arena.benchmark import (
    MAX_STEPS,
    TRIALS,
    VlaArenaBenchmark,
    max_steps_for,
)
from hibench.benchmarks.vla_arena.driver import (
    NOOP_ACTION,
    VlaArenaRobot,
    quat2axisangle,
    to_env_gripper,
    vla_arena_embodiment,
)

__all__ = [
    "MAX_STEPS",
    "NOOP_ACTION",
    "TRIALS",
    "VlaArenaBenchmark",
    "VlaArenaRobot",
    "max_steps_for",
    "quat2axisangle",
    "to_env_gripper",
    "vla_arena_embodiment",
]
