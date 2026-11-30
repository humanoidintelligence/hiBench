"""BiGym 2.0: the benchmark (:mod:`.benchmark`), its G1 action (:mod:`.actions`) and driver (:mod:`.driver`).

Importing this package needs neither BiGym nor MuJoCo; the driver imports them
in ``connect``.
"""

from hibench.benchmarks.bigym.actions import (
    ARM_JOINTS,
    HANDS,
    STAND_HEIGHT,
    bigym_command,
    make_action,
)
from hibench.benchmarks.bigym.benchmark import SEED_BASE, TRIALS, BiGymBenchmark
from hibench.benchmarks.bigym.driver import CAMERAS, BiGymRobot, bigym_embodiment

__all__ = [
    "ARM_JOINTS",
    "CAMERAS",
    "HANDS",
    "SEED_BASE",
    "STAND_HEIGHT",
    "TRIALS",
    "BiGymBenchmark",
    "BiGymRobot",
    "bigym_command",
    "bigym_embodiment",
    "make_action",
]
