"""RoboTwin 2.0: the benchmark (:mod:`.benchmark`) and its simulator driver (:mod:`.driver`).

DOMINO, a RoboTwin fork with moving objects, is :mod:`.domino` on :mod:`.domino_driver`.

Importing this package needs neither RoboTwin nor SAPIEN; the driver imports them
in ``connect``.
"""

from hibench.benchmarks.robotwin.benchmark import SETTINGS, TRIALS, RoboTwinBenchmark, seed_list
from hibench.benchmarks.robotwin.driver import (
    ARM_JOINTS,
    CAMERAS,
    PHYSICS_DT,
    RoboTwinRobot,
    robotwin_embodiment,
    wxyz_to_xyzw,
)

__all__ = [
    "ARM_JOINTS",
    "CAMERAS",
    "PHYSICS_DT",
    "SETTINGS",
    "TRIALS",
    "RoboTwinBenchmark",
    "RoboTwinRobot",
    "robotwin_embodiment",
    "seed_list",
    "wxyz_to_xyzw",
]
