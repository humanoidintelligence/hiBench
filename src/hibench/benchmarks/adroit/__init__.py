"""Adroit hand tasks: the benchmark (:mod:`.benchmark`), its driver (:mod:`.driver`),
static tables (:mod:`.tables`) and the Gymnasium layer (:mod:`.sim`).

Importing this package does not need gymnasium or mujoco; the driver imports
:mod:`.sim` in ``connect``.
"""

from hibench.benchmarks.adroit.benchmark import AdroitBenchmark
from hibench.benchmarks.adroit.driver import AdroitRobot, adroit_embodiment, default_cameras
from hibench.benchmarks.adroit.tables import DEFAULT_TASKS, PROTOCOLS, TASKS

__all__ = [
    "DEFAULT_TASKS",
    "PROTOCOLS",
    "TASKS",
    "AdroitBenchmark",
    "AdroitRobot",
    "adroit_embodiment",
    "default_cameras",
]
