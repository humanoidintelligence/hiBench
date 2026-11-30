"""EgoBench (Ego Humanoid Manipulation Benchmark): the benchmark and its Isaac Lab driver.

Importing this package needs neither Isaac Sim nor torch; the driver's backend
(:mod:`.isaac`) imports them in ``connect``.
"""

from hibench.benchmarks.egobench.benchmark import EgoBenchBenchmark
from hibench.benchmarks.egobench.driver import (
    CONTROL_HZ,
    JOINTS,
    EgoBenchRobot,
    egobench_embodiment,
)
from hibench.benchmarks.egobench.tasks import SPLITS, TASKS, EpisodeSpec, schedule

__all__ = [
    "CONTROL_HZ",
    "JOINTS",
    "SPLITS",
    "TASKS",
    "EgoBenchBenchmark",
    "EgoBenchRobot",
    "EpisodeSpec",
    "egobench_embodiment",
    "schedule",
]
