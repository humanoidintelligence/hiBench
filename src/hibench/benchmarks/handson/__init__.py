"""HandsOn (bimanual dexterous manipulation): the benchmark and its Isaac Sim driver.

Importing this package needs neither HandsOn nor Isaac Sim; the driver's backend
imports them in ``connect``.
"""

from hibench.benchmarks.handson.benchmark import HandsOnBenchmark
from hibench.benchmarks.handson.driver import (
    CONTROL_HZ,
    HandsOnRobot,
    handson_embodiment,
)
from hibench.benchmarks.handson.tasks import (
    CORE,
    INSTRUCTIONS,
    MAX_STEPS,
    TASKS,
    TRANSFER,
    HandsOnTask,
    public_seed,
)

__all__ = [
    "CONTROL_HZ",
    "CORE",
    "INSTRUCTIONS",
    "MAX_STEPS",
    "TASKS",
    "TRANSFER",
    "HandsOnBenchmark",
    "HandsOnRobot",
    "HandsOnTask",
    "handson_embodiment",
    "public_seed",
]
