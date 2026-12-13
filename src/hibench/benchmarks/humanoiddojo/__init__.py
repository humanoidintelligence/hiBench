"""HumanoidDojo: the benchmark (:mod:`.benchmark`) and its MuJoCo + SONIC + Isaac driver (:mod:`.driver`).

Importing this package needs neither MuJoCo nor the HumanoidDojo runtime; the
driver imports upstream's simulation modules in ``connect``.
"""

from hibench.benchmarks.humanoiddojo.benchmark import HumanoidDojoBenchmark
from hibench.benchmarks.humanoiddojo.driver import (
    BODY_JOINTS,
    HAND_JOINTS,
    JOINTS,
    HumanoidDojoRobot,
    case_seed,
    humanoiddojo_embodiment,
    to_command,
)

__all__ = [
    "BODY_JOINTS",
    "HAND_JOINTS",
    "JOINTS",
    "HumanoidDojoBenchmark",
    "HumanoidDojoRobot",
    "case_seed",
    "humanoiddojo_embodiment",
    "to_command",
]
