"""LocoMan: the benchmark (:mod:`.benchmark`) and its MuJoCo + SONIC driver (:mod:`.driver`).

Importing this package needs neither MuJoCo nor the LocoMan checkout; the driver
imports upstream's evaluator in ``connect``.
"""

from hibench.benchmarks.locoman.benchmark import LocoManBenchmark
from hibench.benchmarks.locoman.driver import (
    BODY_JOINTS,
    HAND_JOINTS,
    JOINTS,
    LocoManRobot,
    episode_seed,
    locoman_embodiment,
    scene_for_seed,
    to_command,
)

__all__ = [
    "BODY_JOINTS",
    "HAND_JOINTS",
    "JOINTS",
    "LocoManBenchmark",
    "LocoManRobot",
    "episode_seed",
    "locoman_embodiment",
    "scene_for_seed",
    "to_command",
]
