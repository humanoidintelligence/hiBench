"""VLN-CE episode measures, ported from habitat-lab 0.1.7 and VLN-CE without importing them.

Each formula follows the official code (habitat-lab ``v0.1.7``, VLN-CE
``jacobkrantz/VLN-CE@729d141``):

* ``success``: STOP was called and the geodesic distance to the goal is
  below ``success_distance`` (strictly), habitat-lab ``tasks/nav/nav.py`` ``Success``;
* ``spl``: ``success * d0 / max(d0, path_length)``, ``d0`` the geodesic
  distance at reset, habitat-lab ``nav.py`` ``SPL``;
* ``ne``: the final geodesic distance (``DistanceToGoal``);
* ``osr``: the distance was below ``success_distance`` at any update, VLN-CE
  ``habitat_extensions/measures.py`` ``OracleSuccess``;
* ``tl``: Euclidean path length summed step by step, VLN-CE ``PathLength``;
* ``ndtw``: ``exp(-DTW(path, gt) / (len(gt) * success_distance))`` over the
  path with consecutive duplicates dropped, VLN-CE ``NDTW`` (``FDTW=True``:
  fastdtw with Euclidean distance);
* ``sdtw``: ``success * ndtw``, VLN-CE ``SDTW``;
* ``steps_taken``: simulator steps since reset, STOP included, VLN-CE ``StepsTaken``.

Like habitat's ``Measurements``, :class:`EpisodeMeasures` is reset at the
episode start and updated after every simulator step (STOP included).
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Callable

import numpy as np

#: Success radius in metres (VLN-CE ``vlnce_task.yaml`` ``SUCCESS_DISTANCE``).
SUCCESS_DISTANCE = 3.0

#: Per-episode metrics as ``name -> higher_is_better``; ``success`` is the verdict.
METRICS = {
    "spl": True,
    "ne": False,
    "osr": True,
    "tl": False,
    "ndtw": True,
    "sdtw": True,
    "steps_taken": False,
}


def _euclidean(a: Sequence[float], b: Sequence[float]) -> float:
    return float(np.linalg.norm(np.asarray(b, dtype=float) - np.asarray(a, dtype=float), ord=2))


def exact_dtw(x: Sequence[Sequence[float]], y: Sequence[Sequence[float]]) -> float:
    """Exact dynamic time warping distance with Euclidean point distance."""
    n, m = len(x), len(y)
    cost = np.full((n + 1, m + 1), np.inf)
    cost[0, 0] = 0.0
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            d = _euclidean(x[i - 1], y[j - 1])
            cost[i, j] = d + min(cost[i - 1, j], cost[i, j - 1], cost[i - 1, j - 1])
    return float(cost[n, m])


def dtw_distance(x: Sequence[Sequence[float]], y: Sequence[Sequence[float]]) -> float:
    """DTW as VLN-CE computes it: ``fastdtw`` (radius 1); exact DTW if fastdtw is missing.

    The fallback only matters off the ``vln_ce`` extra (tests); the extra pins fastdtw.
    """
    try:
        from fastdtw import fastdtw
    except ImportError:
        return exact_dtw(x, y)
    return float(fastdtw(x, y, dist=_euclidean)[0])


class EpisodeMeasures:
    """Track one episode's measures from the agent positions after each step.

    Args:
        geodesic: ``position -> geodesic distance to the goal`` (the simulator's
            pathfinder); ``None`` for a split without goals (``test``).
        gt_locations: Reference path for nDTW; ``None`` skips nDTW / SDTW.
        success_distance: Success radius in metres.
    """

    def __init__(self, geodesic: Callable[[np.ndarray], float] | None,
                 gt_locations: Sequence[Sequence[float]] | None = None,
                 success_distance: float = SUCCESS_DISTANCE) -> None:
        self.geodesic = geodesic
        self.gt_locations = None if gt_locations is None else [list(p) for p in gt_locations]
        self.success_distance = float(success_distance)
        self.locations: list[list[float]] = []
        self.d0 = self.distance = math.inf
        self.path_length = 0.0
        self.steps = 0
        self.oracle = False
        self.stop_called = False

    def reset(self, position: np.ndarray) -> None:
        position = np.asarray(position, dtype=float)
        self.locations = [position.tolist()]
        self._previous = position
        self.path_length = 0.0
        self.steps = 0
        self.stop_called = False
        self.oracle = False
        self.d0 = self.distance = self._distance(position)
        self.oracle = self.distance < self.success_distance

    def update(self, position: np.ndarray, stop: bool = False) -> None:
        """Account one simulator step that left the agent at ``position``."""
        position = np.asarray(position, dtype=float)
        self.steps += 1
        self.stop_called = self.stop_called or stop
        self.path_length += _euclidean(self._previous, position)
        self._previous = position
        if position.tolist() != self.locations[-1]:
            self.locations.append(position.tolist())
        self.distance = self._distance(position)
        self.oracle = self.oracle or self.distance < self.success_distance

    def _distance(self, position: np.ndarray) -> float:
        return math.inf if self.geodesic is None else float(self.geodesic(position))

    @property
    def has_goal(self) -> bool:
        return self.geodesic is not None

    @property
    def success(self) -> bool:
        return self.has_goal and self.stop_called and self.distance < self.success_distance

    @property
    def ndtw(self) -> float | None:
        if not self.gt_locations:
            return None
        dtw = dtw_distance(self.locations, self.gt_locations)
        return float(np.exp(-dtw / (len(self.gt_locations) * self.success_distance)))

    def values(self) -> dict[str, float]:
        """The episode's metrics (:data:`METRICS`); empty without a goal (``test``)."""
        if not self.has_goal:
            return {}
        success = float(self.success)
        out = {
            "spl": success * (self.d0 / max(self.d0, self.path_length)) if self.d0 > 0 else success,
            "ne": self.distance,
            "osr": float(self.oracle),
            "tl": self.path_length,
            "steps_taken": float(self.steps),
        }
        ndtw = self.ndtw
        if ndtw is not None:
            out["ndtw"] = ndtw
            out["sdtw"] = success * ndtw
        return out
