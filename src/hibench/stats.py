"""Confidence intervals for success rates, with the standard library only.

Robot suites run 20 to 50 trials per task and success rates sit near 0 or 1,
where the normal approximation (``p ± z·sqrt(p(1-p)/n)``) collapses to zero
width at 0/n and n/n and undercovers elsewhere. The Wilson score interval
keeps its coverage there, so it is used for one task and for rates pooled over
episodes. A macro average over tasks is a stratified estimate; see
:func:`stratified_interval`.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from statistics import NormalDist


def _z(confidence: float) -> float:
    if not 0.0 < confidence < 1.0:
        raise ValueError(f"confidence must be in (0, 1), got {confidence}")
    return NormalDist().inv_cdf(0.5 + confidence / 2)


def wilson_interval(successes: int, n: int, confidence: float = 0.95) -> tuple[float, float]:
    """Wilson score interval for ``successes`` out of ``n`` Bernoulli trials.

    ``(0.0, 1.0)`` for ``n = 0``: no episodes say nothing about the rate.
    """
    if n < 0 or not 0 <= successes <= n:
        raise ValueError(f"need 0 <= successes <= n, got {successes}/{n}")
    if n == 0:
        return 0.0, 1.0
    z = _z(confidence)
    p = successes / n
    denom = 1 + z * z / n
    center = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return max(0.0, center - half), min(1.0, center + half)


def stratified_interval(
    counts: Sequence[tuple[int, int]], confidence: float = 0.95
) -> tuple[float, float]:
    """Interval for the macro average (the unweighted mean over tasks) of per-task rates.

    ``counts`` holds ``(successes, n)`` per task. Tasks are strata: the macro
    mean ``(1/k) Σ p_i`` has variance ``Σ p_i(1 - p_i)/n_i / k²``. Plugging in
    the raw ``p_i`` gives zero variance for a task at 0/n or n/n, so each
    task's variance uses the Agresti-Coull adjustment ``p̃_i = (x_i + z²/2) /
    (n_i + z²)`` over ``ñ_i = n_i + z²``. That is the centre of the Wilson
    interval, so the per-task and suite intervals agree in method, and it
    keeps the width honest when most tasks are all-success or all-failure.
    The interval is centred on the raw macro mean, clipped to ``[0, 1]``.
    Tasks with ``n = 0`` are an error: they have no rate to average.
    """
    if not counts:
        raise ValueError("no tasks")
    z = _z(confidence)
    k = len(counts)
    mean = 0.0
    var = 0.0
    for x, n in counts:
        if n <= 0 or not 0 <= x <= n:
            raise ValueError(f"need 0 <= successes <= n and n > 0, got {x}/{n}")
        mean += x / n
        n_adj = n + z * z
        p_adj = (x + z * z / 2) / n_adj
        var += p_adj * (1 - p_adj) / n_adj
    mean /= k
    half = z * math.sqrt(var) / k
    return max(0.0, mean - half), min(1.0, mean + half)


def consistent_with(
    successes: int, n: int, reference_rate: float, confidence: float = 0.95
) -> bool:
    """Whether a published rate falls inside this run's Wilson interval.

    The criterion for "reproduces the baseline": a driver or protocol port is
    accepted when the paper's number is inside the interval of our episodes.
    """
    low, high = wilson_interval(successes, n, confidence)
    return low <= reference_rate <= high
