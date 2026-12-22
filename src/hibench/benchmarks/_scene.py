"""The whole simulated world of a robosuite-based driver, for a viewer (``--monitor``).

A driver that has a MuJoCo world defines two private methods, ``_scene_mjcf()`` (the
world as MJCF XML) and ``_scene_qpos()`` (its current ``qpos``), and
:class:`~hibench.monitor.RunMonitor` streams them. They are private on purpose: the
:class:`~hibench.evaluator.Evaluator` never forwards ``_`` names, so a policy cannot read
object poses no camera gives it. The helpers here find robosuite's ``sim`` under the
wrappers a suite puts around it (LIBERO's ``OffScreenRenderEnv``, a gymnasium env).
"""

from __future__ import annotations

import os
import re
from typing import Any

#: How deep to look for ``sim`` through ``.env`` / ``.unwrapped``.
_DEPTH = 8

_FILE = re.compile(r'(\sfile=")([^"]*)(")')


def find_sim(env: Any) -> Any:
    """robosuite's ``MjSim`` under ``env``'s wrappers, or ``None``."""
    obj = env
    for _ in range(_DEPTH):
        if obj is None:
            return None
        sim = getattr(obj, "sim", None)
        if sim is not None:
            return sim
        nxt = getattr(obj, "env", None)
        if nxt is None:
            unwrapped = getattr(obj, "unwrapped", None)
            nxt = unwrapped if unwrapped is not obj else None
        obj = nxt
    return None


def scene_mjcf(env: Any) -> str | None:
    """The MJCF XML of ``env``'s world with absolute ``file=`` paths, or ``None``."""
    sim = find_sim(env)
    if sim is None:
        return None
    return absolute_files(sim.model.get_xml())


def absolute_files(xml: str) -> str:
    """``xml`` with every ``file=`` path made absolute."""
    return _FILE.sub(lambda m: m.group(1) + _absolute(m.group(2)) + m.group(3), xml)


def scene_qpos(env: Any) -> list[float] | None:
    """The current ``qpos`` of ``env``'s world (``len == nq``), or ``None``."""
    sim = find_sim(env)
    if sim is None:
        return None
    return [float(x) for x in sim.data.qpos]


def _absolute(path: str) -> str:
    # robosuite writes absolute asset paths; a relative one could only resolve against
    # the process's working directory, which the viewer does not share.
    return path if not path or os.path.isabs(path) else os.path.abspath(path)
