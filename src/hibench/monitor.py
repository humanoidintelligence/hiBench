"""``hibench run --monitor PATH``: stream a run live to a local socket.

The channel itself is hiRobot's :mod:`hirobot.record.live` (``pip install
'hirobot[live]'``): one :class:`~hirobot.record.live.LiveMonitor` per run listens to
each task's evaluator (``bind``) and pushes downsampled state, camera frames and
commands to the clients of an AF_UNIX socket, without ever blocking the policy. Its
wire format is documented in hiRobot. hiBench only binds it to each evaluator and
adds the events only the runner knows: ``run_start``, ``episode_start``,
``episode_end`` and ``run_end``, plus ``scene`` / ``scene_state`` (the driver's whole
simulated world, :class:`SceneStream`) for drivers that have one.

The monitor is read-only and stays out of the run's ``spec`` and ``meta``, so a run
with and without it is the same run (resume and merge are unchanged).
"""

from __future__ import annotations

import dataclasses
import logging
import sys
import threading
import time
from typing import Any, Callable

from hibench.evaluator import Evaluator
from hibench.runner import _jsonable as _plain
from hibench.types import Episode, EpisodeRecord, Task

logger = logging.getLogger(__name__)

#: Longest AF_UNIX socket path, in bytes, including the trailing NUL.
_SUN_PATH_MAX = 104 if sys.platform == "darwin" else 108

#: How many layers :func:`find_scene_driver` looks through.
_MAX_LAYERS = 16


def check_path(path: str) -> None:
    """``SystemExit`` if ``path`` is too long for an AF_UNIX socket on this platform."""
    if len(path.encode()) >= _SUN_PATH_MAX:
        raise SystemExit(f"--monitor {path}: a socket path must be shorter than "
                         f"{_SUN_PATH_MAX} bytes here; pass a shorter one, e.g. "
                         "/tmp/hibench-<name>.sock")


class RunMonitor:
    """A run's live monitor: hiRobot's ``LiveMonitor`` plus hiBench's run events.

    Use its methods as :func:`~hibench.runner.run_benchmark` callbacks
    (``on_evaluator``, ``on_episode_start``, ``on_episode``) and call
    :meth:`run_end` and :meth:`close` when the run stops, also on Ctrl-C.
    """

    def __init__(self, path: str, **opts: Any) -> None:
        check_path(path)
        try:
            from hirobot.record.live import LiveMonitor
        except ImportError as exc:
            raise SystemExit(f"--monitor needs hirobot[live]: pip install 'hirobot[live]' "
                             f"({exc})") from None
        try:
            self._mon = LiveMonitor(path, **opts)
        except FileExistsError as exc:
            raise SystemExit(f"--monitor {path}: {exc}") from None
        self.path = path
        self._scene = SceneStream(self._mon)

    def run_start(self, meta: dict[str, Any]) -> None:
        spec = meta.get("spec", {})
        self._mon.event("run_start", run_id=f"{meta.get('host', '')}:{meta.get('started', '')}",
                        benchmark=spec.get("benchmark"), policy=spec.get("policy"),
                        tasks=list(meta.get("task_ids", [])), meta=_plain(meta))

    def on_evaluator(self, evaluator: Evaluator, task: Task) -> None:
        self._mon.bind(evaluator)
        self._scene.bind(evaluator)

    def on_episode_start(self, task: Task, episode: Episode) -> None:
        self._mon.event("episode_start", task_id=task.task_id, trial=episode.trial,
                        seed=episode.seed, instruction=task.instruction,
                        max_steps=episode.max_steps, max_wall_s=episode.max_wall_s)

    def on_episode(self, task: Task, record: EpisodeRecord) -> None:
        self._mon.event("episode_end", record=_plain(dataclasses.asdict(record)))

    def run_end(self, summary: dict[str, Any] | None, interrupted: bool) -> None:
        self._mon.event("run_end", summary=_plain(summary), interrupted=interrupted)

    def close(self) -> None:
        self._scene.unbind()
        self._mon.close()


def find_scene_driver(evaluator: Evaluator) -> Any:
    """The robot under ``evaluator`` (through any layers) that has ``_scene_mjcf``, or ``None``.

    Walks the raw ``_inner`` chain: the policy-facing ``inner`` proxy refuses ``_`` names.
    """
    obj: Any = evaluator
    for _ in range(_MAX_LAYERS):
        obj = getattr(obj, "_inner", None)
        if obj is None:
            return None
        if callable(getattr(type(obj), "_scene_mjcf", None)):
            return obj
    return None


class SceneStream:
    """The ``scene`` and ``scene_state`` events: the driver's whole world, for a viewer.

    The evaluator calls it after each reset and each counted step (``send_action`` or
    ``idle_step``), on the policy's thread (robosuite's GL context). After each reset
    that reached the driver it sends ``scene`` (the MJCF XML) once, then
    ``scene_state`` (``qpos``) at most ``state_hz`` times a second. ``scene`` is not
    replayed to late clients by hiRobot's monitor, so it is sent again whenever the
    client count goes up. A driver without ``_scene_mjcf`` gives no events; a hook that
    fails is logged at debug level and never fails the episode.
    """

    def __init__(self, mon: Any, clock: Callable[[], float] = time.monotonic) -> None:
        self._mon = mon
        self._clock = clock
        self._period = 1.0 / float(getattr(mon, "state_hz", 5.0))
        self._evaluator: Evaluator | None = None
        self._driver: Any = None
        self._lock = threading.Lock()
        self._sent_reset = -1  # evaluator.resets the last scene was sent for
        self._clients = 0
        self._nq: int | None = None
        self._next_state = 0.0

    def bind(self, evaluator: Evaluator) -> None:
        self.unbind()
        driver = find_scene_driver(evaluator)
        if driver is None:
            return
        self._evaluator, self._driver = evaluator, driver
        self._sent_reset, self._nq, self._next_state = -1, None, 0.0
        evaluator._watchers.append(self._tick)

    def unbind(self) -> None:
        ev, self._evaluator, self._driver = self._evaluator, None, None
        if ev is not None and self._tick in ev._watchers:
            ev._watchers.remove(self._tick)

    def _tick(self, _item: Any) -> None:
        with self._lock:  # one policy thread in practice; the lock keeps the order anyway
            try:
                self._send()
            except Exception:  # a viewer aid must never fail the episode
                logger.debug("scene stream: a scene hook failed", exc_info=True)

    def _send(self) -> None:
        ev, driver = self._evaluator, self._driver
        if ev is None or driver is None or ev.episode is None or not ev.resets:
            return
        clients = getattr(self._mon, "clients", None)
        if clients is not None and not isinstance(clients, int):
            clients = None
        if clients == 0:  # nobody watching: compute nothing
            self._clients = 0
            return
        joined = clients is not None and clients > self._clients
        if clients is not None:
            self._clients = clients
        now = self._clock()
        need_scene = ev.resets != self._sent_reset or joined
        if not need_scene and now < self._next_state:
            return
        qpos = driver._scene_qpos()
        if qpos is None:
            return
        qpos = [float(x) for x in qpos]
        if need_scene or len(qpos) != self._nq:  # a new world, or it changed size: send it
            xml = driver._scene_mjcf()
            if xml is None:
                return
            self._nq = len(qpos)
            self._mon.event("scene", task_id=ev.episode.task.task_id, trial=ev.episode.trial,
                            format="mjcf", xml=xml, nq=self._nq)
            self._sent_reset = ev.resets
        self._next_state = now + self._period
        self._mon.event("scene_state", qpos=qpos)

