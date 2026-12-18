"""``hibench run --monitor PATH``: stream a run live to a local socket.

The channel itself is hiRobot's :mod:`hirobot.record.live` (``pip install
'hirobot[live]'``): one :class:`~hirobot.record.live.LiveMonitor` per run listens to
each task's evaluator (``bind``) and pushes downsampled state, camera frames and
commands to the clients of an AF_UNIX socket, without ever blocking the policy. Its
wire format is documented in hiRobot. hiBench only binds it to each evaluator and
adds the events only the runner knows: ``run_start``, ``episode_start``,
``episode_end`` and ``run_end``.

The monitor is read-only and stays out of the run's ``spec`` and ``meta``, so a run
with and without it is the same run (resume and merge are unchanged).
"""

from __future__ import annotations

import dataclasses
import sys
from typing import Any

from hibench.evaluator import Evaluator
from hibench.runner import _jsonable as _plain
from hibench.types import Episode, EpisodeRecord, Task

#: Longest AF_UNIX socket path, in bytes, including the trailing NUL.
_SUN_PATH_MAX = 104 if sys.platform == "darwin" else 108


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

    def run_start(self, meta: dict[str, Any]) -> None:
        spec = meta.get("spec", {})
        self._mon.event("run_start", run_id=f"{meta.get('host', '')}:{meta.get('started', '')}",
                        benchmark=spec.get("benchmark"), policy=spec.get("policy"),
                        tasks=list(meta.get("task_ids", [])), meta=_plain(meta))

    def on_evaluator(self, evaluator: Evaluator, task: Task) -> None:
        self._mon.bind(evaluator)

    def on_episode_start(self, task: Task, episode: Episode) -> None:
        self._mon.event("episode_start", task_id=task.task_id, trial=episode.trial,
                        seed=episode.seed, instruction=task.instruction,
                        max_steps=episode.max_steps, max_wall_s=episode.max_wall_s)

    def on_episode(self, task: Task, record: EpisodeRecord) -> None:
        self._mon.event("episode_end", record=_plain(dataclasses.asdict(record)))

    def run_end(self, summary: dict[str, Any] | None, interrupted: bool) -> None:
        self._mon.event("run_end", summary=_plain(summary), interrupted=interrupted)

    def close(self) -> None:
        self._mon.close()

