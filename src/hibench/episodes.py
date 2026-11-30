"""Episode log: one JSON line per episode, written as each one ends, so a run can resume.

The first line is a header ``{"header": meta}`` with the run's
:func:`~hibench.runner.run_meta`; every later line is one
:class:`~hibench.types.EpisodeRecord`. Each line is flushed and synced as soon
as it is written, so a crash loses at most the episode that was running. A
resumed run checks the header's ``spec`` against its own and skips the
``(task_id, trial)`` pairs already in the log.
"""

from __future__ import annotations

import json
import logging
import os
from dataclasses import asdict
from typing import IO, Any

from hibench.types import EpisodeRecord, Task, spec_diff

logger = logging.getLogger(__name__)


class EpisodeLog:
    """Append-only writer; call it as an ``on_episode`` callback of :func:`run_benchmark`.

    Args:
        path: The ``.jsonl`` file.
        meta: Written as the header when the file is new or empty. An existing
            log (a resumed run) keeps its header; check it with
            :func:`read_episodes` first.
    """

    def __init__(self, path: str, meta: dict[str, Any]) -> None:
        self.path = path
        fresh = not os.path.exists(path) or os.path.getsize(path) == 0
        if not fresh:
            _cut_partial_line(path)
        self._f: IO[str] = open(path, "a")  # noqa: SIM115 - open for the whole run
        if fresh:
            self._write({"header": meta})

    def __call__(self, task: Task, record: EpisodeRecord) -> None:
        self._write(asdict(record))

    def _write(self, obj: dict[str, Any]) -> None:
        self._f.write(json.dumps(obj) + "\n")
        self._f.flush()
        os.fsync(self._f.fileno())

    def close(self) -> None:
        self._f.close()

    def __enter__(self) -> EpisodeLog:  # noqa: PYI034 - typing.Self needs py311
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()


def read_episodes(path: str) -> tuple[dict[str, Any], list[EpisodeRecord]]:
    """Read a log: ``(header meta, records)``.

    A last line cut short by a crash mid-write (no newline at the end) is
    dropped with a warning; its episode runs again on resume. Any other
    unreadable line is an error: the log is not one this module wrote.

    Raises:
        ValueError: If the file has no header or a line other than the last
            does not parse.
    """
    with open(path, "rb") as f:
        data = f.read()
    lines = data.split(b"\n")
    if lines[-1]:  # no trailing newline: the last write did not finish
        logger.warning("%s: dropping a truncated last line (%d bytes)", path, len(lines[-1]))
    lines = lines[:-1]
    rows = []
    for n, line in enumerate(lines, 1):
        if not line.strip():
            continue
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError as exc:
            raise ValueError(f"{path}:{n}: not a JSON line ({exc})") from exc
    if not rows or "header" not in rows[0]:
        raise ValueError(f"{path}: no header line; not an episode log")
    return rows[0]["header"], [EpisodeRecord(**r) for r in rows[1:]]


def _cut_partial_line(path: str) -> None:
    """Drop a crash's unfinished last line, so appended lines start on a fresh line."""
    with open(path, "r+b") as f:
        data = f.read()
        if data and not data.endswith(b"\n"):
            f.truncate(data.rfind(b"\n") + 1)


def check_resumable(header: dict[str, Any], meta: dict[str, Any], path: str = "log") -> None:
    """Refuse to resume a log written by a different run.

    Raises:
        ValueError: Naming the ``spec`` keys that differ.
    """
    if "spec" not in header:
        raise ValueError(f"{path}: header records no run spec; cannot resume from it")
    diff = spec_diff(header["spec"], meta["spec"])
    if diff:
        raise ValueError(f"{path} is from a different run: spec differs in {diff}")
