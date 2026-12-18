"""The ``hibench setup`` report, in the format shared with ``hirobot setup`` / ``hiwbc.setup``.

Each step is one item of the report (schema :data:`SCHEMA`): ``{kind, name, required, status}`` plus
optional ``how`` (the fix), ``error`` (why it failed), ``auto`` (``setup`` can do it
itself), ``blocked_by`` and hiBench's ``reason``. ``status`` is one of :data:`STATUSES`.
``--json`` prints the whole report on stdout; :func:`format_report` is the text form.

Modes (:data:`MODES`): ``apply`` does the work, after asking unless ``--yes``; ``check``
only looks; ``dry_run`` says what ``apply`` would do. Exit code 0 ready, 1 a required item
is missing or failed (a step left for the user included), 2 bad arguments.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from hibench.setup.manifest import HOME_ENV

TOOL = "hibench setup"


#: The report format shared with ``hirobot setup`` / ``hiwbc.setup``; +1 when a field
#: changes meaning.
SCHEMA = 1


#: Item statuses (shared). ``ok``: present. ``missing``: not present. ``installed`` /
#: ``downloaded``: done by this run. ``failed``: this run tried and failed. ``blocked``:
#: not tried, something it needs is missing (``blocked_by``). ``external``: a step
#: hiBench cannot check. ``unknown``: the check could not tell.
STATUSES = ("ok", "missing", "installed", "downloaded", "failed", "blocked", "external",
            "unknown")


#: Statuses that do not keep a target from being ready.
READY = ("ok", "installed", "downloaded", "external", "unknown")


MODES = ("apply", "check", "dry_run")


ITEM_KEYS = ("kind", "name", "required", "status")


@dataclass
class Item:
    """One thing a suite needs. ``kind``: ``system``, ``env``, ``model``, ``data``, ``smoke``."""

    kind: str
    name: str
    status: str
    reason: str = ""
    how: str = ""
    required: bool = True
    auto: bool = False
    error: str = ""
    blocked_by: list[str] = field(default_factory=list)
    source: str = ""

    def __post_init__(self) -> None:
        if self.status not in STATUSES:
            raise ValueError(f"status {self.status!r} is not one of {STATUSES}")
        if self.status == "failed" and not self.error:
            self.error = self.reason

    def ready(self, mode: str) -> bool:
        """The shared rule; a dry run also counts what ``apply`` would do itself."""
        if not self.required or self.status in READY:
            return True
        return mode == "dry_run" and self.status == "missing" and self.auto and not self.blocked_by

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {"kind": self.kind, "name": self.name, "required": self.required,
                               "status": self.status}
        if self.reason:
            out["reason"] = self.reason
        if self.how:
            out["how"] = self.how
        if self.status == "missing":
            out["auto"] = self.auto
        if self.error:
            out["error"] = self.error
        if self.blocked_by:
            out["blocked_by"] = list(self.blocked_by)
        if self.source:
            out["source"] = self.source
        return out


@dataclass
class SuiteReport:
    suite: str
    prefix: str
    activate: str
    mode: str = "check"
    items: list[Item] = field(default_factory=list)
    #: The environment's Python (absolute path) once it exists, else ``None``.
    python: str | None = None

    @property
    def ready(self) -> bool:
        return all(i.ready(self.mode) for i in self.items)

    def add(self, kind: str, name: str, status: str, reason: str = "", how: str = "",
            **kw: Any) -> Item:
        i = Item(kind, name, status, reason, how, **kw)
        self.items.append(i)
        return i

    def has(self, *statuses: str, kind: str | None = None) -> bool:
        return any(i.status in statuses and (kind is None or i.kind == kind) for i in self.items)

    def not_ready(self) -> list[Item]:
        return [i for i in self.items if not i.ready(self.mode)]

    def to_dict(self) -> dict[str, Any]:
        return {"target": self.suite, "kind": "suite", "ready": self.ready,
                "items": [i.to_dict() for i in self.items],
                "path": self.prefix, "python": self.python, "activate": self.activate}


def exit_code(report: dict[str, Any]) -> int:
    """0 every suite is ready, 1 a required item is missing or failed."""
    return 0 if report["ready"] else 1


def commands(report: dict[str, Any]) -> list[str]:
    """What an ``apply`` would run, from a dry run's report (for the install question)."""
    out = []
    for t in report["targets"]:
        for it in t["items"]:
            if (it["status"] == "missing" and it.get("auto") and it.get("how")
                    and it["kind"] != "smoke" and it["how"] not in out):
                out.append(it["how"])
    return out


_MARK = {"ok": "ok", "installed": "installed", "downloaded": "downloaded",
         "missing": "MISSING", "failed": "FAILED", "blocked": "BLOCKED", "external": "->",
         "unknown": "?"}


def format_report(report: dict[str, Any]) -> str:
    """The report as text, for the terminal."""
    lines = [f"{HOME_ENV}={report['home']}  ({TOOL}, {report['mode']})", "system"]

    def row(it: dict[str, Any]) -> None:
        mark = _MARK[it["status"]]
        if not it["required"] and it["status"] != "ok":
            mark = mark.lower() + " (optional)"
        lines.append(f"  {it['kind']:<8}{it['name']:<34} {mark:<10} {it.get('reason', '')}")
        if it.get("error") and it["error"] != it.get("reason"):
            lines.append(f"  {'':<42} {it['error']}")
        if it.get("blocked_by"):
            lines.append(f"  {'':<42} waits for: {', '.join(it['blocked_by'])}")
        if it.get("how") and it["status"] not in ("ok", "installed", "downloaded"):
            lines.append(f"  {'':<42} -> {it['how']}")

    for it in report["system"]:
        row(it)
    for t in report["targets"]:
        lines.append(f"{t['target']}  ({t['path']})  -> {'ready' if t['ready'] else 'not ready'}")
        for it in t["items"]:
            row(it)
        if t["ready"]:
            lines.append(f"  run it: {t['activate']}")
    return "\n".join(lines)


def main_report(report: dict[str, Any], as_json: bool,
                write: Callable[[str], Any] = print) -> int:
    write(json.dumps(report, indent=2) if as_json else format_report(report))
    return exit_code(report)
