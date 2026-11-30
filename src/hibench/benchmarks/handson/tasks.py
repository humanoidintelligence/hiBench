"""HandsOn task table and the ``handson-eval-v1`` public trial seeds.

Source: HandsOn ``c2d39af`` (MIT, TsinghuaC3I/HandsOn),
``handson/handson/evaluation/leaderboard.py`` (protocol ``handson-eval-v1``,
``public_seed`` and the ``multi_task`` / ``single_task`` / ``zero_shot`` tracks),
``handson/handson/evaluation/budgets.json`` (the frozen 3xP75 step budgets),
``handson/handson/tasks/registry.py`` (the 66-task catalog and core/transfer
split) and ``configs/multi_task/<task>.yaml`` (the per-task instruction).

The table itself lives in ``tasks.json`` next to this file, generated from that
checkout; :func:`load_tasks` reads it. ``seed0`` is cross-checked against
HandsOn's own ``leaderboard.public_seed`` in the real-sim env and does not need
HandsOn installed to read here.
"""

from __future__ import annotations

import hashlib
import json
from functools import lru_cache
from pathlib import Path
from typing import NamedTuple

#: Frozen leaderboard protocol these seeds and budgets belong to.
PROTOCOL = "handson-eval-v1"

#: Planned public trials per suite for each leaderboard track (HandsOn
#: ``leaderboard.TRACKS``). Core-50 and Transfer-16 are scored as task-macro
#: success rates; Overall is ``(50*Core + 16*Transfer)/66``.
TRACKS = {
    "multi_task": {"core": 100, "transfer": 50},
    "single_task": {"core": 100},
    "zero_shot": {"core": 10, "transfer": 10},
}

_TASKS_JSON = Path(__file__).with_name("tasks.json")


class HandsOnTask(NamedTuple):
    """One HandsOn task: its id, split, 3xP75 step budget and instruction."""

    name: str
    split: str          # "core" or "transfer"
    category: str       # "core" | "transfer_comb" | "transfer_flex" | "transfer_gen"
    steps: int          # 3xP75 budget in 30 Hz control steps (budgets.json)
    seconds: float      # steps / 30
    prompt: str         # canonical instruction (one paper-language draw at reset)


@lru_cache(maxsize=1)
def load_tasks() -> tuple[HandsOnTask, ...]:
    """The 66 HandsOn tasks, Core-50 first (t01..t50) then Transfer-16."""
    rows = json.loads(_TASKS_JSON.read_text(encoding="utf-8"))
    return tuple(
        HandsOnTask(name=r["name"], split=r["split"], category=r["category"],
                    steps=int(r["steps"]), seconds=float(r["seconds"]),
                    prompt=r["prompt"])
        for r in rows
    )


@lru_cache(maxsize=1)
def _seed0() -> dict[str, int]:
    rows = json.loads(_TASKS_JSON.read_text(encoding="utf-8"))
    return {r["name"]: int(r["seed0"]) for r in rows}


def _canonical(value) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def public_seed(task: str, trial: int) -> int:
    """The ``handson-eval-v1`` public seed for ``(task, trial)``.

    Mirrors HandsOn ``leaderboard.public_seed``:
    ``sha256(["handson-eval-v1", "public", task, trial])``, first 4 bytes
    big-endian masked to 31 bits. The seed selects the task setting, reset
    layout, camera jitter, goal and instruction. Verified against the frozen
    ``PUBLIC_UNIVERSE_SHA256`` for ``trial == 0`` in :data:`load_tasks`.
    """
    payload = _canonical([PROTOCOL, "public", task, int(trial)]).encode()
    seed = int.from_bytes(hashlib.sha256(payload).digest()[:4], "big") & 0x7FFFFFFF
    if trial == 0 and task in _seed0() and seed != _seed0()[task]:  # pragma: no cover
        raise ValueError(f"public_seed drift for {task}: {seed} != {_seed0()[task]}")
    return seed


TASKS = load_tasks()
CORE = tuple(t for t in TASKS if t.split == "core")
TRANSFER = tuple(t for t in TASKS if t.split == "transfer")
INSTRUCTIONS = {t.name: t.prompt for t in TASKS}
MAX_STEPS = {t.name: t.steps for t in TASKS}
