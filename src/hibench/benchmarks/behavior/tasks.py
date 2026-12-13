"""The 100 BEHAVIOR Challenge 2026 tasks (B100) and their test instances.

``tasks.json`` is generated from BEHAVIOR-1K's ``docs/challenge/task_data.json`` at
``fe66cc745`` (tag v3.9.4) by a generator script: per task the activity
name (``id``), display name, rooms, scene model and mean human-demo duration in seconds.
Only 50 of the 100 rows carry an instruction; the others fall back to the display name
(``instruction_source`` says which).

Test instances (``omnigibson/eval/utils/eval_utils.py`` L18-21 and
``omnigibson/eval/evaluator.py`` ``resolve_instance_ids``): every task has 40 test
instances, ids 301..340. ``public_test`` index ``i`` is instance ``301 + i`` (20), and
``hidden_test`` index ``i`` is ``321 + i`` (20). The challenge's self-evaluation reports
public indices 0-9 with one rollout each (``docs/challenge/evaluation.md`` L290-314).
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

#: Test instance ids of every task (eval_utils ``TEST_INSTANCE_IDS``).
TEST_INSTANCE_IDS = tuple(range(301, 341))
NUM_PUBLIC_TEST_INSTANCES = 20
NUM_HIDDEN_TEST_INSTANCES = 20
MODES = ("public_test", "hidden_test", "train")

#: Episode timeout: 1.5 x the mean human-demo length (eval_utils ``EVAL_TIMEOUT_MULTIPLIER``).
TIMEOUT_MULTIPLIER = 1.5
#: Action rate of the challenge env (eval_utils ``generate_basic_environment_config``).
CONTROL_HZ = 30


@dataclass(frozen=True)
class BehaviorTask:
    """One B100 activity."""

    name: str              # BDDL activity name, e.g. "turning_on_radio"
    title: str             # display name, e.g. "Turning On Radio"
    instruction: str
    instruction_source: str  # "instruction" or "name" (the display-name fallback)
    rooms: tuple[str, ...]
    scene_model: str
    duration_s: float      # mean human-demo duration, seconds

    @property
    def planned_steps(self) -> int:
        """Step budget estimated from the published demo duration (1.5x at 30 Hz).

        The evaluator's budget comes from the dataset's ``task.jsonl`` mean length
        (``int(length * 1.5)``); this table only has the duration rounded to seconds,
        so the driver reads the exact budget from the env at connect.
        """
        return int(self.duration_s * CONTROL_HZ * TIMEOUT_MULTIPLIER)


def _load() -> tuple[BehaviorTask, ...]:
    doc = json.loads((Path(__file__).with_name("tasks.json")).read_text(encoding="utf-8"))
    return tuple(
        BehaviorTask(name=t["id"], title=t["name"], instruction=t["instruction"],
                     instruction_source=t["instruction_source"], rooms=tuple(t["rooms"]),
                     scene_model=t["scene_model"], duration_s=float(t["duration"]))
        for t in doc["tasks"]
    )


TASKS: tuple[BehaviorTask, ...] = _load()
TASK_INDEX: dict[str, int] = {t.name: i for i, t in enumerate(TASKS)}


def instance_id(mode: str, index: int) -> int:
    """The task-instance id evaluated as ``index`` of ``mode`` (evaluator ``resolve_instance_ids``).

    ``train`` indices are instance ids themselves.
    """
    if mode == "train":
        return int(index)
    if mode == "public_test":
        n, base = NUM_PUBLIC_TEST_INSTANCES, 0
    elif mode == "hidden_test":
        n, base = NUM_HIDDEN_TEST_INSTANCES, NUM_PUBLIC_TEST_INSTANCES
    else:
        raise ValueError(f"mode must be one of {MODES}, got {mode!r}")
    if not 0 <= index < n:
        raise ValueError(f"{mode} has instance indices 0-{n - 1}, got {index}")
    return TEST_INSTANCE_IDS[base + index]
