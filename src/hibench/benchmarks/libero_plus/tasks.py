"""The LIBERO-Plus variant table, generated from the pinned fork (4976dc3).

``tasks.json.gz`` maps each suite to its variants in the fork's task order 0, each
``[name, instruction, category, difficulty_level]``. ``name`` is the fork's registry
id, ``instruction`` its ``task.language`` (``grab_language_from_filename``),
``category`` and ``difficulty_level`` its ``benchmark/task_classification.json``
entry; 121 ``libero_goal`` "Light Conditions" variants have no level upstream
(``None``). Kept here so ``hibench tasks libero_plus`` works without the fork installed.
"""

from __future__ import annotations

import gzip
import json
from functools import lru_cache
from pathlib import Path

#: Perturbation axes, as ``task_classification.json`` names them.
CATEGORIES = (
    "Objects Layout",
    "Camera Viewpoints",
    "Robot Initial States",
    "Language Instructions",
    "Light Conditions",
    "Background Textures",
    "Sensor Noise",
)

_TABLE = Path(__file__).with_name("tasks.json.gz")


@lru_cache(maxsize=1)
def suite_variants() -> dict[str, tuple[tuple[str, str, str, int | None], ...]]:
    """``{suite: ((name, instruction, category, difficulty_level), ...)}`` in task order 0."""
    with gzip.open(_TABLE, "rt", encoding="utf-8") as f:
        raw = json.load(f)
    return {suite: tuple((n, i, c, lv) for n, i, c, lv in rows) for suite, rows in raw.items()}
