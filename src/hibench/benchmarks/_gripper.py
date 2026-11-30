"""The ``gripper=`` option shared by the single-arm suites (libero, vla_arena, metaworld, vla_eval).

* ``"openness"``: hiRobot's opening in ``[0, 1]`` (0 closed, 1 open); the driver
  converts it to the simulator's convention.
* ``"raw"``: the simulator's own value, passed through unchanged.
"""

from __future__ import annotations

from typing import Any

GRIPPER_MODES = ("openness", "raw")


def gripper_mode(mode: Any) -> str:
    """``mode`` as a gripper mode; raise on an unknown one."""
    mode = str(mode)
    if mode not in GRIPPER_MODES:
        raise ValueError(f"gripper must be one of {GRIPPER_MODES}, got {mode!r}")
    return mode
