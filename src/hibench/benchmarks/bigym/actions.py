"""The BiGym 2.0 G1 action: arm joint targets and grippers plus a walking command for GR00T-WBC.

The robot balances itself: BiGym's frozen GR00T-WBC lower body (legs and waist)
runs inside the environment and turns a base command into leg targets every
control step. A command is an :class:`~hirobot.Action` with ``parts``, in
physical units (the driver normalizes to BiGym's ``[-1, 1]`` action):

* ``parts["upper"]``: ``POSITION``, ``joint_target`` = the 14 arm joints in
  absolute radians, :data:`ARM_JOINTS` order (left arm, then right arm, each
  shoulder pitch/roll/yaw, elbow, wrist roll/pitch/yaw). ``gripper`` =
  ``{"left": g, "right": g}``, hiRobot openness (0 closed, 1 open); BiGym's
  gripper command is closure (0 open, 1 closed), so the driver sends ``1 - g``.
* ``parts["base"]``: ``BASE_VELOCITY``, ``base_velocity`` = ``[vx, vy, wz]``:
  body-frame m/s and yaw rate in rad/s. BiGym clips each to ``[-1, 1]``.
* ``extra`` (on the top-level action):

  - ``base_height`` (m), always: the absolute pelvis-height command,
    ``[0.4, 1.0]``; 0.74 is standing.
  - ``torso_pitch`` (rad, + leans forward), on the 14 tasks with BiGym's pitch
    slot only (:data:`hibench.benchmarks.bigym.tasks.TASKS`), ``[-0.2, 0.8]``.
    It must be absent on the other six.

This is BiGym's outer action ``[vx, vy, height, wz, (pitch,) left arm 7,
right arm 7, left grip, right grip]`` (``docs/official_configuration.md``,
"Action layout"). :func:`bigym_command` checks an action and unpacks it;
:func:`make_action` builds one.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from hirobot import Action, ControlMode

ARM_JOINT_SUFFIXES = ("shoulder_pitch", "shoulder_roll", "shoulder_yaw", "elbow",
                      "wrist_roll", "wrist_pitch", "wrist_yaw")
LEFT_ARM_JOINTS = tuple(f"left_{j}_joint" for j in ARM_JOINT_SUFFIXES)
RIGHT_ARM_JOINTS = tuple(f"right_{j}_joint" for j in ARM_JOINT_SUFFIXES)
#: The 14 arm joints ``parts["upper"]`` commands and ``Observation.joint_pos`` reports.
ARM_JOINTS = LEFT_ARM_JOINTS + RIGHT_ARM_JOINTS
#: The two hands (end effectors with a Dex1 gripper).
HANDS = ("left", "right")
#: The waist joints, observed (``extra["waist_pos"]``) on the pitch tasks only.
WAIST_JOINTS = ("waist_yaw_joint", "waist_roll_joint", "waist_pitch_joint")

#: BiGym's standing height command (``ControllerConfig.default_height_cmd``), metres.
STAND_HEIGHT = 0.74


def bigym_command(action: Action, pitch: bool) -> tuple[np.ndarray, dict[str, float] | None,
                                                         np.ndarray, float, float | None]:
    """Check ``action`` and unpack it: ``(arms 14, grippers or None, [vx, vy, wz], height, pitch)``.

    ``pitch`` says whether the task has the torso-pitch slot. Raises
    ``ValueError`` on anything missing, extra or misshapen; nothing is guessed.
    """
    if set(action.parts) != {"upper", "base"}:
        raise ValueError(f"a BiGym G1 action has parts 'upper' and 'base', got "
                         f"{sorted(action.parts)}")
    if "base_height" not in action.extra:
        raise ValueError("a BiGym G1 action needs extra['base_height'] (m)")
    if pitch and "torso_pitch" not in action.extra:
        raise ValueError("this task has the torso-pitch slot: the action needs "
                         "extra['torso_pitch'] (rad)")
    if not pitch and "torso_pitch" in action.extra:
        raise ValueError("this task has no torso-pitch slot: drop extra['torso_pitch']")
    upper, base = action.parts["upper"], action.parts["base"]
    if upper.mode != ControlMode.POSITION or upper.joint_target is None:
        raise ValueError("parts['upper'] must be POSITION with joint_target")
    q = np.asarray(upper.joint_target, dtype=float)
    if q.shape != (len(ARM_JOINTS),):
        raise ValueError(f"parts['upper'].joint_target must have {len(ARM_JOINTS)} values "
                         f"(ARM_JOINTS order), got shape {q.shape}")
    if set(upper.gripper) != set(HANDS):
        raise ValueError(f"parts['upper'].gripper must give both hands {list(HANDS)}, "
                         f"got {sorted(upper.gripper)}")
    grip = {h: float(upper.gripper[h]) for h in HANDS}
    if base.mode != ControlMode.BASE_VELOCITY or base.base_velocity is None:
        raise ValueError("parts['base'] must be BASE_VELOCITY with base_velocity")
    v = np.asarray(base.base_velocity, dtype=float)
    if v.shape != (3,):
        raise ValueError(f"parts['base'].base_velocity must be [vx, vy, wz], got shape {v.shape}")
    height = float(action.extra["base_height"])
    torso = float(action.extra["torso_pitch"]) if pitch else None
    scalars = [height, *grip.values()] + ([torso] if pitch else [])
    if not (np.all(np.isfinite(q)) and np.all(np.isfinite(v)) and np.all(np.isfinite(scalars))):
        raise ValueError("a BiGym G1 action has a non-finite value")
    return q, grip, v, height, torso


def make_action(arms: Any, gripper: dict[str, float], vx: float = 0.0, vy: float = 0.0,
                wz: float = 0.0, *, base_height: float = STAND_HEIGHT,
                torso_pitch: float | None = None) -> Action:
    """Build a BiGym G1 action (``arms`` in :data:`ARM_JOINTS` order, ``gripper`` openness)."""
    extra: dict[str, float] = {"base_height": float(base_height)}
    if torso_pitch is not None:
        extra["torso_pitch"] = float(torso_pitch)
    return Action(
        parts={
            "upper": Action(mode=ControlMode.POSITION,
                            joint_target=np.asarray(arms, dtype=float),
                            gripper={h: float(gripper[h]) for h in HANDS}),
            "base": Action(mode=ControlMode.BASE_VELOCITY,
                           base_velocity=np.array([vx, vy, wz], dtype=float)),
        },
        extra=extra,
    )
