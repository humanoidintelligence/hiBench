"""The SIMPLE G1 action: upper-body joint targets plus a walking command for the SONIC WBC.

The robot balances itself: SIMPLE's decoupled whole-body controller (a SONIC RL
lower body plus an interpolating upper body) turns one command per control
step into joint targets. A command is an :class:`~hirobot.Action` with
``parts``:

* ``parts["upper"]``: ``POSITION``, ``joint_target`` = 31 values (rad) in
  :data:`UPPER_JOINTS` order: waist (yaw, roll, pitch), left arm, right arm,
  left hand, right hand.
* ``parts["base"]``: ``BASE_VELOCITY``, ``base_velocity`` = ``[vx, vy, wz]``.
  ``vx``, ``vy`` are body-frame m/s. The SONIC WBC does not take a yaw rate:
  it turns toward ``target_yaw`` (below), so ``wz`` is not used and any finite
  value is accepted.
* ``extra`` (on the top-level action, all required):

  - ``base_height`` (m): pelvis height command; 0.74 is standing.
  - ``target_yaw`` (rad): heading to turn to, in the world frame of
    ``Observation.base_orientation``.
  - ``turning``: SIMPLE's turning flag. With ``|turning| >= 0.1`` the WBC turns
    toward ``target_yaw`` at ``clip((target_yaw - yaw) / 0.5, -1, 1)`` rad/s;
    below it, it holds its heading. It also picks the walking policy over the
    standing one when ``norm([vx, vy, turning]) >= 0.1``.

This is SIMPLE's ``navigate_cmd`` ``[vx, vy, turning, target_yaw]`` plus
``base_height_command``. :func:`psi0_to_action` builds it from Psi0's 36-D
output, :func:`action_to_psi0` goes back.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from hirobot import Action, ControlMode

WAIST_JOINTS = ["waist_yaw_joint", "waist_roll_joint", "waist_pitch_joint"]
LEFT_ARM_JOINTS = [f"left_{j}_joint" for j in (
    "shoulder_pitch", "shoulder_roll", "shoulder_yaw", "elbow",
    "wrist_roll", "wrist_pitch", "wrist_yaw")]
RIGHT_ARM_JOINTS = [n.replace("left_", "right_", 1) for n in LEFT_ARM_JOINTS]
LEFT_HAND_JOINTS = [f"left_hand_{j}_joint" for j in (
    "thumb_0", "thumb_1", "thumb_2", "index_0", "index_1", "middle_0", "middle_1")]
RIGHT_HAND_JOINTS = [n.replace("left_", "right_", 1) for n in LEFT_HAND_JOINTS]
LEFT_LEG_JOINTS = [f"left_{j}_joint" for j in (
    "hip_pitch", "hip_roll", "hip_yaw", "knee", "ankle_pitch", "ankle_roll")]
RIGHT_LEG_JOINTS = [n.replace("left_", "right_", 1) for n in LEFT_LEG_JOINTS]

#: The 31 joints ``parts["upper"]`` commands, in order.
UPPER_JOINTS = (WAIST_JOINTS + LEFT_ARM_JOINTS + RIGHT_ARM_JOINTS
                + LEFT_HAND_JOINTS + RIGHT_HAND_JOINTS)
#: The 43 joints of ``Observation.joint_pos``, SIMPLE's ``joint_qpos`` order.
ALL_JOINTS = LEFT_LEG_JOINTS + RIGHT_LEG_JOINTS + UPPER_JOINTS

#: Keys every action's ``extra`` must carry.
EXTRA_KEYS = ("base_height", "target_yaw", "turning")

#: SIMPLE's standing base height (``DEFAULT_BASE_HEIGHT``), metres.
STAND_HEIGHT = 0.74


def wbc_command(action: Action) -> tuple[np.ndarray, np.ndarray, float]:
    """Check ``action`` and unpack it: ``(upper 31, navigate_cmd 4, base_height)``.

    ``navigate_cmd`` is SIMPLE's ``[vx, vy, turning, target_yaw]``. Raises
    ``ValueError`` on anything missing or misshapen; nothing is guessed.
    """
    if set(action.parts) != {"upper", "base"}:
        raise ValueError(f"a SIMPLE G1 action has parts 'upper' and 'base', got "
                         f"{sorted(action.parts)}")
    missing = [k for k in EXTRA_KEYS if k not in action.extra]
    if missing:
        raise ValueError(f"a SIMPLE G1 action needs extra keys {list(EXTRA_KEYS)}; "
                         f"missing {missing}")
    upper, base = action.parts["upper"], action.parts["base"]
    if upper.mode != ControlMode.POSITION or upper.joint_target is None:
        raise ValueError("parts['upper'] must be POSITION with joint_target")
    q = np.asarray(upper.joint_target, dtype=float)
    if q.shape != (len(UPPER_JOINTS),):
        raise ValueError(f"parts['upper'].joint_target must have {len(UPPER_JOINTS)} "
                         f"values (UPPER_JOINTS order), got shape {q.shape}")
    if base.mode != ControlMode.BASE_VELOCITY or base.base_velocity is None:
        raise ValueError("parts['base'] must be BASE_VELOCITY with base_velocity")
    v = np.asarray(base.base_velocity, dtype=float)
    if v.shape != (3,):
        raise ValueError(f"parts['base'].base_velocity must be [vx, vy, wz], got shape {v.shape}")
    extra = [float(action.extra[k]) for k in EXTRA_KEYS]
    if not (np.all(np.isfinite(q)) and np.all(np.isfinite(v)) and np.all(np.isfinite(extra))):
        raise ValueError("a SIMPLE G1 action has a non-finite value")
    height, target_yaw, turning = extra
    return q, np.array([v[0], v[1], turning, target_yaw]), height


def make_action(upper: Any, vx: float = 0.0, vy: float = 0.0, *, target_yaw: float,
                turning: float = 0.0, base_height: float = STAND_HEIGHT) -> Action:
    """Build a SIMPLE G1 action from its pieces (``upper`` in :data:`UPPER_JOINTS` order)."""
    return Action(
        parts={
            "upper": Action(mode=ControlMode.POSITION,
                            joint_target=np.asarray(upper, dtype=float)),
            "base": Action(mode=ControlMode.BASE_VELOCITY,
                           base_velocity=np.array([vx, vy, 0.0])),
        },
        extra={"base_height": float(base_height), "target_yaw": float(target_yaw),
               "turning": float(turning)},
    )


# Psi0's 36-D action (SIMPLE baselines/psi0_decoupled_wbc.py): [0:14] hands
# (left thumb 0-2, left middle 0-1, left index 0-1, right hand 7 in joint
# order), [14:28] arms (left 7, right 7), [28:31] waist roll, pitch, yaw,
# [31] base height, [32:36] navigate_cmd.
_PSI0_HANDS = np.r_[0:3, 5:7, 3:5, 7:14]  # Psi0 hand slots in UPPER_JOINTS hand order
_PSI0_WAIST = [30, 28, 29]  # Psi0 slots of waist yaw, roll, pitch


def psi0_to_action(vec: Any) -> Action:
    """Psi0's 36-D action to a SIMPLE G1 action, as SIMPLE's Psi0 agent maps it."""
    a = np.asarray(vec, dtype=float)
    if a.shape != (36,):
        raise ValueError(f"a Psi0 action has 36 values, got shape {a.shape}")
    upper = np.concatenate([a[_PSI0_WAIST], a[14:28], a[_PSI0_HANDS]])
    return make_action(upper, a[32], a[33], turning=a[34], target_yaw=a[35],
                       base_height=a[31])


def action_to_psi0(action: Action) -> np.ndarray:
    """Inverse of :func:`psi0_to_action`."""
    q, nav, height = wbc_command(action)
    out = np.zeros(36)
    out[_PSI0_WAIST] = q[:3]
    out[14:28] = q[3:17]
    out[_PSI0_HANDS] = q[17:31]
    out[31] = height
    out[32:36] = nav
    return out
