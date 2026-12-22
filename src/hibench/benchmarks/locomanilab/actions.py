"""The LocoManiLab G1 action: one timestep of a whole-body controller's command space.

LocoManiLab's G1 balances itself: a whole-body controller (WBC) in the
environment turns one command per 50 Hz control step into joint targets, and
the fingers are driven directly. Which command a policy sends is fixed by the
WBC (the benchmark option ``wbc``), because the training data was recorded in
that WBC's command space. Every command is an :class:`~hirobot.Action`:

* ``sonic`` (``motion_token``, the benchmark's default): ``MOTION_LATENT``,
  ``latent`` = SONIC's 64-D motion token, decoded by the SONIC decoder (the
  encoder is skipped). Tokens beyond ``|1.25|`` are outside the training range.
* ``heft`` (``ref_qpos``): ``MOTION_CLIP`` with a one-frame joint-space
  :class:`~hirobot.MotionClip`: ``joint_names`` = the 29 body joints
  (:data:`BODY_JOINTS`), ``joint_pos`` ``(1, 29)`` rad, ``root_pos`` ``(1, 3)`` m
  and ``root_quat`` ``(1, 4)`` ``[x, y, z, w]``: the reference root in the
  episode's own frame (the first frame of the episode is the origin, yaw 0).
* ``amo`` (``velocity_cmd``): ``parts["base"]`` ``BASE_VELOCITY``,
  ``base_velocity`` = ``[vx, vy, wz]`` (torso frame, m/s, m/s, rad/s);
  ``parts["upper"]`` ``POSITION``, 14 arm targets (rad) in :data:`ARM_JOINTS`
  order; ``extra`` (optional, on the top-level action) ``target_yaw`` (rad,
  relative to the episode's start heading), ``rpy`` (3, torso roll/pitch/yaw
  command, rad) and ``height`` (m). A missing optional key falls back to the
  controller's own default, as upstream's adapter does.

  Under ``amo`` the driver also takes the two plain modes it lists in
  ``action_modes``, for a generic client that knows no parts
  (:func:`compose_amo` builds the parts form): a plain ``BASE_VELOCITY``
  action, whose arms keep their last commanded targets (before any, the
  measured arm positions) and whose hands keep theirs; and a plain
  ``POSITION`` action, ``joint_target`` over the 43 :data:`STATE_JOINTS`, of
  which the 14 arm and 14 hand values are sent with base velocity 0. Its 15 leg
  and waist values are ignored: the WBC owns those joints.

Fingers, under every WBC: 14 position targets (rad) for :data:`HAND_JOINTS`
(left 7 then right 7, Dex3 order), named in ``Action.joint_names`` with values in
``joint_target`` (``direct_joints``). Under ``amo`` they go in ``parts["hands"]``
(``POSITION``) because an action with parts carries nothing else. An action
without them keeps the hands open, as upstream's client does when a model
predicts no hands.

:func:`to_wbc_action` turns an Action into the dict upstream's
``G1BridgeComposite.set_vla_action`` takes; :func:`from_wbc_action` goes back.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from hirobot import Action, ControlMode, MotionClip

#: The 29 G1 body joints, ``g1_bridge.g1_runtime.G1_JOINT_NAMES`` order.
LEFT_LEG = [f"left_{j}_joint" for j in (
    "hip_pitch", "hip_roll", "hip_yaw", "knee", "ankle_pitch", "ankle_roll")]
RIGHT_LEG = [n.replace("left_", "right_", 1) for n in LEFT_LEG]
WAIST = ["waist_yaw_joint", "waist_roll_joint", "waist_pitch_joint"]
LEFT_ARM = [f"left_{j}_joint" for j in (
    "shoulder_pitch", "shoulder_roll", "shoulder_yaw", "elbow",
    "wrist_roll", "wrist_pitch", "wrist_yaw")]
RIGHT_ARM = [n.replace("left_", "right_", 1) for n in LEFT_ARM]
BODY_JOINTS = LEFT_LEG + RIGHT_LEG + WAIST + LEFT_ARM + RIGHT_ARM

#: Dex3 fingers, ``sim2real.utils.dex3.DEX3_JOINT_NAMES`` order (thumb, index, middle).
LEFT_HAND = [f"left_hand_{j}_joint" for j in (
    "thumb_0", "thumb_1", "thumb_2", "index_0", "index_1", "middle_0", "middle_1")]
RIGHT_HAND = [n.replace("left_", "right_", 1) for n in LEFT_HAND]
HAND_JOINTS = LEFT_HAND + RIGHT_HAND
ARM_JOINTS = LEFT_ARM + RIGHT_ARM

#: ``Observation.joint_pos``: LocoManiLab's 43-entry state (``sonic_state_43``),
#: the fingers between the arms.
STATE_JOINTS = LEFT_LEG + RIGHT_LEG + WAIST + LEFT_ARM + LEFT_HAND + RIGHT_ARM + RIGHT_HAND

#: WBC option -> (g1_backend backend, its command space).
WBCS = {"sonic": "motion_token", "heft": "ref_qpos", "amo": "velocity_cmd"}
#: The SONIC token width and the range recorded tokens stay inside.
TOKEN_DIM = 64
TOKEN_ABS_MAX = 1.25
AMO_EXTRA = {"target_yaw": 1, "rpy": 3, "height": 1}


def _vector(value: Any, n: int, what: str) -> np.ndarray:
    v = np.asarray(value, dtype=np.float32).reshape(-1)
    if v.shape != (n,):
        raise ValueError(f"{what} must have {n} values, got shape {v.shape}")
    if not np.all(np.isfinite(v)):
        raise ValueError(f"{what} has a non-finite value")
    return v


def _hands(action: Action) -> tuple[np.ndarray, np.ndarray] | None:
    """``(left 7, right 7)`` finger targets named in ``joint_names``, or None."""
    if action.joint_names is None:
        return None
    if list(action.joint_names) != HAND_JOINTS:
        raise ValueError(f"joint_names must be the 14 HAND_JOINTS in order, "
                         f"got {action.joint_names}")
    q = _vector(action.joint_target, len(HAND_JOINTS), "hand joint_target")
    return q[:7], q[7:]


def _amo(action: Action) -> dict[str, np.ndarray]:
    parts = set(action.parts)
    if not {"base", "upper"} <= parts or parts - {"base", "upper", "hands"}:
        raise ValueError(f"an amo action has parts 'base', 'upper' and optionally "
                         f"'hands', got {sorted(parts)}")
    base, upper = action.parts["base"], action.parts["upper"]
    if base.mode != ControlMode.BASE_VELOCITY or base.base_velocity is None:
        raise ValueError("parts['base'] must be BASE_VELOCITY with base_velocity")
    v = _vector(base.base_velocity, 3, "parts['base'].base_velocity")
    if upper.mode != ControlMode.POSITION or upper.joint_target is None:
        raise ValueError("parts['upper'] must be POSITION with joint_target")
    arms = _vector(upper.joint_target, len(ARM_JOINTS), "parts['upper'].joint_target")
    out = {"torso_vx": v[:1], "torso_vy": v[1:2], "torso_vyaw": v[2:],
           "left_arm": arms[:7], "right_arm": arms[7:]}
    for key, n in AMO_EXTRA.items():
        if key in action.extra:
            out[key] = _vector(action.extra[key], n, f"extra[{key!r}]")
    hands = action.parts.get("hands")
    if hands is not None:
        if hands.mode != ControlMode.POSITION or hands.joint_target is None:
            raise ValueError("parts['hands'] must be POSITION with joint_target")
        q = _vector(hands.joint_target, len(HAND_JOINTS), "parts['hands'].joint_target")
        out.update(left_hand_joints=q[:7], right_hand_joints=q[7:])
    return out


#: Indices of the arm and hand joints in :data:`STATE_JOINTS`.
ARM_IN_STATE = [STATE_JOINTS.index(n) for n in ARM_JOINTS]
HAND_IN_STATE = [STATE_JOINTS.index(n) for n in HAND_JOINTS]
#: The amo velocity command upstream's teleop records (``g1_bridge/backends/amo.py``
#: ``_amo_scale_vx`` / ``_vy`` / ``_vyaw``): the training data stays inside these.
AMO_VELOCITY_MAX = (0.6, 0.5, 0.5)


def compose_amo(action: Action, arms: Any, hands: Any = None) -> Action:
    """The parts form of an amo ``action``; a parts action comes back unchanged.

    ``arms`` (14, :data:`ARM_JOINTS`) and ``hands`` (14 or ``None``,
    :data:`HAND_JOINTS`) are what a plain action leaves where they were: the last
    commanded targets. A plain ``BASE_VELOCITY`` action keeps them (hand targets
    named in ``joint_names`` replace ``hands``); a plain ``POSITION`` action over
    the 43 :data:`STATE_JOINTS` replaces both and stops the base. Raises
    ``ValueError`` on any other action.
    """
    if action.parts:
        return action
    if action.mode == ControlMode.BASE_VELOCITY:
        if action.base_velocity is None:
            raise ValueError("an amo BASE_VELOCITY action needs base_velocity [vx, vy, wz]")
        v = _vector(action.base_velocity, 3, "base_velocity")
        named = _hands(action)
        if named is not None:
            hands = np.concatenate(named)
    elif action.mode == ControlMode.POSITION:
        if action.joint_target is None:
            raise ValueError("an amo POSITION action needs joint_target")
        q = _vector(action.joint_target, len(STATE_JOINTS),
                    "joint_target (the 43 STATE_JOINTS)")
        v = np.zeros(3, dtype=np.float32)
        arms, hands = q[ARM_IN_STATE], q[HAND_IN_STATE]
    else:
        raise ValueError(f"an amo action has parts 'base', 'upper' and optionally 'hands', "
                         f"or is a plain base_velocity or position action; got mode "
                         f"{action.mode.value!r}")
    parts = {"base": Action(mode=ControlMode.BASE_VELOCITY, base_velocity=v),
             "upper": Action(mode=ControlMode.POSITION,
                             joint_target=_vector(arms, len(ARM_JOINTS), "arms"))}
    if hands is not None:
        parts["hands"] = Action(mode=ControlMode.POSITION,
                                joint_target=_vector(hands, len(HAND_JOINTS), "hands"))
    return Action(parts=parts, extra=dict(action.extra))


def to_wbc_action(action: Action, wbc: str) -> dict[str, np.ndarray]:
    """Check ``action`` against ``wbc``'s command space; return the dict upstream applies.

    Raises ``ValueError`` on a wrong mode, a missing field or a misshapen value.
    """
    if wbc not in WBCS:
        raise ValueError(f"wbc must be one of {sorted(WBCS)}, got {wbc!r}")
    if wbc == "amo":
        return _amo(action)
    if action.parts:
        raise ValueError(f"a {wbc} action takes no parts (amo's command does)")
    out: dict[str, np.ndarray] = {}
    if wbc == "sonic":
        if action.mode != ControlMode.MOTION_LATENT or action.latent is None:
            raise ValueError("a sonic action is MOTION_LATENT with latent (the 64-D token)")
        out["motion_token"] = _vector(action.latent, TOKEN_DIM, "latent")
    else:
        clip = action.motion
        if action.mode != ControlMode.MOTION_CLIP or clip is None:
            raise ValueError("a heft action is MOTION_CLIP with a one-frame joint-space motion")
        if clip.space != "joint" or list(clip.joint_names or []) != BODY_JOINTS:
            raise ValueError("a heft motion is space 'joint' over the 29 BODY_JOINTS in order")
        if clip.joint_pos is None or clip.root_pos is None or clip.root_quat is None:
            raise ValueError("a heft motion needs joint_pos, root_pos and root_quat")
        if len(clip.joint_pos) != 1:
            raise ValueError(f"a heft motion is one frame per step, got {len(clip.joint_pos)}")
        x, y, z, w = _vector(clip.root_quat, 4, "motion.root_quat")
        out.update(ref_root_pos=_vector(clip.root_pos, 3, "motion.root_pos"),
                   ref_root_quat=np.array([w, x, y, z], dtype=np.float32),  # -> wxyz
                   ref_joint_pos=_vector(clip.joint_pos, len(BODY_JOINTS), "motion.joint_pos"))
    hands = _hands(action)
    if hands is not None:
        out.update(left_hand_joints=hands[0], right_hand_joints=hands[1])
    return out


def from_wbc_action(cmd: dict[str, Any], wbc: str, fps: float = 50.0) -> Action:
    """The Action for one timestep of ``wbc``'s command dict (a model's output, say).

    Hands are read from ``{left,right}_hand_joints``, ``{left,right}_hand`` or
    ``hands`` (14), the spellings upstream's backends accept.
    """
    if wbc not in WBCS:
        raise ValueError(f"wbc must be one of {sorted(WBCS)}, got {wbc!r}")
    hands = None
    for left, right in (("left_hand_joints", "right_hand_joints"), ("left_hand", "right_hand")):
        if left in cmd and right in cmd:
            hands = np.concatenate([_vector(cmd[left], 7, left), _vector(cmd[right], 7, right)])
            break
    if hands is None and "hands" in cmd:
        hands = _vector(cmd["hands"], 14, "hands")
    named = {} if hands is None else {"joint_names": list(HAND_JOINTS), "joint_target": hands}
    if wbc == "sonic":
        return Action(mode=ControlMode.MOTION_LATENT,
                      latent=_vector(cmd["motion_token"], TOKEN_DIM, "motion_token"), **named)
    if wbc == "heft":
        w, x, y, z = _vector(cmd["ref_root_quat"], 4, "ref_root_quat")
        clip = MotionClip(fps=fps, space="joint", joint_names=list(BODY_JOINTS),
                          joint_pos=_vector(cmd["ref_joint_pos"], 29, "ref_joint_pos")[None],
                          root_pos=_vector(cmd["ref_root_pos"], 3, "ref_root_pos")[None],
                          root_quat=np.array([[x, y, z, w]], dtype=np.float32))
        return Action(mode=ControlMode.MOTION_CLIP, motion=clip, **named)
    v = np.array([float(np.asarray(cmd[k]).reshape(-1)[0])
                  for k in ("torso_vx", "torso_vy", "torso_vyaw")], dtype=np.float32)
    arms = np.concatenate([_vector(cmd["left_arm"], 7, "left_arm"),
                           _vector(cmd["right_arm"], 7, "right_arm")])
    parts = {"base": Action(mode=ControlMode.BASE_VELOCITY, base_velocity=v),
             "upper": Action(mode=ControlMode.POSITION, joint_target=arms)}
    if hands is not None:
        parts["hands"] = Action(mode=ControlMode.POSITION, joint_target=hands)
    extra = {k: _vector(cmd[k], n, k) for k, n in AMO_EXTRA.items() if k in cmd}
    return Action(parts=parts, extra=extra)
