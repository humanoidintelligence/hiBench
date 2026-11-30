"""Static Adroit tables: joints, cameras, protocols. No simulator import.

The joint rows are the actuators of Gymnasium-Robotics' ``AdroitHand*-v1`` models
(gymnasium-robotics 1.4.2), in actuator order: name, actuator ``ctrlrange``,
joint axis, parent body; the real-sim test checks them against the model. The
actuated joints are the first ``nu`` entries of ``qpos`` in every task.
"""

from __future__ import annotations

import math
from typing import NamedTuple

TASKS = ("pen", "door", "hammer", "relocate")
#: Tasks the default task set runs (DP3 reports pen / door / hammer).
DEFAULT_TASKS = ("pen", "door", "hammer")

#: Gymnasium-Robotics env class per task (``gymnasium_robotics.envs.adroit_hand``).
ENV_CLASSES = {
    "pen": ("adroit_pen", "AdroitHandPenEnv"),
    "door": ("adroit_door", "AdroitHandDoorEnv"),
    "hammer": ("adroit_hammer", "AdroitHandHammerEnv"),
    "relocate": ("adroit_relocate", "AdroitHandRelocateEnv"),
}

INSTRUCTIONS = {
    "pen": "reposition the pen in the hand to match the target orientation",
    "door": "undo the latch and swing the door open",
    "hammer": "pick up the hammer and drive the nail into the board",
    "relocate": "move the ball to the target position",
}

#: Height (m) under which the pen counts as dropped; mj_envs pen_v0 ends the episode there.
PEN_DROP_Z = 0.075

_X, _Y, _Z = (1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0)

#: (name, ctrlrange, axis, parent body) of the 24 wrist and finger joints, shared by all tasks.
HAND_JOINTS = [
    ("WRJ1", (-0.524, 0.175), _Y, "forearm"),
    ("WRJ0", (-0.79, 0.61), _X, "wrist"),
    ("FFJ3", (-0.44, 0.44), _Y, "palm"),
    ("FFJ2", (0.0, 1.6), _X, "ffknuckle"),
    ("FFJ1", (0.0, 1.6), _X, "ffproximal"),
    ("FFJ0", (0.0, 1.6), _X, "ffmiddle"),
    ("MFJ3", (-0.44, 0.44), _Y, "palm"),
    ("MFJ2", (0.0, 1.6), _X, "mfknuckle"),
    ("MFJ1", (0.0, 1.6), _X, "mfproximal"),
    ("MFJ0", (0.0, 1.6), _X, "mfmiddle"),
    ("RFJ3", (-0.44, 0.44), _Y, "palm"),
    ("RFJ2", (0.0, 1.6), _X, "rfknuckle"),
    ("RFJ1", (0.0, 1.6), _X, "rfproximal"),
    ("RFJ0", (0.0, 1.6), _X, "rfmiddle"),
    ("LFJ4", (0.0, 0.7), (0.571, 0.0, 0.821), "palm"),
    ("LFJ3", (-0.44, 0.44), _Y, "lfmetacarpal"),
    ("LFJ2", (0.0, 1.6), _X, "lfknuckle"),
    ("LFJ1", (0.0, 1.6), _X, "lfproximal"),
    ("LFJ0", (0.0, 1.6), _X, "lfmiddle"),
    ("THJ4", (-1.0, 1.0), (0.0, 0.0, -1.0), "palm"),
    ("THJ3", (0.0, 1.3), _X, "thbase"),
    ("THJ2", (-0.26, 0.26), _X, "thproximal"),
    ("THJ1", (-0.52, 0.52), _Y, "thhub"),
    ("THJ0", (-1.571, 0.0), _Y, "thmiddle"),
]

#: Arm joints before the hand joints (ARTx..z slide, ARRx..z hinge on the forearm).
ARM_JOINTS = {
    "pen": [],
    "door": [
        ("ARTz", (-0.3, 0.5), _Z, "world"),
        ("ARRx", (-0.75, 0.75), _X, "world"),
        ("ARRy", (-0.75, 0.75), _Y, "world"),
        ("ARRz", (-1.0, 2.0), _Z, "world"),
    ],
    "hammer": [
        ("ARRx", (-0.4, 0.25), _X, "world"),
        ("ARRy", (-0.3, 0.3), _Y, "world"),
    ],
    "relocate": [
        ("ARTx", (-0.25, 0.25), _X, "world"),
        ("ARTy", (0.0, 0.2), _Y, "world"),
        ("ARTz", (-0.3, 0.5), _Z, "world"),
        ("ARRx", (-0.75, 0.75), _X, "world"),
        ("ARRy", (-0.75, 0.75), _Y, "world"),
        ("ARRz", (-0.75, 0.75), _Z, "world"),
    ],
}


def joint_rows(task: str) -> list[tuple]:
    """Actuated joints of ``task`` in actuator (= ``qpos``) order."""
    return ARM_JOINTS[task] + HAND_JOINTS


# ------------------------------------------------------------------ cameras


class CameraPose(NamedTuple):
    """A world-fixed MuJoCo camera: position and MuJoCo quaternion ``[w, x, y, z]``."""

    pos: tuple[float, float, float]
    quat: tuple[float, float, float, float]
    fovy: float = 45.0


def euler_xyz_quat(euler: tuple[float, float, float]) -> tuple[float, float, float, float]:
    """MuJoCo's ``euler=`` (default ``eulerseq="xyz"``, intrinsic) as ``[w, x, y, z]``."""
    q = (1.0, 0.0, 0.0, 0.0)
    for axis, angle in enumerate(euler):
        v = [0.0, 0.0, 0.0]
        v[axis] = math.sin(angle / 2)
        q = quat_mul(q, (math.cos(angle / 2), *v))
    return q


def quat_mul(a: tuple, b: tuple) -> tuple[float, float, float, float]:
    """Hamilton product of two ``[w, x, y, z]`` quaternions."""
    aw, ax, ay, az = a
    bw, bx, by, bz = b
    return (aw * bw - ax * bx - ay * by - az * bz,
            aw * bx + ax * bw + ay * bz - az * by,
            aw * by - ax * bz + ay * bw + az * bx,
            aw * bz + ax * by - ay * bx + az * bw)


def optical_quat_xyzw(mj_quat: tuple) -> tuple[float, float, float, float]:
    """MuJoCo camera orientation -> hiRobot ``CameraMount.quat`` (OpenCV optical frame, xyzw).

    A MuJoCo camera looks along its ``-z`` with ``+y`` up; the OpenCV optical
    frame looks along ``+z`` with ``+y`` down: a half turn about the camera's x.
    """
    w, x, y, z = quat_mul(mj_quat, (0.0, 1.0, 0.0, 0.0))
    return (x, y, z, w)


_VIL_QUAT = (0.92388, 0.382683, 0.0, 0.0)

#: Cameras of Gymnasium-Robotics' XML (all four tasks), as written there.
GYM_CAMERAS = {
    "fixed": CameraPose((0.0, -0.7, 0.7), _VIL_QUAT),
    "vil_camera": CameraPose((0.0, -1.2, 1.2), _VIL_QUAT),
}

#: DP3's cameras (mj_envs fork, ``third_party/rrl-dependencies/mj_envs/mj_envs/
#: hand_manipulation_suite/assets/DAPG_*.xml``) that Gymnasium's XML lacks or
#: places elsewhere. The driver adds or moves them with MjSpec for ``protocol=dp3``.
DP3_CAMERAS = {
    "pen": {"vil_camera": CameraPose((0.0, -0.8, 0.8), _VIL_QUAT)},
    "door": {"top": CameraPose((0.0, 0.0, 1.5), euler_xyz_quat((0.0, 0.0, 3.14)))},
    "hammer": {"top": CameraPose((0.0, 0.0, 1.1), euler_xyz_quat((0.0, 0.0, 3.14)))},
    "relocate": {"cam1": CameraPose((0.0, -0.04, -1.0), euler_xyz_quat((-3.14, 0.0, 3.14)))},
}

#: The camera DP3 renders its point cloud from (DP3 ``env/adroit/adroit.py:235``).
DP3_DEFAULT_CAMERA = {"pen": "vil_camera", "door": "top", "hammer": "top", "relocate": "cam1"}


def cameras_for(task: str, protocol: str) -> dict[str, CameraPose]:
    """Every camera the task's model has under ``protocol``."""
    cams = dict(GYM_CAMERAS)
    if protocol == "dp3":
        cams.update(DP3_CAMERAS[task])
    return cams


# ---------------------------------------------------------------- protocols


class Protocol(NamedTuple):
    """One published evaluation of the Adroit tasks.

    Attributes:
        repeats: Simulator env steps (``frame_skip`` 5 x 2 ms each) per policy action.
        max_steps: Policy actions per episode, per task.
        trials: Episodes per task.
        hold_steps: ``None``: success is ``goal_achieved`` at the last env step
            (DP3). Otherwise per task: success once ``goal_achieved`` held on
            more than that many env steps (D4RL ``evaluate_success``).
        pen_orientation_only: Pen goal ignores the position term (DP3's mj_envs fork).
        door_open: Door hinge angle (rad) that counts as open, and whether it is strict.
    """

    repeats: int
    max_steps: dict
    trials: int
    hold_steps: dict | None
    pen_orientation_only: bool
    door_open: tuple[float, bool]


PROTOCOLS = {
    # DP3 (Ze et al., RSS 2024), github.com/YanjieZe/3D-Diffusion-Policy:
    # env_runner/adroit_runner.py (20 episodes, success = last goal_achieved),
    # env/adroit/adroit.py:231 (num_repeats=2), mj_envs __init__.py (TimeLimit 200 /
    # pen 100 env steps -> 100 / 50 actions), pen_v0.py:92, door_v0.py:77.
    "dp3": Protocol(
        repeats=2,
        max_steps={"pen": 50, "door": 100, "hammer": 100, "relocate": 100},
        trials=20,
        hold_steps=None,
        pen_orientation_only=True,
        door_open=(1.4, True),
    ),
    # D4RL / DAPG (Rajeswaran et al., RSS 2018): d4rl/hand_manipulation_suite/
    # __init__.py:11 (MAX_STEPS), *_v0.py evaluate_success (> 20 pen, > 25 others),
    # hand_dapg dapg/examples/dapg.txt (eval_rollouts 25); thresholds as in
    # Gymnasium-Robotics v1.
    "d4rl": Protocol(
        repeats=1,
        max_steps={"pen": 100, "door": 200, "hammer": 200, "relocate": 200},
        trials=25,
        hold_steps={"pen": 20, "door": 25, "hammer": 25, "relocate": 25},
        pen_orientation_only=False,
        door_open=(1.35, False),
    ),
}

#: Gymnasium-Robotics' MuJoCo timestep x frame_skip: seconds per env step.
ENV_DT = 0.01

#: DP3's ``n_obs_steps``: its runner averages ``goal_achieved`` over the last that
#: many actions of an episode (``dict_take_last_n`` in multistep_wrapper.py).
DP3_SCORE_ACTIONS = 2


def pen_goal(dist: float, orien_similarity: float, protocol: Protocol) -> bool:
    """Pen at the goal: orientation within ~18 deg (and near the goal position for D4RL)."""
    if orien_similarity <= 0.95:
        return False
    return protocol.pen_orientation_only or dist < 0.075


def door_goal(angle: float, protocol: Protocol) -> bool:
    """Door open: hinge angle past the protocol's threshold."""
    threshold, strict = protocol.door_open
    return angle > threshold if strict else angle >= threshold
