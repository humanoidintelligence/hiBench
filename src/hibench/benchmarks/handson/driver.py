"""hiRobot driver for HandsOn, a bimanual dexterous-manipulation benchmark.

HandsOn (TsinghuaC3I/HandsOn, commit ``c2d39af``, MIT) is a ROKAE AR5 + Wuji
Hand 1 bimanual platform on NVIDIA Isaac Sim 5.1 / Isaac Lab, with 66 tasks
(Core-50 + Transfer-16) scored by native success checkers at 30 Hz.

Interface: HandsOn's packaged *EEF52* policy boundary
(``handson/handson/eef52.py`` and ``handson/handson/interfaces.py``). An action
is a 52-vector, right side then left: per side, palm position (xyz, m), palm
rotation vector (xyz, rad) and 20 Wuji finger joint targets (rad), as absolute
world commands. The measured state has the same 52-D layout. Observations also
carry three RGB views (front 854x480, two wrist 848x480). We expose the two
palms as :class:`EndEffector` task-space frames (``ControlMode.CARTESIAN`` with
``ee_targets`` + per-hand finger ``joint_target``), matching the EEF52 contract
exactly: no delta, clipping, IK or rescaling on the hiBench side.

Driver vs. upstream evaluator: HandsOn's formal ``handson.evaluation`` runs one
episode per fresh Isaac Sim subprocess and talks to an external policy server
(websocket/HTTP). hiBench needs one in-process, synchronously stepped
:class:`~hirobot.Robot`, so this driver steps HandsOn's in-process
``CONFIG_MAPPING[task]().get_environment(policy_mode=True, image_obs=True)``
wrapper (``handson/handson/tasks/eef52_wrapper.py``), which shares the same
``EEF52Control`` codec and native success as the formal rollout. The paper's
3xP75 time budgets (``budgets.json``) become each task's ``max_steps``; success
is the native ``info['succeed']`` flag. See docs/benchmarks/handson.md for the
protocol pieces this in-process path does not reproduce (paper stable-origin
init, calibrated split-view capture, per-model execution horizons, receipts).

Gripper: HandsOn commands finger joints directly (no 1-DoF gripper), so this
driver carries no ``gripper`` opening; finger targets ride in ``joint_target``
with ``joint_names`` naming the per-hand finger joints.
"""

from __future__ import annotations

import atexit
import os
from collections.abc import Sequence
from typing import Any

import numpy as np
from hirobot import (
    Action,
    Camera,
    ControlMode,
    Embodiment,
    EmbodimentKind,
    EndEffector,
    EndEffectorFrame,
    Joint,
    Observation,
    Robot,
)
from hirobot.core.stamps import Stamp

CONTROL_HZ = 30
_isaac_used = False  # an env (and its Isaac Sim app) was built in this process
STATE_DIM = ACTION_DIM = 52
SIDES = ("right", "left")  # EEF52 order: right block (0:26), then left block (26:52)
_PALM_BODY = {"right": "right_palm_link", "left": "left_palm_link"}

#: The 20 Wuji finger joints per hand, in EEF52 finger-major order (five fingers,
#: four joints each), named as HandsOn's ``eef52.hand_indices`` canonical names.
_FINGER_JOINTS = tuple(f"finger{f}_joint{j}" for f in range(1, 6) for j in range(1, 5))
RIGHT_HAND_JOINTS = tuple(f"right_{j}" for j in _FINGER_JOINTS)
LEFT_HAND_JOINTS = tuple(f"left_{j}" for j in _FINGER_JOINTS)

#: Camera name -> (width, height), HandsOn's three policy views
#: (``eef52.VIEWS`` / the policy contract table).
CAMERAS = {"front": (854, 480), "wrist_left": (848, 480), "wrist_right": (848, 480)}

EE_NAMES = ("right_hand", "left_hand")
_EE_BODY = {"right_hand": _PALM_BODY["right"], "left_hand": _PALM_BODY["left"]}
_EE_FINGERS = {"right_hand": RIGHT_HAND_JOINTS, "left_hand": LEFT_HAND_JOINTS}


def handson_embodiment(cameras: Sequence[str] = tuple(CAMERAS)) -> Embodiment:
    """ROKAE+Wuji bimanual platform as the EEF52 interface drives it.

    40 finger joints (20 per hand) are the actuated joints; each palm is a
    Cartesian end-effector whose ``joints`` are that hand's finger joints. The
    arm DoF are not commanded directly: EEF52 sends absolute world palm poses.
    """
    unknown = sorted(set(cameras) - set(CAMERAS))
    if unknown:
        raise ValueError(f"unknown HandsOn camera(s) {unknown}; one of {list(CAMERAS)}")
    return Embodiment(
        name="handson-rokae-wuji",
        kind=EmbodimentKind.ARM,
        control_hz=CONTROL_HZ,
        floating_base=False,
        joints=[Joint(name=n) for n in RIGHT_HAND_JOINTS + LEFT_HAND_JOINTS],
        end_effectors=[
            EndEffector(name=ee, joints=list(_EE_FINGERS[ee]),
                        frame=EndEffectorFrame(body=_EE_BODY[ee]))
            for ee in EE_NAMES
        ],
        cameras=[Camera(name=c, width=CAMERAS[c][0], height=CAMERAS[c][1], fps=CONTROL_HZ)
                 for c in cameras],
    )


def rotvec_to_xyzw(rotvec: np.ndarray) -> np.ndarray:
    """EEF52 rotation vector (xyz, rad) -> quaternion ``[x, y, z, w]`` (hiRobot).

    Pure-numpy axis-angle exponential map, matching SciPy ``Rotation.from_rotvec``
    (which HandsOn uses in ``eef52.decode_command``) to float tolerance, so
    fake-env tests need no SciPy.
    """
    rv = np.asarray(rotvec, dtype=np.float64).reshape(3)
    theta = float(np.linalg.norm(rv))
    if theta < 1e-12:
        return np.array([0.0, 0.0, 0.0, 1.0])
    axis = rv / theta
    s = np.sin(theta / 2.0)
    return np.array([axis[0] * s, axis[1] * s, axis[2] * s, np.cos(theta / 2.0)])


def xyzw_to_rotvec(quat: np.ndarray) -> np.ndarray:
    """Quaternion ``[x, y, z, w]`` (hiRobot) -> EEF52 rotation vector (xyz, rad).

    Inverse of :func:`rotvec_to_xyzw` (axis-angle log map), numpy only.
    """
    q = np.asarray(quat, dtype=np.float64).reshape(4)
    q = q / np.linalg.norm(q)
    if q[3] < 0:  # pick the shorter rotation (q and -q are the same rotation)
        q = -q
    vec = q[:3]
    sin_half = float(np.linalg.norm(vec))
    if sin_half < 1e-12:
        return np.zeros(3)
    theta = 2.0 * np.arctan2(sin_half, q[3])
    return vec / sin_half * theta


def state_to_ee_poses(state: np.ndarray) -> dict[str, np.ndarray]:
    """Split a measured EEF52 state into per-palm poses ``[x,y,z,qx,qy,qz,qw]``."""
    state = np.asarray(state, dtype=np.float64).reshape(STATE_DIM)
    poses = {}
    for i, side in enumerate(SIDES):
        block = state[i * 26:i * 26 + 26]
        poses[f"{side}_hand"] = np.concatenate([block[:3], rotvec_to_xyzw(block[3:6])])
    return poses


# --------------------------------------------------------------------- backend
# The Isaac Sim env is built behind this indirection so fake-env tests run in the
# plain ``hibench`` env without HandsOn or Isaac Sim installed.


class HandsOnBackend:
    """Build and step HandsOn's in-process EEF52 policy env for one task.

    Wraps ``CONFIG_MAPPING[task]().get_environment(policy_mode=True,
    image_obs=True, headless=True)`` (handson/handson/tasks/config.py). The
    returned Gym wrapper yields ``{state, front, wrist_left, wrist_right}`` and
    takes a 52-D absolute-world EEF52 action; it carries HandsOn's own
    ``EEF52Control`` codec and native success checker.
    """

    def __init__(self, robot: HandsOnRobot) -> None:
        self.robot = robot
        self._env: Any = None
        self._spec: Any = None

    def connect(self) -> None:
        # Each env builds and owns its own SimulationApp, and closing one ends the
        # process, so one task (its trials reuse the env) is all a process can run.
        global _isaac_used
        if _isaac_used:
            raise RuntimeError("Isaac Sim was already started in this process and HandsOn "
                               "envs cannot share it; run one HandsOn task per process "
                               "(--tasks N)")
        from handson.tasks import CONFIG_MAPPING
        from handson.tasks.registry import TASKS

        _isaac_used = True
        self._spec = TASKS[self.robot.task]
        os.environ.setdefault("OMNI_KIT_ACCEPT_EULA", "YES")
        # Kit's Vulkan renderer counts physical GPUs and ignores CUDA_VISIBLE_DEVICES;
        # without this it finds no device and blocks on an error dialog.
        visible = os.environ.get("CUDA_VISIBLE_DEVICES", "").split(",")[0].strip()
        if visible.isdigit():
            os.environ.setdefault("HANDSON_ISAACSIM_RENDERER_GPU", visible)
        # Same constructor arguments as handson.evaluation.native.construct, except
        # image_obs=True (the in-process wrapper returns the three views).
        self._env = CONFIG_MAPPING[self.robot.task]().get_environment(
            policy_mode=True, render_mode="rgb_array", randomize=True, image_obs=True,
            hand_type="wuji1", headless=True, launch_isaac=True,
            isaac_device=self.robot.device, control_dt=1 / CONTROL_HZ,
            wrist_camera_output_size=CAMERAS["wrist_left"],
        )
        if self.robot.max_steps is not None:
            # handson.evaluation.native.run_episode replaces the native time limit
            # with the task's 3xP75 budget before the rollout. Ours sits one step
            # past the budget: at exactly the budget the env would end the episode
            # itself and the runner would log ``done``; this way the runner's own
            # budget ends it first (``max_steps``), with the same outcome.
            self._env.unwrapped._time_limit = (int(self.robot.max_steps) + 1) / CONTROL_HZ

    def reset(self, seed: int) -> dict[str, Any]:
        obs, _info = self._env.reset(seed=int(seed))
        return self._pack(obs, succeed=False)

    def step(self, action: np.ndarray) -> dict[str, Any]:
        obs, _reward, terminated, truncated, info = self._env.step(action)
        # Task-specific terminal flags (t11's c12_direct_hand_contact), as
        # handson.evaluation.task_adapters.terminal_reason reads them.
        flag = self._spec.terminal_contact_flag
        if flag and (info.get(flag) or getattr(self._env.unwrapped, "_" + flag, False)):
            terminated = True
        return self._pack(obs, succeed=bool(info.get("succeed", False)),
                          terminated=bool(terminated), truncated=bool(truncated))

    def _pack(self, obs: dict[str, Any], *, succeed: bool,
              terminated: bool = False, truncated: bool = False) -> dict[str, Any]:
        return {
            "state": np.asarray(obs["state"], dtype=np.float32),
            "images": {view: np.asarray(obs[view]) for view in self.robot.camera_names},
            "succeed": succeed,
            "terminated": terminated,
            "truncated": truncated,
        }

    def close(self) -> None:
        if self._env is not None:
            # The env's close() closes the SimulationApp, which ends the process
            # there and then: the runner would never record this episode or write
            # the summary. Close it at interpreter exit instead.
            atexit.register(self._env.close)
            self._env = None


# ----------------------------------------------------------------------- robot


class HandsOnRobot(Robot):
    """Drive one HandsOn task through the hiRobot :class:`Robot` interface.

    Args:
        task: HandsOn task id (``t01_...`` core or ``eval_...`` transfer).
        cameras: Views to return (all three EEF52 views by default).
        device: Isaac Sim device (``cuda:0``).
        instruction: Task language shown to the policy; the task's canonical
            paper instruction by default.
        backend: Factory ``(robot) -> backend``; tests inject a fake one.
    """

    simulated = True
    action_modes = (ControlMode.CARTESIAN,)
    direct_joints = RIGHT_HAND_JOINTS + LEFT_HAND_JOINTS

    def __init__(self, task: str, cameras: Sequence[str] = tuple(CAMERAS),
                 device: str = "cuda:0", instruction: str = "",
                 max_steps: int | None = None, backend: Any = None) -> None:
        self.task = task
        self.camera_names = tuple(cameras)
        self.device = device
        self.instruction = instruction or task
        self.max_steps = max_steps
        self._embodiment = handson_embodiment(self.camera_names)
        self._backend_factory = backend
        self._sim: Any = None
        self._state: np.ndarray | None = None
        self._obs_raw: dict[str, Any] | None = None
        self._ticks = 0
        self._seq = 0
        self.reward = 0.0
        self.success = False
        self.done = False

    @property
    def embodiment(self) -> Embodiment:
        return self._embodiment

    def now(self) -> float:
        """Simulated seconds since the last reset (one control tick per action)."""
        return self._ticks / CONTROL_HZ

    # ------------------------------------------------------------- lifecycle

    def connect(self) -> None:
        if self._sim is not None:
            return
        self._sim = (self._backend_factory(self) if self._backend_factory is not None
                     else HandsOnBackend(self))
        self._sim.connect()

    def disconnect(self) -> None:
        if self._sim is not None:
            self._sim.close()
            self._sim = None
        self._obs_raw = None

    def reset(self, seed: int | None = None) -> None:
        if self._sim is None:
            raise RuntimeError("HandsOnRobot.connect() must be called before reset().")
        self._obs_raw = self._sim.reset(0 if seed is None else int(seed))
        self._state = self._obs_raw["state"].copy()
        self._ticks = 0
        self._seq += 1
        self._update_flags(latch=False)

    # --------------------------------------------------------------- observe

    def get_observation(self) -> Observation:
        if self._obs_raw is None:
            raise RuntimeError("HandsOnRobot.reset() must be called before get_observation().")
        state = self._state
        ee_poses = state_to_ee_poses(state)
        # joint_pos: the 40 measured finger joints, right hand then left, in
        # embodiment order (positions 6:26 of each 26-value EEF52 block).
        fingers = np.concatenate([state[0:26][6:26], state[26:52][6:26]]).astype(np.float32)
        stamp = Stamp(self.now(), self._seq)
        return Observation(
            joint_pos=fingers,
            ee_poses={n: p.astype(np.float32) for n, p in ee_poses.items()},
            images={c: self._obs_raw["images"][c] for c in self.camera_names},
            instruction=self.instruction,
            stamps={"body": stamp, **{c: stamp for c in self.camera_names}},
            extra={"eef52_state": state.astype(np.float32)},
        )

    # --------------------------------------------------------------- command

    def hold(self) -> None:
        """Re-command the current measured palm poses and finger joints (one tick)."""
        state = self._require_state()
        ee = state_to_ee_poses(state)
        fingers = np.concatenate([state[0:26][6:26], state[26:52][6:26]])
        self.send_action(Action(
            mode=ControlMode.CARTESIAN,
            ee_targets={n: ee[n].copy() for n in EE_NAMES},
            joint_target=fingers.astype(np.float64),
            joint_names=list(self.direct_joints),
        ))

    def _require_state(self) -> np.ndarray:
        if self._sim is None or self._state is None:
            raise RuntimeError("HandsOnRobot.reset() must be called before send_action().")
        return self._state

    def _action_to_eef52(self, action: Action) -> np.ndarray:
        """Assemble a 52-D absolute-world EEF52 command from a CARTESIAN action.

        Palm poses come from ``ee_targets[{side}_hand]`` ([x,y,z,qx,qy,qz,qw]);
        finger targets from ``joint_target`` (named by ``joint_names``, else all
        40 in embodiment order). Unspecified fingers hold the measured value.
        """
        state = self._require_state()
        missing = [n for n in EE_NAMES if n not in action.ee_targets]
        if missing:
            raise ValueError(f"CARTESIAN needs ee_targets for both palms; missing {missing}")
        fingers = {"right": state[0:26][6:26].copy(), "left": state[26:52][6:26].copy()}
        if action.joint_target is not None:
            target = np.asarray(action.joint_target, dtype=np.float64).reshape(-1)
            names = action.joint_names or list(self.direct_joints)
            if target.shape[0] != len(names):
                raise ValueError(f"joint_target has {target.shape[0]} values for "
                                 f"{len(names)} joint_names")
            index = {n: k for k, n in enumerate(self.direct_joints)}
            per_side = {"right": dict(zip(RIGHT_HAND_JOINTS, range(20))),
                        "left": dict(zip(LEFT_HAND_JOINTS, range(20)))}
            for name, value in zip(names, target):
                if name not in index:
                    raise ValueError(f"unknown HandsOn finger joint {name!r}")
                side = "right" if name in per_side["right"] else "left"
                fingers[side][per_side[side][name]] = value
        command = np.zeros(ACTION_DIM, dtype=np.float32)
        for i, side in enumerate(SIDES):
            pose = np.asarray(action.ee_targets[f"{side}_hand"], dtype=np.float64).reshape(-1)
            if pose.shape[0] != 7:
                raise ValueError(f"ee_targets[{side}_hand] has {pose.shape[0]} values, expected 7")
            block = command[i * 26:i * 26 + 26]
            block[:3] = pose[:3]
            block[3:6] = xyzw_to_rotvec(pose[3:7])
            block[6:26] = fingers[side]
        return command

    def _send_action(self, action: Action) -> None:
        if action.mode != ControlMode.CARTESIAN:
            raise ValueError(f"HandsOn takes CARTESIAN actions, got {action.mode}")
        self._step(self._action_to_eef52(action))

    def _idle_step(self) -> None:
        """Advance one tick holding the current measured EEF52 command."""
        state = self._require_state()
        hold = state.copy()
        self._step(hold)

    def _step(self, command: np.ndarray) -> None:
        self._obs_raw = self._sim.step(np.asarray(command, dtype=np.float32))
        self._state = self._obs_raw["state"].copy()
        self._ticks += 1
        self._update_flags(latch=True)

    def _update_flags(self, *, latch: bool) -> None:
        raw = self._obs_raw or {}
        succeed = bool(raw.get("succeed", False))
        if latch:
            self.success = self.success or succeed
        else:
            self.success = succeed
        # HandsOn's evaluator stops on native terminated or truncated
        # (task_adapters.terminal_reason).
        self.done = (self.success or bool(raw.get("terminated", False))
                     or bool(raw.get("truncated", False)))
        self.reward = 1.0 if self.success else 0.0

    def set_gains(self, kp, kd) -> None:
        pass
