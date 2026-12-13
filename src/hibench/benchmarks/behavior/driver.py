"""hiRobot driver for the BEHAVIOR Challenge 2026: one B100 activity on Galaxea R1Pro in OmniGibson.

BEHAVIOR-1K (``StanfordVL/BEHAVIOR-1K`` at ``fe66cc745``, tag v3.9.4) evaluates a policy
with ``omnigibson.eval.eval``, which drives ``omnigibson.eval.evaluator.BatchedEvaluator``
against a websocket policy server. This driver builds the same ``BatchedEvaluator``
in-process (``num_envs=1``, the zero-action ``LocalPolicy`` so nothing listens on a
socket) and steps it one action at a time, so instance loading, settling, the
controllers, observations, success and the metrics are upstream's own code:

* ``reset(seed)``: ``seed`` is the task-instance id (301..340 for the test splits, see
  :mod:`.tasks`). It calls ``BatchedEvaluator.load_batch({0: seed})``
  (``evaluator.py`` L633-674: robot reset, the instance's TRO state, a 25-substep
  settle, ``env.reset``, metric reset), after re-seeding Python / NumPy / Torch with
  the eval seed 0 as ``eval.py`` does once per process;
* ``send_action``: ``BatchedEvaluator._step_fn([0], policy_result=action)``
  (L506-539), the path the evaluator takes for a prefetched action, which skips the
  policy query and steps the env and the metrics;
* success is the task's BDDL success (``env_accessor.success``), latched; ``done`` is
  the env's ``terminated`` (success) or ``truncated`` (its 1.5x-human-length timeout).

Action (R1Pro, 23-D, ``eval_utils.ACTION_QPOS_INDICES``; controllers from
``omnigibson/eval/r1pro.yaml``): base ``[vx, vy, wz]`` (0:3), torso 4 joints (3:7),
left arm 7 (7:14), left gripper (14), right arm 7 (15:22), right gripper (22). Torso and
arms are absolute joint positions (rad, no scaling). hiRobot form:

* ``ControlMode.BASE_VELOCITY`` with ``base_velocity`` (m/s, m/s, rad/s, body frame)
  plus ``joint_names`` / ``joint_target`` for any of the 18 torso and arm joints, or
  ``ControlMode.POSITION`` with all 18 in embodiment order (``base_velocity``
  optional). Joints not named hold their last target; the base stops.
* The base controller maps an input in ``[-1, 1]`` to ``+-0.75`` m/s and ``+-1`` rad/s
  (r1pro.yaml), so the driver divides by those limits; the controller clips.
* ``gripper["left"]`` / ``["right"]``: openness in ``[0, 1]`` (hiRobot), mapped to the
  smooth gripper controller's ``[-1, 1]`` (``-1`` closed, ``1`` open, finger travel
  0-0.05 m). ``gripper="raw"`` passes the env's value through. A gripper not given
  holds its last command.

Observation: ``joint_pos`` / ``joint_vel`` are the 18 joints (torso, left arm, right arm)
from the 61-D proprio (``eval_utils.PROPRIOCEPTION_INDICES``); ``ee_poses`` the two
end-effectors in the robot base frame (proprio ``eef_*_pos`` / ``eef_*_quat``, xyzw);
``gripper`` the measured opening; ``base_position`` / ``base_orientation`` the robot's
world pose; ``images`` / ``depth`` the three eval cameras (``head``, ``left_wrist``,
``right_wrist``). ``extra["obs"]`` is upstream's flattened observation dict (numpy),
exactly what its websocket server sends a policy (``robot_r1::proprio``,
``robot_r1::cam_rel_poses``, ``task_id``, camera keys), so a BEHAVIOR-trained model
reads its own inputs unchanged.

OmniGibson runs inside Isaac Sim, which can start once per process, and the
evaluator's shutdown ends the process; so one task per process (``--tasks N``), and
the env closes at interpreter exit. ``omnigibson`` is imported in :meth:`connect`.
"""

from __future__ import annotations

import atexit
import logging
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

from hibench.benchmarks._gripper import gripper_mode
from hibench.benchmarks.behavior.tasks import CONTROL_HZ

logger = logging.getLogger(__name__)

_isaac_used = False  # a BEHAVIOR env (and its Isaac Sim app) was built in this process

ACTION_DIM = 23
PROPRIO_DIM = 61
ARMS = ("left", "right")
TORSO_JOINTS = tuple(f"torso_joint{i}" for i in range(1, 5))
ARM_JOINTS = {arm: tuple(f"{arm}_arm_joint{i}" for i in range(1, 8)) for arm in ARMS}
#: Embodiment joint order: torso, left arm, right arm (18).
JOINTS = TORSO_JOINTS + ARM_JOINTS["left"] + ARM_JOINTS["right"]

#: Slices of the 23-D action (eval_utils ``ACTION_QPOS_INDICES["R1Pro"]``).
A_BASE, A_TORSO = slice(0, 3), slice(3, 7)
A_ARM = {"left": slice(7, 14), "right": slice(15, 22)}
A_GRIPPER = {"left": 14, "right": 22}
#: Where each embodiment joint sits in the 23-D action.
_JOINT_ACTION_INDEX = dict(zip(JOINTS, list(range(3, 7)) + list(range(7, 14))
                               + list(range(15, 22))))

#: Slices of the 61-D proprio (eval_utils ``PROPRIOCEPTION_INDICES["R1Pro"]``).
P = {
    "base_qvel": slice(0, 3),
    "arm_left_qpos": slice(3, 10), "arm_left_qvel": slice(10, 17),
    "eef_left_pos": slice(17, 20), "eef_left_quat": slice(20, 24),
    "gripper_left_qpos": slice(24, 26), "gripper_left_qvel": slice(26, 28),
    "arm_right_qpos": slice(28, 35), "arm_right_qvel": slice(35, 42),
    "eef_right_pos": slice(42, 45), "eef_right_quat": slice(45, 49),
    "gripper_right_qpos": slice(49, 51), "gripper_right_qvel": slice(51, 53),
    "trunk_qpos": slice(53, 57), "trunk_qvel": slice(57, 61),
}

#: Base controller output limits (r1pro.yaml): input [-1, 1] -> these physical units.
BASE_LIMITS = np.array([0.75, 0.75, 1.0])
#: R1Pro finger joint travel (prismatic, r1pro_source.urdf): 0 closed to 0.05 m open.
FINGER_OPEN = 0.05

#: Eval camera role -> R1Pro sensor (r1pro.yaml ``eval.camera_sensor_names``).
CAMERA_SENSORS = {
    "head": "robot_r1:zed_link:Camera:0",
    "left_wrist": "robot_r1:left_realsense_link:Camera:0",
    "right_wrist": "robot_r1:right_realsense_link:Camera:0",
}
#: Eval wrappers (``omnigibson/eval/wrappers``): option value -> (target, {role: (H, W)}, depth).
WRAPPERS = {
    "rgbd": ("omnigibson.eval.wrappers.RGBDFullResWrapper",
             {"head": (720, 720), "left_wrist": (480, 480), "right_wrist": (480, 480)}, True),
    "default": ("omnigibson.eval.wrappers.DefaultWrapper",
                {role: (224, 224) for role in CAMERA_SENSORS}, False),
}


def behavior_embodiment(wrapper: str = "rgbd") -> Embodiment:
    """Galaxea R1Pro as the challenge drives it: holonomic base, 4-joint torso, two 7-DoF arms.

    ``floating_base`` is True (the base moves); hiRobot has no mobile-manipulator kind,
    so the kind is ``ARM``, as for RoboCasa365's PandaOmron.
    """
    if wrapper not in WRAPPERS:
        raise ValueError(f"wrapper must be one of {sorted(WRAPPERS)}, got {wrapper!r}")
    _, resolution, depth = WRAPPERS[wrapper]
    return Embodiment(
        name="behavior-r1pro",
        kind=EmbodimentKind.ARM,
        control_hz=CONTROL_HZ,
        floating_base=True,
        joints=[Joint(name=n) for n in JOINTS],
        end_effectors=[
            EndEffector(name=arm, has_gripper=True, joints=list(ARM_JOINTS[arm]),
                        frame=EndEffectorFrame(body=f"{arm}_eef_link"))
            for arm in ARMS
        ],
        cameras=[Camera(name=role, width=w, height=h, fps=CONTROL_HZ, depth=depth)
                 for role, (h, w) in resolution.items()],
    )


def to_env_gripper(value: float, mode: str) -> float:
    """hiRobot openness ``[0, 1]`` -> the smooth gripper controller's ``[-1, 1]`` (``raw``: as is)."""
    if gripper_mode(mode) == "openness":
        return 2.0 * float(value) - 1.0
    return float(value)


def gripper_opening(finger_qpos: np.ndarray) -> float:
    """Measured opening in ``[0, 1]`` from the two finger joint positions (m)."""
    return float(np.clip(np.mean(finger_qpos) / FINGER_OPEN, 0.0, 1.0))


def _numpy(value: Any) -> Any:
    if hasattr(value, "detach"):  # torch tensor (CPU or CUDA)
        return value.detach().cpu().numpy()
    return np.asarray(value)


# --------------------------------------------------------------------- backend
# OmniGibson is reached only through this class, so fake-backend tests run in the
# plain hibench environment.


class BehaviorBackend:
    """Owns one upstream ``BatchedEvaluator`` (``num_envs=1``) for one B100 activity."""

    def __init__(self, robot: BehaviorRobot) -> None:
        self.robot = robot
        self._ev: Any = None
        self._torch: Any = None
        self._seed_everything: Any = None
        self._eval_seed = 0
        #: The env's episode budget (``termination_config.max_steps``), set at connect.
        self.max_steps: int | None = None

    def connect(self) -> None:
        global _isaac_used
        if _isaac_used:
            raise RuntimeError("Isaac Sim was already started in this process and OmniGibson "
                               "cannot start it twice; run one BEHAVIOR task per process "
                               "(--tasks N)")
        os.environ.setdefault("OMNI_KIT_ACCEPT_EULA", "YES")
        # Same import order and settings as omnigibson/eval/eval.py main(): importing the
        # evaluator sets its gm flags (no GPU dynamics, transition rules on).
        import torch
        from omegaconf import OmegaConf
        from omnigibson.eval.evaluator import BatchedEvaluator
        from omnigibson.eval.utils.eval_utils import DEFAULT_EVAL_SEED, seed_everything
        from omnigibson.macros import gm

        _isaac_used = True
        self._torch = torch
        self._seed_everything = seed_everything
        self._eval_seed = DEFAULT_EVAL_SEED
        gm.HEADLESS = True
        if os.getenv("OMNIGIBSON_KEEP_VIEWER_CAMERA", "0") != "1":
            gm.RENDER_VIEWER_CAMERA = False
        seed_everything(DEFAULT_EVAL_SEED)
        cfg = OmegaConf.create({
            "env_wrapper": {"_target_": WRAPPERS[self.robot.wrapper][0]},
            "policy_name": "local",
            "model": {"_target_": "omnigibson.eval.policies.LocalPolicy", "action_dim": None},
            "headless": True,
            "partial_scene_load": True,
            "max_steps": self.robot.max_steps,
            "write_video": False,
            "mode": self.robot.mode,
            "seed": DEFAULT_EVAL_SEED,
            "num_envs": 1,
            "task": {"name": self.robot.task},
            "robot": None,  # the evaluator's default, omnigibson/eval/r1pro.yaml
        })
        self._ev = BatchedEvaluator(cfg)
        self.max_steps = int(self._ev.max_steps)
        action_dim = self._ev.instance_eval_states[0].env_accessor.robot.action_dim
        if action_dim != ACTION_DIM:
            raise RuntimeError(f"R1Pro action_dim is {action_dim}, expected {ACTION_DIM}")

    @property
    def _state(self) -> Any:
        return self._ev.instance_eval_states[0]

    def reset(self, instance: int) -> dict[str, Any]:
        # eval.py seeds once per process and runs one instance per env; re-seeding
        # here makes an instance's rollout independent of the trials before it.
        self._seed_everything(self._eval_seed)
        self._ev.load_batch({0: int(instance)})
        return self._pack(terminated=False, truncated=False)

    def step(self, action: np.ndarray) -> dict[str, Any]:
        batch = self._torch.as_tensor(np.asarray(action, dtype=np.float32)).reshape(1, -1)
        result = self._ev._step_fn([0], policy_result=batch)
        return self._pack(terminated=bool(result.terminated[0]),
                          truncated=bool(result.truncated[0]))

    def episode_metrics(self) -> dict[str, Any]:
        """Upstream's per-rollout metrics (AgentMetric + TaskMetric ``aggregate()``)."""
        out: dict[str, Any] = {}
        for metric in self._state.metrics:
            out.update(metric.aggregate())
        return out

    def _pack(self, *, terminated: bool, truncated: bool) -> dict[str, Any]:
        state = self._state
        obs = {k: _numpy(v) for k, v in state.obs.items()}
        robot = state.env_accessor.robot
        pos, quat = robot.get_position_orientation()
        names = self._ev.robot_camera_names  # role -> "robot_r1::<sensor>"
        images = {role: obs[f"{key}::rgb"][..., :3] for role, key in names.items()
                  if f"{key}::rgb" in obs}
        depth = {role: obs[f"{key}::depth_linear"].astype(np.float32)
                 for role, key in names.items() if f"{key}::depth_linear" in obs}
        return {
            "proprio": obs[f"{robot.name}::proprio"].astype(np.float64).reshape(-1),
            "base_position": _numpy(pos).astype(np.float64),
            "base_orientation": _numpy(quat).astype(np.float64),  # xyzw
            "images": images,
            "depth": depth,
            "obs": obs,
            "success": bool(state.env_accessor.success),
            "terminated": terminated,
            "truncated": truncated,
        }

    def close(self) -> None:
        if self._ev is not None:
            # BatchedEvaluator.__exit__ ends with og.shutdown(), which ends the
            # process: the runner would never record the episode. Run it at exit.
            atexit.register(self._ev.__exit__, None, None, None)
            self._ev = None


# ----------------------------------------------------------------------- robot


class BehaviorRobot(Robot):
    """One B100 activity on R1Pro, driven through upstream's ``BatchedEvaluator``.

    Args:
        task: BDDL activity name (e.g. ``"turning_on_radio"``).
        mode: Instance split, ``public_test`` (default), ``hidden_test`` or ``train``.
        wrapper: Eval observation profile, ``rgbd`` (official challenge track, default)
            or ``default`` (224x224 RGB).
        gripper: ``openness`` (hiRobot, default) or ``raw`` (the env's ``[-1, 1]``).
        instruction: Task language shown to the policy.
        max_steps: Episode budget; ``None`` keeps upstream's 1.5x human length.
        backend: Factory ``(robot) -> backend``; tests inject a fake one.
    """

    simulated = True
    action_modes = (ControlMode.BASE_VELOCITY, ControlMode.POSITION)
    direct_joints = JOINTS

    def __init__(self, task: str, mode: str = "public_test", wrapper: str = "rgbd",
                 gripper: str = "openness", instruction: str = "",
                 max_steps: int | None = None, backend: Any = None) -> None:
        self.task = task
        self.mode = mode
        self.wrapper = wrapper
        self.gripper_mode = gripper_mode(gripper)
        self.instruction = instruction or task
        self.max_steps = max_steps
        self._embodiment = behavior_embodiment(wrapper)
        self.camera_names = tuple(c.name for c in self._embodiment.cameras)
        self._backend_factory = backend
        self._sim: Any = None
        self._raw: dict[str, Any] | None = None
        self._final_metrics: dict[str, Any] = {}
        self._last = np.zeros(ACTION_DIM, dtype=np.float64)
        self._ticks = 0
        self._seq = 0
        self.instance: int | None = None
        self.reward = 0.0
        self.success = False
        self.done = False

    @property
    def embodiment(self) -> Embodiment:
        return self._embodiment

    def now(self) -> float:
        """Simulated seconds since the last reset (one 30 Hz tick per action)."""
        return self._ticks / CONTROL_HZ

    # ------------------------------------------------------------- lifecycle

    def connect(self) -> None:
        if self._sim is not None:
            return
        self._sim = (self._backend_factory(self) if self._backend_factory is not None
                     else BehaviorBackend(self))
        self._sim.connect()

    def disconnect(self) -> None:
        if self._sim is not None:
            # The runner scores the last episode after the policy disconnects, so keep
            # its metrics past the close.
            self._final_metrics = self._sim.episode_metrics() if self._raw is not None else {}
            self._sim.close()
            self._sim = None
        self._raw = None

    def reset(self, seed: int | None = None) -> None:
        """Load task instance ``seed`` (an instance id, see :func:`.tasks.instance_id`)."""
        if self._sim is None:
            raise RuntimeError("BehaviorRobot.connect() must be called before reset().")
        if seed is None:
            raise ValueError("BehaviorRobot.reset() needs the task-instance id as seed")
        self.instance = int(seed)
        self._final_metrics = {}
        self._raw = self._sim.reset(self.instance)
        self._last = self._hold_command()
        self._ticks = 0
        self._seq += 1
        self.success = bool(self._raw["success"])
        self.done = False
        self.reward = 1.0 if self.success else 0.0

    def episode_metrics(self) -> dict[str, Any]:
        """Upstream's metrics for the current rollout (q_score, time, agent_distance)."""
        if self._sim is None:
            return self._final_metrics
        return self._sim.episode_metrics()

    # --------------------------------------------------------------- observe

    def _proprio(self) -> np.ndarray:
        if self._raw is None:
            raise RuntimeError("BehaviorRobot.reset() must be called before get_observation().")
        proprio = self._raw["proprio"]
        if proprio.shape[0] != PROPRIO_DIM:
            raise RuntimeError(f"R1Pro proprio has {proprio.shape[0]} values, "
                               f"expected {PROPRIO_DIM}")
        return proprio

    def get_observation(self) -> Observation:
        p = self._proprio()
        qpos = np.concatenate([p[P["trunk_qpos"]], p[P["arm_left_qpos"]], p[P["arm_right_qpos"]]])
        qvel = np.concatenate([p[P["trunk_qvel"]], p[P["arm_left_qvel"]], p[P["arm_right_qvel"]]])
        stamp = Stamp(self.now(), self._seq)
        return Observation(
            joint_pos=qpos.astype(np.float32),
            joint_vel=qvel.astype(np.float32),
            base_position=self._raw["base_position"].astype(np.float32),
            base_orientation=self._raw["base_orientation"].astype(np.float32),
            base_frame="world",
            ee_poses={arm: np.concatenate([p[P[f"eef_{arm}_pos"]],
                                           p[P[f"eef_{arm}_quat"]]]).astype(np.float32)
                      for arm in ARMS},
            gripper={arm: gripper_opening(p[P[f"gripper_{arm}_qpos"]]) for arm in ARMS},
            images=dict(self._raw["images"]),
            depth=dict(self._raw["depth"]),
            instruction=self.instruction,
            stamps={"body": stamp, **{c: stamp for c in self._raw["images"]}},
            extra={"obs": self._raw["obs"], "instance": self.instance,
                   "base_velocity": p[P["base_qvel"]].astype(np.float32)},
        )

    # --------------------------------------------------------------- command

    def _hold_command(self) -> np.ndarray:
        """23-D command holding the measured torso / arm joints and grippers, base still."""
        p = self._proprio()
        command = np.zeros(ACTION_DIM, dtype=np.float64)
        command[A_TORSO] = p[P["trunk_qpos"]]
        for arm in ARMS:
            command[A_ARM[arm]] = p[P[f"arm_{arm}_qpos"]]
            command[A_GRIPPER[arm]] = 2.0 * gripper_opening(p[P[f"gripper_{arm}_qpos"]]) - 1.0
        return command

    def to_env_action(self, action: Action) -> np.ndarray:
        """``action`` as R1Pro's 23-D env action; see the module docstring."""
        if self._raw is None:
            raise RuntimeError("BehaviorRobot.reset() must be called before send_action().")
        command = self._last.copy()
        command[A_BASE] = 0.0  # the base stops unless this action moves it
        if action.mode == ControlMode.POSITION:
            q = np.asarray(action.joint_target, dtype=np.float64).reshape(-1)
            if action.joint_target is None or q.shape[0] != len(JOINTS):
                raise ValueError(f"a POSITION action needs {len(JOINTS)} joint targets "
                                 "(torso, left arm, right arm)")
            names: Sequence[str] = JOINTS
        elif action.mode == ControlMode.BASE_VELOCITY:
            names = action.joint_names or ()
            q = (np.asarray(action.joint_target, dtype=np.float64).reshape(-1)
                 if action.joint_target is not None else np.zeros(0))
            if q.shape[0] != len(names):
                raise ValueError(f"joint_target has {q.shape[0]} values for "
                                 f"{len(names)} joint_names")
        else:
            raise ValueError(f"BEHAVIOR takes BASE_VELOCITY or POSITION actions, got {action.mode}")
        if not np.all(np.isfinite(q)):
            raise ValueError("joint targets must be finite")
        for name, value in zip(names, q):
            if name not in _JOINT_ACTION_INDEX:
                raise ValueError(f"unknown R1Pro joint {name!r}; one of {list(JOINTS)}")
            command[_JOINT_ACTION_INDEX[name]] = value
        if action.base_velocity is not None:
            base = np.asarray(action.base_velocity, dtype=np.float64).reshape(-1)
            if base.shape[0] != 3 or not np.all(np.isfinite(base)):
                raise ValueError("base_velocity must be 3 finite values [vx, vy, wz]")
            command[A_BASE] = base / BASE_LIMITS
        for arm, value in action.gripper.items():
            if arm not in A_GRIPPER:
                raise ValueError(f"unknown R1Pro gripper {arm!r}; one of {list(ARMS)}")
            command[A_GRIPPER[arm]] = to_env_gripper(value, self.gripper_mode)
        return command

    def hold(self) -> None:
        """One tick holding the last joint and gripper targets with the base still."""
        self.idle_step()

    def _idle_step(self) -> None:
        if self._raw is None:
            return
        command = self._last.copy()
        command[A_BASE] = 0.0
        self._step(command)

    def _send_action(self, action: Action) -> None:
        self._step(self.to_env_action(action))

    def _step(self, command: np.ndarray) -> None:
        self._last = command
        self._raw = self._sim.step(command.astype(np.float32))
        self._ticks += 1
        self.success = self.success or bool(self._raw["success"])
        self.done = self.success or bool(self._raw["terminated"]) or bool(self._raw["truncated"])
        self.reward = 1.0 if self.success else 0.0

    def set_gains(self, kp, kd) -> None:
        pass
