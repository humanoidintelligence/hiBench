"""LIBERO simulator driver: one LIBERO task (Franka Panda, robosuite OSC_POSE) as a hiRobot robot.

Reproduces the environment side of openpi's LIBERO eval client
(``examples/libero/main.py``), so a policy sees what openpi's training data had:

* ``reset(seed)`` treats ``seed`` as the episode index: the env is reseeded
  with ``env_seed`` (7; it moves objects even with a fixed init state), reset,
  restored to ``init_states[seed % 50]``, then ``num_steps_wait`` (10) no-op
  ticks (``[0]*6 + [-1]``, gripper open) let the objects settle. These ticks
  are not episode steps.
* ``joint_pos`` carries the model state, not the 7 arm joints:
  ``eef_pos (3) | eef axis-angle (3) | gripper qpos (2)`` (8-D). The arm joints
  are in ``extra["arm_joint_pos"]``, the raw pose in ``ee_poses["eef"]`` as
  ``[x, y, z, qx, qy, qz, qw]``, the finger opening in ``gripper["eef"]``
  (0 closed, 1 open).
* ``images["agentview"]`` / ``images["wrist"]`` are the 256x256 renders rotated
  180 degrees (``[::-1, ::-1]``), as openpi trained on them.
* Actions are :attr:`~hirobot.ControlMode.CARTESIAN_DELTA`:
  ``ee_targets["eef"]`` = ``[dx, dy, dz, dax, day, daz]`` and
  ``gripper["eef"]``, concatenated into LIBERO's 7-D OSC_POSE action.

Gripper conventions (``gripper=``):

* ``"openness"`` (default): hiRobot's opening in ``[0, 1]``, 0 closed and 1
  open, as every hiRobot driver takes it. The driver sends LIBERO ``1 - 2g``
  (LIBERO: -1 open, +1 closed).
* ``"raw"``: LIBERO's own ``[-1, 1]`` (-1 open, +1 closed), passed through
  unchanged. This is what policies trained on LIBERO data emit directly; the
  driver before the move to hiBench took this.

Success is LIBERO's ``done`` (the BDDL goal holds), latched in :attr:`success`.
``hold()`` sends nothing (the controller takes only deltas, so no command keeps
the arm still); ``idle_step()`` steps the sim one tick with a zero delta and
the last gripper command. ``now()`` is simulated time since the last reset.

LIBERO, robosuite and torch are imported in :meth:`connect`. Run it from an
environment with the ``libero`` extra and ``MUJOCO_GL=egl`` on a headless GPU
box; LIBERO reads ``LIBERO_CONFIG_PATH`` (default ``~/.libero``) for its paths.
"""

from __future__ import annotations

import math
import os
from typing import Any

import numpy as np
from hirobot import (
    Action,
    Camera,
    ControlMode,
    Embodiment,
    EmbodimentKind,
    EndEffector,
    Joint,
    Observation,
    Robot,
    register_body,
)

from hibench.benchmarks._gripper import gripper_mode

#: Episode budget per suite: the longest training demo plus margin (openpi's
#: ``examples/libero/main.py``; the same in vla-evaluation-harness).
MAX_STEPS = {
    "libero_spatial": 220,
    "libero_object": 280,
    "libero_goal": 300,
    "libero_10": 520,
    "libero_90": 400,
}

#: The settle action after reset: zero delta, gripper open (LIBERO's -1).
NOOP_ACTION = [0.0] * 6 + [-1.0]

CONTROL_HZ = 20  # robosuite control_freq in LIBERO's OffScreenRenderEnv

#: Panda finger joint travel: each finger 0 (closed) to 0.04 m (open).
_FINGER_OPEN = 0.04


def libero_embodiment(resolution: int = 256) -> Embodiment:
    """The Franka Panda in LIBERO: 7 arm joints, one gripper, two cameras, 20 Hz."""
    return Embodiment(
        name="libero-panda",
        kind=EmbodimentKind.ARM,
        control_hz=CONTROL_HZ,
        floating_base=False,
        joints=[Joint(name=f"joint{i}") for i in range(1, 8)],
        end_effectors=[EndEffector(name="eef", has_gripper=True)],
        cameras=[Camera(name="agentview", width=resolution, height=resolution),
                 Camera(name="wrist", width=resolution, height=resolution)],
    )


def quat2axisangle(quat: Any) -> np.ndarray:
    """``[x, y, z, w]`` quaternion to axis-angle, as robosuite computes it.

    No antipodal normalisation (the angle can exceed pi), which is what
    LIBERO's training data used. The input is not modified.
    """
    quat = np.array(quat, dtype=np.float64)
    quat[3] = min(max(quat[3], -1.0), 1.0)
    den = np.sqrt(1.0 - quat[3] * quat[3])
    if math.isclose(den, 0.0):
        return np.zeros(3)
    return (quat[:3] * 2.0 * math.acos(quat[3])) / den


def to_libero_gripper(value: float, mode: str) -> float:
    """``Action.gripper`` value -> LIBERO's gripper command (-1 open, +1 closed)."""
    if mode == "openness":
        return 1.0 - 2.0 * float(value)
    gripper_mode(mode)  # raises on an unknown mode
    return float(value)


@register_body("libero")
class LiberoRobot(Robot):
    """Drive one LIBERO task through the Robot interface.

    Args:
        embodiment: The embodiment; :func:`libero_embodiment` when ``None``.
        suite: LIBERO suite (``libero_spatial`` / ``_object`` / ``_goal`` /
            ``_10`` / ``_90``).
        task_id: Task index within the suite.
        gripper: ``"openness"`` (``[0, 1]``, 0 closed) or ``"raw"``
            (LIBERO's ``[-1, 1]``, -1 open); see the module docstring.
        resolution: Camera render size (openpi trained on 256).
        env_seed: Seed passed to ``env.seed`` before each episode.
        num_steps_wait: No-op ticks after reset, not counted as episode steps.
    """

    simulated = True
    action_modes = (ControlMode.CARTESIAN_DELTA,)

    ee_name = "eef"

    def __init__(
        self,
        embodiment: Embodiment | None = None,
        suite: str = "libero_spatial",
        task_id: int = 0,
        gripper: str = "openness",
        resolution: int = 256,
        env_seed: int = 7,
        num_steps_wait: int = 10,
    ) -> None:
        if suite not in MAX_STEPS:
            raise ValueError(f"unknown LIBERO suite {suite!r}; one of {sorted(MAX_STEPS)}")
        gripper = gripper_mode(gripper)
        self.resolution = int(resolution)
        self._embodiment = embodiment or libero_embodiment(self.resolution)
        self.suite = suite
        self.task_id = int(task_id)
        self.gripper_mode = gripper
        self.env_seed = int(env_seed)
        self.num_steps_wait = int(num_steps_wait)
        self.instruction = ""
        self._env: Any = None
        self._init_states: Any = None
        self._obs: dict[str, Any] | None = None
        self._ticks = 0  # control ticks since the last reset (settle ticks included)
        self._last_gripper = NOOP_ACTION[-1]
        self.reward = 0.0
        self.success = False
        self.done = False

    @property
    def embodiment(self) -> Embodiment:
        return self._embodiment

    @property
    def num_init_states(self) -> int:
        return len(self._init_states) if self._init_states is not None else 0

    def now(self) -> float:
        """Simulated seconds since the last reset: control ticks / 20 Hz."""
        return self._ticks / CONTROL_HZ

    # ------------------------------------------------------------ lifecycle

    def _create_env(self) -> Any:
        """Build the task env, load its init states and instruction; tests replace this."""
        os.environ.setdefault("MUJOCO_GL", "egl")
        if os.environ["MUJOCO_GL"] == "egl":
            os.environ.setdefault("PYOPENGL_PLATFORM", "egl")
        try:
            import torch
            from libero.libero import benchmark, get_libero_path
            from libero.libero.envs import OffScreenRenderEnv
        except ImportError as exc:
            raise ImportError(
                "The libero benchmark needs LIBERO, robosuite 1.4 and torch; install "
                "hibench[libero] and LIBERO in its own environment "
                "(see docs/benchmarks/libero.md)."
            ) from exc
        task_suite = benchmark.get_benchmark_dict()[self.suite]()
        task = task_suite.get_task(self.task_id)
        self.instruction = str(task.language)
        # LIBERO's get_task_init_states, with weights_only=False spelled out: the
        # files are pickled numpy arrays, which torch >= 2.6 refuses by default.
        path = os.path.join(get_libero_path("init_states"), task.problem_folder,
                            task.init_states_file)
        self._init_states = torch.load(path, weights_only=False)
        bddl = os.path.join(get_libero_path("bddl_files"), task.problem_folder, task.bddl_file)
        return OffScreenRenderEnv(bddl_file_name=bddl, camera_heights=self.resolution,
                                  camera_widths=self.resolution)

    def connect(self) -> None:
        if self._env is None:
            self._env = self._create_env()

    def reset(self, seed: int | None = None) -> None:
        """Start episode ``seed``: init state ``seed % 50``, then the settle ticks."""
        if self._env is None:
            raise RuntimeError("LiberoRobot.connect() must be called before reset().")
        episode = 0 if seed is None else int(seed)
        self._env.seed(self.env_seed)
        self._env.reset()
        obs = self._env.set_init_state(self._init_states[episode % self.num_init_states])
        self.reward, self.success, self.done = 0.0, False, False
        self._ticks = 0
        self._last_gripper = NOOP_ACTION[-1]
        for _ in range(self.num_steps_wait):
            obs, _, _, _ = self._env.step(list(NOOP_ACTION))
            self._ticks += 1
        self._obs = obs

    # --------------------------------------------------------------- observe

    def get_observation(self) -> Observation:
        if self._obs is None:
            raise RuntimeError("LiberoRobot.reset() must be called before get_observation().")
        obs = self._obs
        pos = np.asarray(obs["robot0_eef_pos"], dtype=np.float64)
        quat = np.asarray(obs["robot0_eef_quat"], dtype=np.float64)
        fingers = np.asarray(obs["robot0_gripper_qpos"], dtype=np.float64)
        state = np.concatenate([pos, quat2axisangle(quat), fingers])
        opening = float(np.clip(np.abs(fingers).mean() / _FINGER_OPEN, 0.0, 1.0))
        return Observation(
            joint_pos=state.astype(np.float32),
            ee_poses={self.ee_name: np.concatenate([pos, quat]).astype(np.float32)},
            gripper={self.ee_name: opening},
            images={
                "agentview": np.ascontiguousarray(obs["agentview_image"][::-1, ::-1]),
                "wrist": np.ascontiguousarray(obs["robot0_eye_in_hand_image"][::-1, ::-1]),
            },
            instruction=self.instruction,
            extra={"arm_joint_pos": np.asarray(obs["robot0_joint_pos"], dtype=np.float32)},
        )

    # --------------------------------------------------------------- command

    def hold(self) -> None:
        """Send nothing: the controller takes only deltas, so no command keeps the arm still."""

    def _send_action(self, action: Action) -> None:
        """Step the sim one control tick (20 Hz) by a delta end-effector command."""
        if self._env is None or self._obs is None:
            raise RuntimeError("LiberoRobot.reset() must be called before send_action().")
        if action.mode != ControlMode.CARTESIAN_DELTA:
            raise ValueError(f"LIBERO takes CARTESIAN_DELTA actions, got {action.mode}")
        if self.ee_name not in action.ee_targets:
            raise ValueError(f"LIBERO action needs ee_targets[{self.ee_name!r}] "
                             f"(got {sorted(action.ee_targets)})")
        if self.ee_name not in action.gripper:
            raise ValueError(f"LIBERO action needs gripper[{self.ee_name!r}] "
                             f"(got {sorted(action.gripper)})")
        delta = np.asarray(action.ee_targets[self.ee_name], dtype=np.float64).reshape(-1)
        if delta.shape[0] != 6:
            raise ValueError(f"ee_targets[{self.ee_name!r}] has {delta.shape[0]} dims, expected 6")
        grip = to_libero_gripper(action.gripper[self.ee_name], self.gripper_mode)
        self._step(np.concatenate([delta, [grip]]).tolist())

    def _idle_step(self) -> None:
        """One tick with a zero delta and the last gripper command (the arm stays put)."""
        if self._env is None or self._obs is None:
            return
        self._step([0.0] * 6 + [self._last_gripper])

    def _step(self, env_action: list) -> None:
        obs, reward, done, _ = self._env.step(env_action)
        self._ticks += 1
        self._last_gripper = float(env_action[-1])
        self._obs = obs
        self.reward = float(reward)
        self.done = bool(done)
        self.success = self.success or self.done

    def disconnect(self) -> None:
        if self._env is not None:
            self._env.close()
            self._env = None
        self._obs = None
