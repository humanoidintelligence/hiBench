"""RoboCasa365 mobile-manipulation driver: one PandaOmron kitchen task as a hiRobot robot.

RoboCasa365 (the v1 successor to RoboCasa v0.2) runs a single Franka Panda on an
Omron mobile base (``PandaOmron``) in procedurally generated kitchens. The eval
that published numbers is RoboCasa365's own ``openpi`` fork
(``examples/robocasa/main.py``, pinned via ``forks/openpi_main_examples_robocasa_main.py``);
its env is ``robocasa``'s ``RoboCasaGymEnv`` (``robocasa/wrappers/gym_wrapper.py``),
made with ``gym.make("robocasa/<Task>", split=...)``. This driver speaks that env's
grouped dict format and presents it as one hiRobot ``Robot``.

Action (:attr:`~hirobot.ControlMode.CARTESIAN_DELTA`): the env takes a dict the
openpi loop builds from a 12-D vector (``env_utils.convert_action``):

* ``action.end_effector_position`` (3) and ``action.end_effector_rotation`` (3):
  the arm's delta pose, this driver's ``ee_targets["eef"]`` = ``[dx, dy, dz, dax,
  day, daz]`` (OSC_POSE deltas in the base frame, the units the env's controller
  takes). The env bounds are ``[-1, 1]`` nominal; values pass through unscaled.
* ``action.gripper_close`` (1): the env closes when this is ``>= 0.5`` (-1 open,
  +1 closed in robosuite after ``unmap_action``). The driver takes ``gripper["eef"]``
  in the hiRobot convention (openness in ``[0, 1]``, 0 closed, 1 open) and converts.
* ``action.base_motion`` (4): ``[vx, vy, wz, torso]``; the first three are the base
  twist (:attr:`~hirobot.ControlMode.BASE_VELOCITY`), ``base_velocity`` here, and
  the fourth is the torso-height command, carried in ``extra["torso"]``.
* ``action.control_mode`` (1): robosuite's mobile-base mode switch (``>= 0.5`` ->
  base active, else arm active), the env's own discrete control, carried in
  ``extra["control_mode"]``. 0 (arm mode) by default.

Observation: the env's grouped ``state.*`` arrays map to hiRobot fields:

* ``state.end_effector_position_relative`` (3) + ``state.end_effector_rotation_relative``
  (4, xyzw) -> ``ee_poses["eef"]`` (a 7-vector, pos + quat), the arm pose in the
  base frame as the env reports it;
* ``state.base_position`` (3) -> ``base_position``; ``state.base_rotation`` (4, xyzw)
  -> ``base_orientation``;
* ``state.gripper_qpos`` (2) -> ``gripper["eef"]``, the measured opening in ``[0, 1]``
  (Panda finger travel 0 to 0.04 m);
* the openpi state vector (``end_effector_position_relative | rotation_relative |
  base_position | base_rotation | gripper_qpos``, 16-D) is ``joint_pos`` and also
  ``extra["state"]``, so a model gets it unchanged;
* ``video.robot0_agentview_left`` / ``_right`` / ``_eye_in_hand`` (256x256 RGB) ->
  ``images["agentview_left"]`` / ``["agentview_right"]`` / ``["wrist"]``, no flip
  (the openpi loop rotates 180 deg itself, model-side; see the module note);
* ``annotation.human.task_description`` -> ``instruction`` and ``extra["lang"]``.

Episode outcome: the env never terminates (``ignore_done``), so :attr:`done` is a
sim fault only; :attr:`success` is ``info["success"]`` (``env._check_success()``),
latched; :attr:`reward` is the env's last (sparse) reward. The benchmark's step
budget is the task's registry horizon.

Seeding: a fresh env is built per episode with ``gym.make(..., seed=seed)`` so the
trial seed alone fixes the scene (robosuite's generator is seeded at construction;
``gym.make(seed=)`` forwards to ``robosuite.make(seed=)``). This reproduces across
split/resumed runs, unlike ``env.reset(seed=)`` alone, which does not re-fix the
scene. The env is rebuilt each
episode because the kitchen layout is drawn at construction.

Sim faults: if ``env.step`` raises (MuJoCo instability), the episode ends a failure:
:attr:`done` turns true and :attr:`sim_fault` holds the text; the next
:meth:`reset` builds a fresh env anyway.

``hold()`` / ``_idle_step()`` send a zero arm delta, zero base twist and the last
gripper command, so the robot stays put while the sim advances. ``now()`` is
simulated time: control ticks / 20 Hz.

``robocasa`` and ``gymnasium`` are imported in :meth:`connect`.
"""

from __future__ import annotations

import logging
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
    Observation,
    Robot,
    register_body,
)

from hibench.benchmarks._gripper import gripper_mode
from hibench.benchmarks._scene import scene_mjcf, scene_qpos

logger = logging.getLogger(__name__)

CONTROL_HZ = 20  # robosuite control_freq of the RoboCasa kitchen envs

EE_NAME = "eef"
CAMERAS = (("agentview_left", "video.robot0_agentview_left"),
           ("agentview_right", "video.robot0_agentview_right"),
           ("wrist", "video.robot0_eye_in_hand"))
RESOLUTION = 256
LANGUAGE_KEY = "annotation.human.task_description"

#: openpi state vector order (``examples/robocasa/main.py``): the env state keys
#: concatenated into the 16-D proprioception a model is given.
STATE_KEYS = ("state.end_effector_position_relative", "state.end_effector_rotation_relative",
              "state.base_position", "state.base_rotation", "state.gripper_qpos")

#: Panda finger travel: finger joint 0 (closed) to 0.04 m (open), per side.
_FINGER_OPEN = 0.04

#: The settle / idle command: zero arm delta, gripper open, zero base twist, arm mode.
#: Mirrors the env's no-op; the arm holds, the base holds.
NOOP_GRIPPER_OPEN = 1.0


def robocasa365_embodiment(resolution: int = RESOLUTION) -> Embodiment:
    """PandaOmron in RoboCasa365: a mobile-base arm with one gripper and three cameras.

    The joint vector is empty: the env exposes no joint positions, only the
    16-D task-space state (``joint_pos`` carries that state so a model reads it
    unchanged). ``floating_base`` is True (the Omron base moves).
    """
    return Embodiment(
        name="robocasa365-pandaomron",
        kind=EmbodimentKind.ARM,
        control_hz=CONTROL_HZ,
        floating_base=True,
        joints=[],
        end_effectors=[EndEffector(name=EE_NAME, has_gripper=True)],
        cameras=[Camera(name=name, width=resolution, height=resolution)
                 for name, _ in CAMERAS],
    )


def to_gripper_close(value: float, mode: str) -> float:
    """``Action.gripper`` value -> the env's ``action.gripper_close`` (>= 0.5 closes).

    In ``"openness"`` mode the input is hiRobot's opening in ``[0, 1]`` (0 closed,
    1 open); the env closes on ``gripper_close >= 0.5``, so closed -> 1, open -> 0.
    In ``"raw"`` mode the value is passed through (the env's own scale).
    """
    if mode == "openness":
        return 1.0 - float(value)
    gripper_mode(mode)  # raises on an unknown mode
    return float(value)


@register_body("robocasa365-pandaomron")
class RoboCasa365Robot(Robot):
    """One RoboCasa365 kitchen task, driven through ``robocasa``'s gym env.

    Args:
        task_name: RoboCasa365 task (e.g. ``"OpenDrawer"``); the env id is
            ``robocasa/<task_name>``.
        split: ``"pretrain"`` (default, held-out-free layouts/objects) or
            ``"target"`` / ``"all"``; the split RoboCasa365's eval ran is
            ``pretrain``.
        gripper: ``"openness"`` (hiRobot convention, default) or ``"raw"``.
        resolution: Camera square size (RoboCasa365 renders 256).
        embodiment: Override the default embodiment (tests).
    """

    simulated = True
    action_modes = (ControlMode.CARTESIAN_DELTA,)

    ee_name = EE_NAME

    def __init__(
        self,
        task_name: str,
        split: str = "pretrain",
        gripper: str = "openness",
        resolution: int = RESOLUTION,
        embodiment: Embodiment | None = None,
    ) -> None:
        super().__init__()
        self.task_name = str(task_name)
        self.split = str(split)
        self.gripper_mode = gripper_mode(gripper)
        self.resolution = int(resolution)
        self._embodiment = embodiment or robocasa365_embodiment(self.resolution)
        self.instruction = ""
        self._env: Any = None
        self._obs: dict[str, Any] | None = None
        self._ticks = 0
        self._last_gripper_close = to_gripper_close(NOOP_GRIPPER_OPEN, self.gripper_mode)
        self.sim_fault: str | None = None
        self.reward = 0.0
        self.success = False
        self.done = False

    @property
    def embodiment(self) -> Embodiment:
        return self._embodiment

    def now(self) -> float:
        """Simulated seconds since the last reset: control ticks / 20 Hz."""
        return self._ticks / CONTROL_HZ

    # ------------------------------------------------------------ lifecycle

    def _make_env(self, seed: int | None) -> Any:
        """Build the gym env for ``task_name`` seeded by ``seed``; tests replace this."""
        os.environ.setdefault("MUJOCO_GL", "egl")
        if os.environ["MUJOCO_GL"] == "egl":
            os.environ.setdefault("PYOPENGL_PLATFORM", "egl")
        try:
            import gymnasium as gym
            import robocasa  # noqa: F401  (registers the robocasa/<Task> ids)
        except ImportError as exc:
            raise ImportError(
                "The robocasa365 benchmark needs robocasa (v1) and robosuite 1.5; install "
                "hibench[robocasa365] in its own environment "
                "(see docs/benchmarks/robocasa365.md)."
            ) from exc
        return gym.make(f"robocasa/{self.task_name}", split=self.split,
                        enable_render=True, camera_widths=self.resolution,
                        camera_heights=self.resolution, seed=seed)

    # Private: for a viewer (``--monitor``) only; the evaluator never forwards them.

    def _scene_mjcf(self) -> str | None:
        return scene_mjcf(self._env) if self._env is not None else None

    def _scene_qpos(self) -> list[float] | None:
        return scene_qpos(self._env) if self._env is not None else None

    def connect(self) -> None:
        """No persistent connection: the env is built per episode in :meth:`reset`."""

    def reset(self, seed: int | None = None) -> None:
        """Start episode ``seed``: build a fresh env seeded by it, then read the first obs.

        The kitchen layout and object instances are drawn at env construction, so
        the trial seed is passed to ``gym.make`` (not just ``env.reset``) to fix
        the scene reproducibly. The previous episode's env is closed first.
        """
        self._close_env()
        self._env = self._make_env(seed)
        obs, info = self._env.reset(seed=seed)
        self._obs = obs
        self.instruction = str(obs.get(LANGUAGE_KEY, ""))
        self._ticks = 0
        self._last_gripper_close = to_gripper_close(NOOP_GRIPPER_OPEN, self.gripper_mode)
        self.sim_fault = None
        self.reward = 0.0
        self.success = bool(info.get("success", False))
        self.done = False

    def _close_env(self) -> None:
        if self._env is not None:
            try:
                self._env.close()
            except Exception:  # a faulted sim may fail to close
                logger.debug("robocasa365: env.close() failed", exc_info=True)
            self._env = None
        self._obs = None

    # --------------------------------------------------------------- observe

    def get_observation(self) -> Observation:
        if self._obs is None:
            raise RuntimeError("RoboCasa365Robot.reset() must be called before get_observation().")
        obs = self._obs
        ee_pos = np.asarray(obs["state.end_effector_position_relative"], dtype=np.float64)
        ee_quat = np.asarray(obs["state.end_effector_rotation_relative"], dtype=np.float64)
        base_pos = np.asarray(obs["state.base_position"], dtype=np.float64)
        base_quat = np.asarray(obs["state.base_rotation"], dtype=np.float64)
        fingers = np.asarray(obs["state.gripper_qpos"], dtype=np.float64)
        # Panda opening: mean absolute finger travel over full travel, clamped to [0, 1].
        opening = float(np.clip(np.abs(fingers).mean() / _FINGER_OPEN, 0.0, 1.0))
        state = np.concatenate([np.asarray(obs[k], dtype=np.float64) for k in STATE_KEYS])
        images = {name: np.ascontiguousarray(obs[key]) for name, key in CAMERAS if key in obs}
        return Observation(
            joint_pos=state.astype(np.float32),
            ee_poses={self.ee_name: np.concatenate([ee_pos, ee_quat]).astype(np.float32)},
            gripper={self.ee_name: opening},
            base_position=base_pos.astype(np.float32),
            base_orientation=base_quat.astype(np.float32),
            images=images,
            instruction=self.instruction,
            extra={"lang": self.instruction, "state": state.astype(np.float32)},
        )

    # --------------------------------------------------------------- command

    def hold(self) -> None:
        """Hold still: zero arm delta, zero base twist, last gripper command."""
        self._step_env(self._env_action(np.zeros(6), self._last_gripper_close,
                                        np.zeros(3), 0.0, 0.0))

    def _send_action(self, action: Action) -> None:
        """Step the sim one 20 Hz tick from a CARTESIAN_DELTA arm + base command."""
        if self._env is None or self._obs is None:
            raise RuntimeError("RoboCasa365Robot.reset() must be called before send_action().")
        if action.mode != ControlMode.CARTESIAN_DELTA:
            raise ValueError(f"RoboCasa365 takes CARTESIAN_DELTA actions, got {action.mode}")
        if self.ee_name not in action.ee_targets:
            raise ValueError(f"RoboCasa365 action needs ee_targets[{self.ee_name!r}] "
                             f"(got {sorted(action.ee_targets)})")
        if self.ee_name not in action.gripper:
            raise ValueError(f"RoboCasa365 action needs gripper[{self.ee_name!r}] "
                             f"(got {sorted(action.gripper)})")
        delta = np.asarray(action.ee_targets[self.ee_name], dtype=np.float64).reshape(-1)
        if delta.shape[0] != 6:
            raise ValueError(f"ee_targets[{self.ee_name!r}] has {delta.shape[0]} dims, expected 6")
        gripper_close = to_gripper_close(action.gripper[self.ee_name], self.gripper_mode)
        base = (np.asarray(action.base_velocity, dtype=np.float64).reshape(-1)
                if action.base_velocity is not None else np.zeros(3))
        if base.shape[0] != 3:
            raise ValueError(f"base_velocity has {base.shape[0]} dims, expected 3 [vx, vy, wz]")
        torso = float(action.extra.get("torso", 0.0))
        control_mode = float(action.extra.get("control_mode", 0.0))
        self._step_env(self._env_action(delta, gripper_close, base, torso, control_mode))

    def _env_action(self, delta: np.ndarray, gripper_close: float, base: np.ndarray,
                    torso: float, control_mode: float) -> dict[str, np.ndarray]:
        """Build the env's action dict (``robocasa``'s ``convert_action`` layout)."""
        return {
            "action.end_effector_position": delta[:3].astype(np.float64),
            "action.end_effector_rotation": delta[3:6].astype(np.float64),
            "action.gripper_close": np.array([gripper_close], dtype=np.float64),
            "action.base_motion": np.array([base[0], base[1], base[2], torso], dtype=np.float64),
            "action.control_mode": np.array([control_mode], dtype=np.float64),
        }

    def _idle_step(self) -> None:
        """One tick with a zero arm delta, zero base twist and the last gripper command."""
        if self._env is None or self._obs is None:
            return
        self._step_env(self._env_action(np.zeros(6), self._last_gripper_close,
                                        np.zeros(3), 0.0, 0.0))

    def _step_env(self, env_action: dict[str, np.ndarray]) -> None:
        if self._env is None:
            return
        self._last_gripper_close = float(env_action["action.gripper_close"][0])
        try:
            obs, reward, done, _trunc, info = self._env.step(env_action)
        except Exception as exc:  # MuJoCo instability ends the episode
            self.sim_fault = f"{type(exc).__name__}: {exc}"
            self.done = True
            logger.exception("robocasa365 %s: env.step raised; the episode ends as a failure",
                             self.task_name)
            self._set_fault(f"sim fault: {self.sim_fault}")
            return
        self._ticks += 1
        self._obs = obs
        self.reward = float(reward)
        self.done = bool(done)
        self.success = bool(self.success) or bool(info.get("success", False))

    def disconnect(self) -> None:
        self._close_env()
