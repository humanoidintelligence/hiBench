"""BiGym 2.0 simulator driver: one G1 task (frozen GR00T-WBC lower body) as a hiRobot robot.

Reproduces the environment side of BiGym's own evaluation loop
(``bigym/loco/eval/runner.py:evaluate`` at BiGym2 ``db8c137``) on the env
``bigym.loco.make(task)`` builds, the task's official configuration:

* ``reset(seed)`` is ``env.reset(seed=seed)``. BiGym then settles the robot
  for 200 control steps under its hold action (the GR00T-WBC warmup) and
  restores the controller's canonical state, so the episode is a function of
  the seed alone (``deterministic_reset``; the paper reports bit-identical
  trajectories). The warmup steps are not episode steps.
* Control is 50 Hz (``demo_down_sample_rate`` 10 env steps of 2 ms).
* Success is BiGym's ``is_success`` (``eval/protocol.py``): the task's
  success, held for ``success_hold_seconds`` (1 s), and the robot never fell
  (``env.episode_fell()``, the controller's fall latch). The task's success or
  failure ends the episode (``done``); a fall does not, as upstream. ``fell``
  is the per-episode metric :meth:`episode_fell`.

Observation: ``joint_pos`` / ``joint_vel`` = the 14 arm joints
(:data:`~hibench.benchmarks.bigym.actions.ARM_JOINTS`), ``gripper`` = hiRobot
openness ``1 - c`` of BiGym's gripper state ``c`` (0 open, 1 closed),
``base_position`` = pelvis ``[x, y, z]`` (world), ``images`` = the three
robot-mounted cameras under BiGym's names (``head``, ``right_wrist``,
``left_wrist``), 84x84 RGB (``resolution``), ``instruction`` = the task sentence. ``extra``:

* ``low_dim_obs``: BiGym's raw low-dimensional vector (50 floats, or 56 on a
  torso-pitch task), exactly what the paper's learned policies get;
* ``base_yaw`` (rad, world), ``finger_pos`` (4: left 2, right 2),
  ``waist_pos`` (3, pitch tasks only; BiGym observes the waist only there);
* ``base_height_command`` and, on pitch tasks, ``torso_pitch_command``: the
  last commanded values.

Actions: see :mod:`hibench.benchmarks.bigym.actions`. The driver maps them to
BiGym's raw 20/21-value outer action and normalizes it with BiGym's own
``normalize_action`` over ``wholebody_action_layout()``'s bounds, clipped to
``[-1, 1]`` as BiGym's agent tooling does (``agent/envtools.py:raw_to_normalized``):
values past a bound are held at the bound. A plain ``POSITION`` action over
the 14 arm joints is also accepted, as "hold this pose standing": zero base
velocity, the last height (and pitch) and grippers. The built-in ``idle`` policy
sends that. ``hold()`` sends the current arm joint positions that way.
``idle_step()`` repeats the last command.

BiGym is imported in :meth:`connect`; run from the ``hibench-bigym`` env with
``MUJOCO_GL=egl`` on a headless GPU box.
"""

from __future__ import annotations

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
)

from hibench.benchmarks.bigym.actions import (
    ARM_JOINTS,
    HANDS,
    LEFT_ARM_JOINTS,
    RIGHT_ARM_JOINTS,
    WAIST_JOINTS,
    bigym_command,
)
from hibench.benchmarks.bigym.tasks import TASKS

CONTROL_HZ = 50
CONTROL_DT = 1.0 / CONTROL_HZ
#: The cameras BiGym's official config renders (``DEFAULT_CAMERA_KEYS`` order).
CAMERAS = ("head", "right_wrist", "left_wrist")
IMAGE_SIZE = 84
#: Base action slot of each BiGym floating-base dof (``outer_action_floating_dofs``).
BASE_SLOTS = {"pelvis_x": "vx", "pelvis_y": "vy", "pelvis_z": "height",
              "pelvis_rz": "wz", "pelvis_ry": "pitch"}

MISSING = ("The bigym benchmark needs BiGym 2.0 (swirl-uk/BiGym2) in this environment; "
           "see docs/benchmarks/bigym.md.")

_SPEC = {name: (pitch, instruction) for name, _, pitch, instruction in TASKS}


def proprio_joints(pitch: bool) -> tuple[str, ...]:
    """The joints of BiGym's ``proprioception`` qpos block, in order (``api_strict.md``)."""
    fingers = {h: (f"{h}_dex1_finger_joint_1", f"{h}_dex1_finger_joint_2") for h in HANDS}
    return ((WAIST_JOINTS if pitch else ()) + LEFT_ARM_JOINTS + fingers["left"]
            + RIGHT_ARM_JOINTS + fingers["right"]
            + ("pelvis_x", "pelvis_y", "pelvis_z", "pelvis_rz"))


def bigym_embodiment(resolution: int = IMAGE_SIZE) -> Embodiment:
    """The Unitree G1 with Dex1 grippers in BiGym 2.0: 14 arm joints, 2 grippers, 3 cameras, 50 Hz."""
    return Embodiment(
        name="bigym-g1-dex1",
        kind=EmbodimentKind.HUMANOID,
        control_hz=CONTROL_HZ,
        floating_base=True,
        joints=[Joint(name=n) for n in ARM_JOINTS],
        end_effectors=[EndEffector(name=h, has_gripper=True) for h in HANDS],
        cameras=[Camera(name=c, width=resolution, height=resolution) for c in CAMERAS],
    )


class BiGymRobot(Robot):
    """Drive one BiGym 2.0 benchmark task through the Robot interface.

    Args:
        task: One of the 20 benchmark task names (:data:`TASKS`).
        resolution: Camera side in pixels. 84 is the official configuration;
            any other value is BiGym's ``camera_shape`` override, which BiGym
            counts as result-affecting (its ``protocol_violations`` lists it).
    """

    simulated = True
    action_modes = (ControlMode.POSITION, ControlMode.BASE_VELOCITY)
    accepts_parts = True

    def __init__(self, task: str = "move_plate", resolution: int = IMAGE_SIZE,
                 embodiment: Embodiment | None = None) -> None:
        if task not in _SPEC:
            raise ValueError(f"unknown BiGym benchmark task {task!r}; tasks: {sorted(_SPEC)}")
        self.task = task
        self.pitch, self.instruction = _SPEC[task]
        self.resolution = int(resolution)
        if self.resolution < 1:
            raise ValueError(f"resolution must be positive, got {resolution}")
        self._embodiment = embodiment or bigym_embodiment(self.resolution)
        self._env: Any = None
        self._ts: Any = None
        self._slot: dict[str, int] = {}
        self._n_base = 0
        self._joints = proprio_joints(self.pitch)
        self._last: np.ndarray | None = None  # last raw outer action
        self._ticks = 0
        self._fell = False
        self.success, self.done, self.reward = False, False, 0.0

    @property
    def embodiment(self) -> Embodiment:
        return self._embodiment

    # ------------------------------------------------------------- lifecycle

    def _create_env(self) -> Any:
        """``bigym.loco.make(task)``, the task's official env; tests replace this."""
        try:
            from bigym.loco import make
        except ImportError as exc:
            raise RuntimeError(MISSING) from exc
        if self.resolution == IMAGE_SIZE:
            return make(self.task)
        return make(self.task, camera_shape=(self.resolution, self.resolution))

    def connect(self) -> None:
        if self._env is not None:
            return
        env = self._create_env()
        layout = env.wholebody_action_layout()
        dofs = [getattr(d, "value", d) for d in env.outer_action_floating_dofs]
        unknown = [d for d in dofs if d not in BASE_SLOTS]
        if unknown:
            raise RuntimeError(f"BiGym base dofs {unknown} have no hiBench mapping")
        slot = {BASE_SLOTS[d]: i for i, d in enumerate(dofs)}
        want = {"vx", "vy", "height", "wz"} | ({"pitch"} if self.pitch else set())
        if set(slot) != want:
            raise RuntimeError(f"{self.task}: BiGym base slots {sorted(slot)}, expected "
                               f"{sorted(want)}")
        limbs = tuple(n.split("/")[-1] for n in layout["limb_names"])
        if limbs != ARM_JOINTS or int(layout["gripper_count"]) != len(HANDS):
            raise RuntimeError(f"BiGym arm layout {limbs} + {layout['gripper_count']} "
                               f"grippers, expected ARM_JOINTS + 2")
        if tuple(env.config.camera_keys) != CAMERAS:
            raise RuntimeError(f"BiGym cameras {env.config.camera_keys}, expected {CAMERAS}")
        # Physical units map over the layout's true bounds, as BiGym's agent tooling does.
        env.set_action_stats(np.asarray(layout["action_low"], dtype=np.float32),
                             np.asarray(layout["action_high"], dtype=np.float32))
        self._env, self._slot, self._n_base = env, slot, len(dofs)
        self._dim = int(layout["action_dim"])
        self._low = np.asarray(layout["action_low"], dtype=np.float32)
        self._high = np.asarray(layout["action_high"], dtype=np.float32)

    def disconnect(self) -> None:
        if self._env is not None:
            self._env.close()
            self._env = None
        self._ts = self._last = None

    def reset(self, seed: int | None = None) -> None:
        """BiGym's seeded reset, its 200-step controller warmup included (not episode steps)."""
        if self._env is None:
            raise RuntimeError("BiGymRobot.connect() must be called before reset().")
        self._ts = self._env.reset(seed=None if seed is None else int(seed))
        # BiGym's own hold: zero velocity, standing height (and pitch 0), the arm
        # targets the warmup left and the current grippers.
        self._last = np.asarray(self._env.raw_hold_action(), dtype=np.float32).copy()
        self._ticks = 0
        self._fell = False
        self.success, self.done, self.reward = False, False, 0.0

    def now(self) -> float:
        """Simulated seconds since the last reset (50 Hz control ticks)."""
        return self._ticks * CONTROL_DT

    def episode_fell(self) -> bool:
        """Whether the controller reported a fall this episode (BiGym's fall latch).

        Latched per step, so it stays readable after :meth:`disconnect`.
        """
        return self._fell

    # ----------------------------------------------------------- observation

    def get_observation(self) -> Observation:
        if self._ts is None:
            raise RuntimeError("BiGymRobot.reset() must be called before get_observation().")
        env = self._env
        low = np.asarray(self._ts.low_dim_obs, dtype=np.float64)
        sl = {k: slice(*v) for k, v in env.low_dim_component_slices().items()}
        proprio = low[sl["proprioception"]]
        n = len(self._joints)
        if proprio.shape[0] != 2 * n:
            raise RuntimeError(f"BiGym proprioception has {proprio.shape[0]} values, "
                               f"expected {2 * n} for {self._joints}")
        qpos, qvel = dict(zip(self._joints, proprio[:n])), dict(zip(self._joints, proprio[n:]))
        closure = low[sl["proprioception_grippers"]]
        rgb = np.asarray(self._ts.rgb_obs)
        extra: dict[str, Any] = {
            "low_dim_obs": low.astype(np.float32),
            "base_yaw": float(qpos["pelvis_rz"]),
            "finger_pos": np.array([qpos[f"{h}_dex1_finger_joint_{i}"]
                                    for h in HANDS for i in (1, 2)]),
            "base_height_command": float(self._last[self._slot["height"]]),
        }
        if self.pitch:
            extra["waist_pos"] = np.array([qpos[j] for j in WAIST_JOINTS])
            extra["torso_pitch_command"] = float(self._last[self._slot["pitch"]])
        return Observation(
            joint_pos=np.array([qpos[j] for j in ARM_JOINTS]),
            joint_vel=np.array([qvel[j] for j in ARM_JOINTS]),
            base_position=np.array([qpos["pelvis_x"], qpos["pelvis_y"], qpos["pelvis_z"]]),
            gripper={h: float(1.0 - closure[i]) for i, h in enumerate(HANDS)},
            images={c: np.ascontiguousarray(np.transpose(rgb[i], (1, 2, 0)))
                    for i, c in enumerate(CAMERAS)},
            instruction=self.instruction,
            extra=extra,
        )

    # --------------------------------------------------------------- command

    def to_raw(self, action: Action) -> np.ndarray:
        """``action`` as BiGym's raw (physical) outer action; see the module docstring."""
        if self._last is None:
            raise RuntimeError("BiGymRobot.reset() must be called before send_action().")
        nb = self._n_base
        if not action.parts:
            if action.mode != ControlMode.POSITION or action.joint_target is None:
                raise ValueError("a BiGym action is the parts action of "
                                 "hibench.benchmarks.bigym.actions, or POSITION over the "
                                 f"{len(ARM_JOINTS)} arm joints")
            q = np.asarray(action.joint_target, dtype=float)
            if q.shape != (len(ARM_JOINTS),) or not np.all(np.isfinite(q)):
                raise ValueError(f"a POSITION action needs {len(ARM_JOINTS)} finite arm "
                                 f"joint targets (ARM_JOINTS order), got shape {q.shape}")
            raw = self._last.copy()
            for k in ("vx", "vy", "wz"):
                raw[self._slot[k]] = 0.0
            raw[nb:nb + len(ARM_JOINTS)] = q
            return raw
        q, grip, v, height, torso = bigym_command(action, self.pitch)
        raw = np.zeros(self._dim, dtype=np.float32)
        raw[self._slot["vx"]], raw[self._slot["vy"]], raw[self._slot["wz"]] = v
        raw[self._slot["height"]] = height
        if self.pitch:
            raw[self._slot["pitch"]] = torso
        raw[nb:nb + len(ARM_JOINTS)] = q
        raw[-len(HANDS):] = [1.0 - grip[h] for h in HANDS]  # openness -> BiGym closure
        return raw

    def hold(self) -> None:
        """Hold the current arm joints standing still (last height, pitch and grippers)."""
        if self._ts is None:
            return
        self.send_action(Action(mode=ControlMode.POSITION,
                                joint_target=self.get_observation().joint_pos))

    def _idle_step(self) -> None:
        if self._ts is None:
            return
        self._step(self._last)

    def _send_action(self, action: Action) -> None:
        self._step(self.to_raw(action))

    def _step(self, raw: np.ndarray) -> None:
        env = self._env
        raw = np.clip(np.asarray(raw, dtype=np.float32), self._low, self._high)
        norm = np.clip(env.normalize_action(raw), -1.0, 1.0).astype(np.float32)
        self._ts = env.step(norm)
        self._last = raw.copy()
        self._ticks += 1
        self.reward = float(self._ts.reward or 0.0)
        self._fell = bool(env.episode_fell())
        self.success = bool(env.episode_succeeded() and not self._fell)
        self.done = bool(self._ts.last())
