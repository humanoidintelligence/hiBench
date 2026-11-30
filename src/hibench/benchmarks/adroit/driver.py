"""``AdroitRobot``: one Adroit task (Gymnasium-Robotics v1) as a simulated hiRobot driver.

Embodiment: the Adroit (Shadow-style) hand, 24 wrist and finger joints, on an
arm with 0 (pen), 2 (hammer), 4 (door) or 6 (relocate) DoF. Every actuator is a
MuJoCo position servo, so the driver takes ``POSITION`` actions: absolute joint
targets in radians (metres for the arm slides), in actuator order, which is
``qpos[:nu]``. The driver maps a target ``q`` to the env's normalized action
``a = (q - act_mean) / act_rng`` clipped to ``[-1, 1]``; that is the inverse of the
env's own ``act_mean + a * act_rng``, so ``q`` outside the actuator's
``ctrlrange`` is clamped exactly as the env would. A policy whose model emits
the env's normalized actions converts with the ``act_mean`` / ``act_rng`` in
``Observation.extra`` (model-side, not done here). No gripper: the hand's
fingers are joints.

One action is ``protocol.repeats`` env steps (DP3: 2, D4RL: 1) of
``frame_skip`` 5 x 2 ms; ``now()`` is simulated seconds since the reset. The
repeats stop early when the episode ends (DP3's ``BasicAdroitEnv.step``).

Observation: ``joint_pos`` / ``joint_vel`` of the actuated joints; ``images`` (and
``depth``, metres) from each declared camera, rows top to bottom; ``extra``:
``state`` (Gymnasium's state vector, what D4RL / DAPG policies read),
``qpos`` / ``qvel`` (full, objects included), ``act_mean`` / ``act_rng``,
``goal_achieved`` (at the last env step) and ``n_goal_achieved`` (env steps so
far with the goal met). DP3's 24-D ``agent_pos`` is ``joint_pos[n_arm:]``, the
hand joints (its ``rrl_multicam.py`` slices ``qpos`` the same way). DP3 builds
its point cloud from the depth of its camera; :meth:`camera_info` gives the
intrinsics and the world pose of each camera's optical frame for that, and
DP3's crop and transform are model-side. mujoco-py, which DP3 renders with,
returns images bottom row first; these are top row first.

Goal per env step (:func:`~.tables.pen_goal`, :func:`~.tables.door_goal`): pen
and door use the protocol's checks, hammer and relocate Gymnasium's
``info["success"]``. A pen below :data:`~.tables.PEN_DROP_Z` ends the episode
(``done``), as mj_envs' ``pen_v0`` does; nothing else does: the step budget is
the evaluator's. ``success`` is the goal at the last env step; the protocol's
verdict is :meth:`episode_success`, which the benchmark's ``judge`` reads.

``hold()`` steps nothing: it makes the current joint positions the command an
``idle_step()`` (one action's worth of env steps) keeps sending.
"""

from __future__ import annotations

import os
from typing import Any

import numpy as np
from hirobot import (
    Action,
    Camera,
    CameraMount,
    ControlMode,
    Embodiment,
    EmbodimentKind,
    EndEffector,
    Joint,
    Observation,
    Robot,
    register_body,
)

from hibench.benchmarks.adroit.tables import (
    ARM_JOINTS,
    DP3_DEFAULT_CAMERA,
    DP3_SCORE_ACTIONS,
    ENV_DT,
    INSTRUCTIONS,
    PEN_DROP_Z,
    PROTOCOLS,
    TASKS,
    cameras_for,
    door_goal,
    joint_rows,
    optical_quat_xyzw,
    pen_goal,
)

#: Render size of DP3's cameras (``PointCloudGenerator(img_size=84)``).
RESOLUTION = 84


def default_cameras(task: str, protocol: str) -> list[str]:
    """DP3's point-cloud camera for ``dp3``; Gymnasium's ``vil_camera`` for ``d4rl``."""
    return [DP3_DEFAULT_CAMERA[task]] if protocol == "dp3" else ["vil_camera"]


def adroit_embodiment(task: str, protocol: str = "dp3", cameras: list[str] | None = None,
                      resolution: int = RESOLUTION, depth: bool = True) -> Embodiment:
    """The hand (and arm) of ``task``: actuated joints, the hand's joints, world-fixed cameras."""
    poses = cameras_for(task, protocol)
    names = default_cameras(task, protocol) if cameras is None else list(cameras)
    unknown = [n for n in names if n not in poses]
    if unknown:
        raise ValueError(f"Adroit {task} has no camera {unknown}; cameras: {sorted(poses)}")
    rows = joint_rows(task)
    n_arm = len(ARM_JOINTS[task])
    return Embodiment(
        name=f"adroit-{task}",
        kind=EmbodimentKind.ARM,
        control_hz=round(1.0 / (ENV_DT * PROTOCOLS[protocol].repeats)),
        floating_base=False,
        joints=[Joint(name=n, position_limit=lim, axis=axis, parent_link=parent)
                for n, lim, axis, parent in rows],
        end_effectors=[EndEffector(name="hand", joints=[r[0] for r in rows[n_arm:]])],
        cameras=[
            Camera(name=n, width=resolution, height=resolution, depth=depth,
                   mount=CameraMount(body="world", pos=poses[n].pos,
                                     quat=optical_quat_xyzw(poses[n].quat), fovy=poses[n].fovy))
            for n in names
        ],
    )


@register_body("adroit")
class AdroitRobot(Robot):
    """Drive one Adroit task through the Robot interface.

    Args:
        task: ``pen``, ``door``, ``hammer`` or ``relocate``.
        protocol: ``dp3`` (default) or ``d4rl``; see :data:`~.tables.PROTOCOLS`.
        cameras: Cameras rendered into ``images`` / ``depth``; :func:`default_cameras`
            when ``None``, none for ``[]``.
        resolution: Square render size (84, DP3's).
        depth: Also render depth (metres) for each camera.
        embodiment: Overrides :func:`adroit_embodiment`.
    """

    simulated = True
    action_modes = (ControlMode.POSITION,)

    def __init__(self, task: str = "door", protocol: str = "dp3",
                 cameras: list[str] | None = None, resolution: int = RESOLUTION,
                 depth: bool = True, embodiment: Embodiment | None = None) -> None:
        if task not in TASKS:
            raise ValueError(f"unknown Adroit task {task!r}; tasks: {list(TASKS)}")
        if protocol not in PROTOCOLS:
            raise ValueError(f"protocol must be one of {sorted(PROTOCOLS)}, got {protocol!r}")
        self.task_name = task
        self.protocol_name = protocol
        self.protocol = PROTOCOLS[protocol]
        self.instruction = INSTRUCTIONS[task]
        self._embodiment = embodiment or adroit_embodiment(task, protocol, cameras,
                                                           int(resolution), bool(depth))
        self.camera_names = [c.name for c in self._embodiment.cameras]
        self.n_arm = len(ARM_JOINTS[task])
        self.nu = len(joint_rows(task))
        self._sim: Any = None
        self._ctrl: np.ndarray | None = None  # normalized command idle_step repeats
        self._env_steps = 0
        self.goal_achieved = False
        self.n_goal_achieved = 0
        #: Goal at the last env step of each action (and idle step) since the reset.
        self.action_goals: list[bool] = []
        self.reward = 0.0
        self.success = False
        self.done = False

    @property
    def embodiment(self) -> Embodiment:
        return self._embodiment

    def now(self) -> float:
        """Simulated seconds since the last reset (env steps x 10 ms)."""
        return self._env_steps * ENV_DT

    # ------------------------------------------------------------ lifecycle

    def _create_sim(self) -> Any:
        """Build the Gymnasium env (:class:`~.sim.GymAdroit`); tests replace this."""
        os.environ.setdefault("MUJOCO_GL", "egl")
        if os.environ["MUJOCO_GL"] == "egl":
            os.environ.setdefault("PYOPENGL_PLATFORM", "egl")
        try:
            from hibench.benchmarks.adroit.sim import make_sim
        except ImportError as exc:
            raise ImportError(
                "The adroit benchmark needs gymnasium-robotics 1.4 (mujoco); install "
                "hibench[adroit] in its own environment (see docs/benchmarks/adroit.md)."
            ) from exc
        extra = cameras_for(self.task_name, self.protocol_name)
        return make_sim(self.task_name, extra if self.protocol_name == "dp3" else None)

    def connect(self) -> None:
        if self._sim is None:
            self._sim = self._create_sim()
            if int(self._sim.nu) != self.nu:
                raise RuntimeError(f"Adroit {self.task_name}: model has {self._sim.nu} "
                                   f"actuators, the joint table {self.nu}")

    def reset(self, seed: int | None = None) -> None:
        """Gymnasium's ``reset(seed=seed)``: the seed draws the object / target placement."""
        if self._sim is None:
            raise RuntimeError("AdroitRobot.connect() must be called before reset().")
        self._sim.reset(seed)
        self._env_steps = 0
        self.goal_achieved = False
        self.n_goal_achieved = 0
        self.action_goals = []
        self.reward, self.success, self.done = 0.0, False, False
        self._ctrl = self.to_env_action(self._sim.qpos[:self.nu])

    def disconnect(self) -> None:
        if self._sim is not None:
            self._sim.close()
            self._sim = None

    # --------------------------------------------------------------- observe

    def get_observation(self) -> Observation:
        if self._sim is None or self._ctrl is None:
            raise RuntimeError("AdroitRobot.reset() must be called before get_observation().")
        sim = self._sim
        qpos, qvel = sim.qpos, sim.qvel
        images, depths = {}, {}
        for cam in self._embodiment.cameras:
            rgb, dep = sim.render(cam.name, cam.width, cam.height, cam.depth)
            images[cam.name] = rgb
            if dep is not None:
                depths[cam.name] = dep
        return Observation(
            joint_pos=qpos[:self.nu].astype(np.float32),
            joint_vel=qvel[:self.nu].astype(np.float32),
            images=images,
            depth=depths,
            instruction=self.instruction,
            extra={
                "state": sim.state_obs().astype(np.float32),
                "qpos": qpos,
                "qvel": qvel,
                "act_mean": sim.act_mean.copy(),
                "act_rng": sim.act_rng.copy(),
                "goal_achieved": self.goal_achieved,
                "n_goal_achieved": self.n_goal_achieved,
            },
        )

    # --------------------------------------------------------------- command

    def to_env_action(self, target: np.ndarray) -> np.ndarray:
        """Joint targets -> the env's normalized action, clipped to ``[-1, 1]``."""
        q = np.asarray(target, dtype=float).reshape(-1)
        if q.shape[0] != self.nu:
            raise ValueError(f"Adroit {self.task_name} takes {self.nu} joint targets, "
                             f"got {q.shape[0]}")
        return np.clip((q - self._sim.act_mean) / self._sim.act_rng, -1.0, 1.0)

    def hold(self) -> None:
        """Make the current joint positions the command; no env step."""
        if self._sim is not None and self._ctrl is not None:
            self._ctrl = self.to_env_action(self._sim.qpos[:self.nu])

    def set_gains(self, kp, kd) -> None:
        """The servo gains are the model's; nothing to set."""

    def _send_action(self, action: Action) -> None:
        if self._sim is None or self._ctrl is None:
            raise RuntimeError("AdroitRobot.reset() must be called before send_action().")
        if action.mode != ControlMode.POSITION:
            raise ValueError(f"Adroit takes POSITION actions, got {action.mode}")
        if action.joint_target is None:
            raise ValueError("Adroit actions need joint_target (all actuated joints)")
        target = np.asarray(action.joint_target, dtype=float).reshape(-1)
        if action.joint_names is not None:
            names = [j.name for j in self._embodiment.joints]
            if list(action.joint_names) != names:
                raise ValueError("Adroit actions command every actuated joint, in "
                                 f"actuator order {names}")
        self._ctrl = self.to_env_action(target)
        self._act()

    def _idle_step(self) -> None:
        """One action's worth of env steps under the last command."""
        if self._sim is None or self._ctrl is None:
            return
        self._act()

    def _act(self) -> None:
        """``protocol.repeats`` env steps, stopping early once the episode is done."""
        if self.done:
            return
        reward = 0.0
        for _ in range(self.protocol.repeats):
            r, gym_success = self._sim.step(self._ctrl)
            self._env_steps += 1
            reward += r
            self.goal_achieved = self._goal(gym_success)
            self.n_goal_achieved += int(self.goal_achieved)
            if self.task_name == "pen" and self._sim.pen_measures()[2] < PEN_DROP_Z:
                self.done = True
                break
        self.reward = reward
        self.success = self.goal_achieved
        self.action_goals.append(self.goal_achieved)

    def _goal(self, gym_success: bool) -> bool:
        if self.task_name == "pen":
            dist, orien, _ = self._sim.pen_measures()
            return pen_goal(dist, orien, self.protocol)
        if self.task_name == "door":
            return door_goal(self._sim.door_angle(), self.protocol)
        return bool(gym_success)

    # --------------------------------------------------------------- verdict

    def episode_success(self) -> bool:
        """The protocol's verdict on the episode so far.

        ``dp3``: the goal at the last env step (DP3's runner scores the last
        ``info["goal_achieved"]``). ``d4rl``: the goal held on more than
        ``hold_steps`` env steps (``evaluate_success`` in mj_envs / D4RL).
        """
        hold = self.protocol.hold_steps
        if hold is None:
            return bool(self.action_goals and self.action_goals[-1])
        return self.n_goal_achieved > hold[self.task_name]

    def final_goal_mean(self) -> float:
        """Mean goal over the last :data:`~.tables.DP3_SCORE_ACTIONS` actions (DP3's episode score)."""
        last = self.action_goals[-DP3_SCORE_ACTIONS:]
        return float(np.mean(last)) if last else 0.0
