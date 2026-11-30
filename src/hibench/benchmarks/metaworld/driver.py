"""Meta-World simulator driver: one MT50 task (Sawyer arm, mocap end-effector) as a hiRobot robot.

Reproduces the environment side of starVLA's MT50 eval client
(``examples/simBenchmarks/MetaWorld/eval_files/eval_metaworld.py``), which
builds ``gym.make_vec("Meta-World/MT50", seed=4042, camera_name="corner2")``;
Evo-1's ``MetaWorld_evaluation/mt50_evo1_client_prompt.py`` does the same:

* Goals: Meta-World's own MT50 benchmark, ``metaworld.MT50(seed=goal_seed)``,
  holds 50 goals (object and target positions) per env. Under ``make_vec`` each
  sub-env's ``RandomTaskSelectWrapper`` draws one with ``np_random.choice(50)``
  before every reset, from an RNG seeded once with ``goal_seed``
  (``SawyerXYZEnv.reset`` ignores the seed passed to it). ``reset(k)``
  replays that: goal ``choice`` number ``k + 1`` of
  ``np.random.default_rng(goal_seed)``. Episode ``k`` here is episode ``k``
  there, for any ``k``, whatever ran before. A reset to the same goal gives the
  same scene, so ``reset(k)`` is deterministic.
* ``settle_steps`` (1) zero actions after each reset, as starVLA sends one
  "for environment stabilization". They are not episode steps.
* ``images[camera]``: the ``camera`` render (``corner2``, 480x480) rotated 180
  degrees (``[::-1, ::-1]``), as starVLA (``cv2.ROTATE_180``) and LeRobot
  (``np.flip(image, (0, 1))``) feed it to their policies. Other cameras are
  passed as rendered. starVLA's center crop and resize to 224 are model-side
  preprocessing and belong to the policy. ``camera_pos`` moves the camera
  first; LeRobot puts ``corner2`` at ``[0.75, 0.075, 0.7]``, the "modified
  corner2" of Seo et al. 2022 (Masked World Models).
* ``joint_pos``: the 7 Sawyer arm joints (``right_j0`` .. ``right_j6``).
  ``ee_poses["hand"]``: ``[x, y, z, qx, qy, qz, qw]``, position from Meta-World's
  observation (``obs[0:3]``) and orientation of the ``hand`` body.
  ``gripper["hand"]``: Meta-World's finger distance ``obs[3]`` (0 closed, 1
  open, already hiRobot's convention). ``extra["state"]``: the full 39-D
  Meta-World observation (goal included: MT50 sets ``partially_observable=False``).
  LeRobot gives policies ``state[:4]``, Evo-1 ``state[:8]``.
* Actions are :attr:`~hirobot.ControlMode.CARTESIAN_DELTA`:
  ``ee_targets["hand"]`` = ``[dx, dy, dz]`` (or 6 values whose rotation part
  is zero; the hand cannot rotate), in Meta-World's own units: ``[-1, 1]`` per
  axis, 1 = ``action_scale`` = 1 cm of mocap motion per step. Values outside
  are clipped, as starVLA clips to the action space. ``gripper["hand"]`` gives
  the fourth action entry.

Gripper conventions (``gripper=``):

* ``"openness"`` (default): hiRobot's opening in ``[0, 1]``, 0 closed and 1
  open. The driver sends Meta-World ``1 - 2g``. Meta-World's ``action[3]`` is
  an effort on the two finger actuators: +1 closes, -1 opens (its scripted
  policies grab with +1; reset holds the fingers open with -1).
* ``"raw"``: Meta-World's own ``[-1, 1]``, passed through unchanged, which
  is what policies trained on Meta-World data emit.

Success is Meta-World's ``info["success"]``, latched in :attr:`success`. ``done``
is Meta-World's truncation at ``max_path_length`` (500 steps, settle steps
included), which the default 400-step budget never reaches. ``hold()`` sends
nothing: the mocap target stays where it is until the next step.
``idle_step()`` steps the sim once with a zero delta and the last gripper
command. ``now()`` is simulated time since the last reset, 80 Hz control ticks
(``frame_skip`` 5 x 2.5 ms).

Meta-World is imported in :meth:`connect`. Run it from an environment with the
``metaworld`` extra and ``MUJOCO_GL=egl`` on a headless GPU box.
"""

from __future__ import annotations

import os
from functools import lru_cache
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
from hibench.benchmarks.metaworld.tasks import MT50_TASKS

#: Seed of starVLA's and Evo-1's MT50 eval: goal set and goal draws.
GOAL_SEED = 4042

#: Goals per env in a Meta-World benchmark (``metaworld._N_GOALS``).
NUM_GOALS = 50

CONTROL_HZ = 80  # 1 / (frame_skip 5 * timestep 0.0025)

ARM_JOINTS = tuple(f"right_j{i}" for i in range(7))

#: Cameras whose render is rotated 180 degrees before a policy sees it.
ROTATED_CAMERAS = ("corner2",)


def metaworld_embodiment(camera: str = "corner2", resolution: int = 480) -> Embodiment:
    """The Sawyer in Meta-World: 7 arm joints, one gripper, one camera, 80 Hz."""
    return Embodiment(
        name="metaworld-sawyer",
        kind=EmbodimentKind.ARM,
        control_hz=CONTROL_HZ,
        floating_base=False,
        joints=[Joint(name=name) for name in ARM_JOINTS],
        end_effectors=[EndEffector(name="hand", has_gripper=True)],
        cameras=[Camera(name=camera, width=resolution, height=resolution)],
    )


def to_metaworld_gripper(value: float, mode: str) -> float:
    """``Action.gripper`` value -> Meta-World's ``action[3]`` (-1 open, +1 closed)."""
    if mode == "openness":
        return 1.0 - 2.0 * float(value)
    gripper_mode(mode)  # raises on an unknown mode
    return float(value)


def goal_index(seed: int, goal_seed: int = GOAL_SEED, num_goals: int = NUM_GOALS) -> int:
    """The goal episode ``seed`` gets: draw ``seed + 1`` of ``default_rng(goal_seed).choice``."""
    rng = np.random.default_rng(goal_seed)
    for _ in range(seed):
        rng.choice(num_goals)
    return int(rng.choice(num_goals))


@lru_cache(maxsize=2)
def _mt50_goals(goal_seed: int) -> dict[str, list[Any]]:
    """``metaworld.MT50(seed=goal_seed)``'s tasks by env name (about 20 s, once per process).

    One env's goals depend on the ones generated before it (one global RNG
    stream), so the whole MT50 set is built, as ``make_vec`` does.
    """
    import metaworld

    goals: dict[str, list[Any]] = {}
    for task in metaworld.MT50(seed=goal_seed).train_tasks:
        goals.setdefault(task.env_name, []).append(task)
    return goals


@register_body("metaworld")
class MetaWorldRobot(Robot):
    """Drive one Meta-World MT50 task through the Robot interface.

    Args:
        embodiment: The embodiment; :func:`metaworld_embodiment` when ``None``.
        task: MT50 env name (``"reach-v3"``) or index in MT50 order.
        gripper: ``"openness"`` (``[0, 1]``, 0 closed) or ``"raw"``
            (Meta-World's ``[-1, 1]``, +1 closed); see the module docstring.
        camera: Camera rendered into ``images`` (``corner2``).
        camera_pos: Optional ``[x, y, z]`` to move ``camera`` to before rendering.
        resolution: Render size (Meta-World's default 480).
        goal_seed: Seed of the MT50 goal set and of the goal draws.
        settle_steps: Zero actions after reset, not counted as episode steps.
    """

    simulated = True
    action_modes = (ControlMode.CARTESIAN_DELTA,)

    ee_name = "hand"

    def __init__(
        self,
        embodiment: Embodiment | None = None,
        task: str | int = "reach-v3",
        gripper: str = "openness",
        camera: str = "corner2",
        camera_pos: Any = None,
        resolution: int = 480,
        goal_seed: int = GOAL_SEED,
        settle_steps: int = 1,
    ) -> None:
        names = [name for name, _, _ in MT50_TASKS]
        if isinstance(task, int) or str(task).isdigit():
            task = names[int(task)]
        if task not in names:
            raise ValueError(f"unknown Meta-World MT50 task {task!r}")
        gripper = gripper_mode(gripper)
        self.task_name = str(task)
        self.task_id = names.index(self.task_name)
        self.instruction = MT50_TASKS[self.task_id][1]
        self.gripper_mode = gripper
        self.camera = camera
        self.camera_pos = None if camera_pos is None else [float(v) for v in camera_pos]
        self.resolution = int(resolution)
        self._embodiment = embodiment or metaworld_embodiment(camera, self.resolution)
        self.goal_seed = int(goal_seed)
        self.settle_steps = int(settle_steps)
        self._env: Any = None
        self._goals: list[Any] = []
        self._obs: np.ndarray | None = None
        self._ticks = 0  # control ticks since the last reset (settle ticks included)
        self._last_gripper = to_metaworld_gripper(1.0, "openness")  # open
        self.goal: int | None = None
        self.reward = 0.0
        self.success = False
        self.done = False

    @property
    def embodiment(self) -> Embodiment:
        return self._embodiment

    def now(self) -> float:
        """Simulated seconds since the last reset: control ticks / 80 Hz."""
        return self._ticks / CONTROL_HZ

    # ------------------------------------------------------------ lifecycle

    def _create_env(self) -> tuple[Any, list[Any]]:
        """Build the task env and its MT50 goals; tests replace this."""
        os.environ.setdefault("MUJOCO_GL", "egl")
        if os.environ["MUJOCO_GL"] == "egl":
            os.environ.setdefault("PYOPENGL_PLATFORM", "egl")
        try:
            from metaworld.env_dict import MT50_V3
        except ImportError as exc:
            raise ImportError(
                "The metaworld benchmark needs Meta-World 3.1 (mujoco 3.3); install "
                "hibench[metaworld] in its own environment (see docs/benchmarks/metaworld.md)."
            ) from exc
        env = MT50_V3[self.task_name](render_mode="rgb_array", camera_name=self.camera,
                                      width=self.resolution, height=self.resolution)
        if self.camera_pos is not None:
            env.model.cam_pos[env.model.camera(self.camera).id] = self.camera_pos
        return env, _mt50_goals(self.goal_seed)[self.task_name]

    def connect(self) -> None:
        if self._env is None:
            self._env, self._goals = self._create_env()

    def reset(self, seed: int | None = None) -> None:
        """Start episode ``seed``: its MT50 goal (:func:`goal_index`), then the settle steps."""
        if self._env is None:
            raise RuntimeError("MetaWorldRobot.connect() must be called before reset().")
        episode = 0 if seed is None else int(seed)
        self.goal = goal_index(episode, self.goal_seed, len(self._goals))
        self._env.set_task(self._goals[self.goal])
        obs, _ = self._env.reset()
        self._obs = np.asarray(obs, dtype=np.float64)
        self.reward, self.success, self.done = 0.0, False, False
        self._ticks = 0
        self._last_gripper = to_metaworld_gripper(1.0, "openness")
        for _ in range(self.settle_steps):
            self._step(np.zeros(4), judge=False)

    # --------------------------------------------------------------- observe

    def get_observation(self) -> Observation:
        if self._obs is None or self._env is None:
            raise RuntimeError("MetaWorldRobot.reset() must be called before get_observation().")
        data = self._env.data
        state = self._obs
        w, x, y, z = np.asarray(data.body("hand").xquat, dtype=np.float64)
        image = np.asarray(self._env.render())
        if self.camera in ROTATED_CAMERAS:
            image = image[::-1, ::-1]
        return Observation(
            joint_pos=np.array([data.joint(n).qpos[0] for n in ARM_JOINTS], dtype=np.float32),
            joint_vel=np.array([data.joint(n).qvel[0] for n in ARM_JOINTS], dtype=np.float32),
            ee_poses={self.ee_name: np.concatenate([state[:3], [x, y, z, w]]).astype(np.float32)},
            gripper={self.ee_name: float(np.clip(state[3], 0.0, 1.0))},
            images={self.camera: np.ascontiguousarray(image)},
            instruction=self.instruction,
            extra={"state": state.astype(np.float32), "goal": self.goal},
        )

    # --------------------------------------------------------------- command

    def hold(self) -> None:
        """Send nothing: the mocap target stays put until the next step."""

    def _send_action(self, action: Action) -> None:
        """Step the sim one control tick (80 Hz) by an end-effector position delta."""
        if self._env is None or self._obs is None:
            raise RuntimeError("MetaWorldRobot.reset() must be called before send_action().")
        if action.mode != ControlMode.CARTESIAN_DELTA:
            raise ValueError(f"Meta-World takes CARTESIAN_DELTA actions, got {action.mode}")
        if self.ee_name not in action.ee_targets:
            raise ValueError(f"Meta-World action needs ee_targets[{self.ee_name!r}] "
                             f"(got {sorted(action.ee_targets)})")
        if self.ee_name not in action.gripper:
            raise ValueError(f"Meta-World action needs gripper[{self.ee_name!r}] "
                             f"(got {sorted(action.gripper)})")
        delta = np.asarray(action.ee_targets[self.ee_name], dtype=np.float64).reshape(-1)
        if delta.shape[0] == 6:
            if np.any(delta[3:] != 0):
                raise ValueError("the Meta-World hand cannot rotate; the rotation delta "
                                 f"must be zero, got {delta[3:].tolist()}")
            delta = delta[:3]
        if delta.shape[0] != 3:
            raise ValueError(f"ee_targets[{self.ee_name!r}] has {delta.shape[0]} dims, "
                             "expected 3 (or 6 with zero rotation)")
        grip = to_metaworld_gripper(action.gripper[self.ee_name], self.gripper_mode)
        self._step(np.append(delta, grip))

    def _idle_step(self) -> None:
        """One tick with a zero delta and the last gripper command (the arm stays put)."""
        if self._env is None or self._obs is None:
            return
        self._step(np.array([0.0, 0.0, 0.0, self._last_gripper]))

    def _step(self, env_action: np.ndarray, judge: bool = True) -> None:
        env_action = np.clip(np.asarray(env_action, dtype=np.float32), -1.0, 1.0)
        obs, reward, _, truncated, info = self._env.step(env_action)
        self._ticks += 1
        self._last_gripper = float(env_action[-1])
        self._obs = np.asarray(obs, dtype=np.float64)
        if judge:
            self.reward = float(reward)
            self.success = self.success or bool(info.get("success", 0))
            self.done = bool(truncated)

    def disconnect(self) -> None:
        if self._env is not None:
            self._env.close()
            self._env = None
        self._obs = None
