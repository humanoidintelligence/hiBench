"""RoboTwin 2.0 simulator driver: one RoboTwin task (dual-arm aloha-agilex, SAPIEN) as a hiRobot robot.

Reproduces the environment side of RoboTwin's own eval
(``scripts/eval_policy_xpolicylab.py`` at commit ``ea8b2112``, ``eval_remote_policy``,
lines 777-975), so a policy sees what RoboTwin's eval gives it:

* ``reset(seed)`` takes a RoboTwin seed (``100000 + k``). It closes the previous
  episode (``close_env``, clearing SAPIEN's asset cache every ``clear_cache_freq``
  episodes, 5 in the task configs), calls ``setup_demo(now_ep_num, seed,
  is_test=True, **args)`` and ``set_instruction`` with the instruction listed for
  that seed. ``setup_demo`` builds the scene and settles it (``check_stable``,
  2500 physics steps); those steps are not episode steps.
* One ``send_action`` is one ``take_action(qpos, "qpos")``: RoboTwin plans a
  time-optimal (TOPP) path from the current joints to the target at 250 Hz and
  steps physics until both arms arrive (50 physics steps when TOPP fails), checking
  success after every physics step. A step therefore covers a variable stretch of
  simulated time; :meth:`now` counts physics steps x 1/250 s. RoboTwin's
  ``step_lim`` counts these calls.
* Actions are :attr:`~hirobot.ControlMode.POSITION`: ``joint_target`` holds the 12
  arm joints (left ``fl_joint1-6``, then right ``fr_joint1-6``) and
  ``gripper["left"]`` / ``gripper["right"]`` the openings. RoboTwin's gripper value
  is already hiRobot's convention (``[0, 1]``, 0 closed, 1 open; the arms start
  open at 1.0), so it is passed through. A missing gripper keeps its current
  value, as RoboTwin's eval client does.
* Observations: ``images`` from ``head_camera``, ``left_camera`` and
  ``right_camera`` (240x320, ray-traced), the cameras RoboTwin's eval sends
  (``CAMERA_NAME_MAP``); ``front_camera`` is rendered by RoboTwin but not sent, so
  it is left out. ``joint_pos`` is the 12 arm joints, ``gripper`` the two
  openings, ``ee_poses`` the end poses converted from RoboTwin's
  ``[x, y, z, qw, qx, qy, qz]`` to hiRobot's ``[x, y, z, qx, qy, qz, qw]``, and
  ``extra["qpos"]`` RoboTwin's 14-D ``joint_action.vector`` (left 6 + gripper,
  right 6 + gripper), the state policies trained on RoboTwin data read. Rendering
  takes seconds, so it happens only when the policy asks for an observation.
* ``success`` is RoboTwin's ``eval_success`` (``check_success`` during the last
  action), latched; ``done`` is success or ``take_action_cnt >= step_lim``.
* ``hold()`` and ``idle_step()`` send the current joint targets and grippers
  (one ``take_action``, so RoboTwin counts it too).

RoboTwin, SAPIEN and torch are imported in :meth:`connect`. RoboTwin's code reads
its configs and assets by paths relative to its checkout, so the driver puts the
checkout on ``sys.path`` and changes the working directory to it while connected
(restored in :meth:`disconnect`), as RoboTwin's own scripts do.
"""

from __future__ import annotations

import hashlib
import importlib
import json
import os
import sys
from collections.abc import Sequence
from pathlib import Path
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

#: Cameras RoboTwin's eval passes to the policy (``CAMERA_NAME_MAP``), D435 240x320.
CAMERAS = ("head_camera", "left_camera", "right_camera")
CAMERA_HW = (240, 320)

#: Physics timestep of every RoboTwin scene (``setup_scene``: ``1 / 250``).
PHYSICS_DT = 1.0 / 250.0

ARMS = ("left", "right")
ARM_JOINTS = tuple(f"fl_joint{i}" for i in range(1, 7)) + tuple(f"fr_joint{i}" for i in range(1, 7))


def robotwin_embodiment() -> Embodiment:
    """aloha-agilex as RoboTwin's eval drives it: 2 x 6 arm joints, 2 grippers, 3 cameras.

    ``control_hz`` is nominal (30, the frequency RoboTwin's eval client reports to
    the policy); a RoboTwin step lasts as long as its interpolated motion.
    """
    h, w = CAMERA_HW
    return Embodiment(
        name="robotwin-aloha-agilex",
        kind=EmbodimentKind.ARM,
        control_hz=30,
        floating_base=False,
        joints=[Joint(name=n) for n in ARM_JOINTS],
        end_effectors=[EndEffector(name=a, has_gripper=True) for a in ARMS],
        cameras=[Camera(name=c, width=w, height=h) for c in CAMERAS],
    )


def wxyz_to_xyzw(pose: Sequence[float]) -> np.ndarray:
    """RoboTwin end pose ``[x, y, z, qw, qx, qy, qz]`` -> hiRobot ``[x, y, z, qx, qy, qz, qw]``."""
    p = np.asarray(pose, dtype=np.float64).reshape(-1)
    if p.shape[0] != 7:
        raise ValueError(f"end pose must have 7 values, got {p.shape[0]}")
    return np.concatenate([p[:3], p[4:7], p[3:4]])


def resolve_root(root: str | os.PathLike | None, env_var: str = "ROBOTWIN_ROOT") -> Path:
    """The upstream checkout: ``root`` if given, else ``$<env_var>``."""
    value = root or os.environ.get(env_var)
    if not value:
        raise RuntimeError(f"set the checkout path with -o root=<path> or ${env_var}")
    path = Path(value).expanduser().resolve()
    if not (path / "envs" / "_base_task.py").is_file():
        raise RuntimeError(f"{path} is not a RoboTwin checkout (no envs/_base_task.py)")
    return path


class RoboTwinRobot(Robot):
    """Drive one RoboTwin task through the Robot interface.

    Args:
        task_name: RoboTwin task (``envs/<task_name>.py``), e.g. ``"adjust_bottle"``.
        task_config: Config under the task-config directory: ``demo_clean`` (Easy)
            or ``demo_randomized`` (Hard).
        episodes: ``(seed, instruction)`` per protocol episode, in order; ``reset``
            looks the instruction up by seed (a seed not listed gets the task name,
            RoboTwin's fallback).
        root: RoboTwin checkout; ``$ROBOTWIN_ROOT`` when ``None``.
        fingerprint: Expected fingerprint of the resolved configs and task code (the
            rule vla-evaluation-harness ships its seed lists with). ``connect``
            refuses a checkout that does not match, since the listed seeds were
            expert-checked against that code. ``None`` skips the check.
    """

    simulated = True
    action_modes = (ControlMode.POSITION,)

    #: Where the task configs live in the checkout, relative to its root.
    config_dir = "env_cfg/task_config"
    #: Environment variable naming the checkout.
    root_env = "ROBOTWIN_ROOT"
    #: Raised when the checkout's task module (and so SAPIEN / torch) cannot be imported.
    missing_message = (
        "The robotwin benchmark needs RoboTwin 2.0, SAPIEN 3.0.0b1 and torch; install "
        "hibench[robotwin] in its own environment (see docs/benchmarks/robotwin.md).")

    def __init__(self, task_name: str, task_config: str,
                 episodes: Sequence[tuple[int, str]] = (), root: str | None = None,
                 fingerprint: str | None = None) -> None:
        self.task_name = task_name
        self.task_config = task_config
        self.episodes = [(int(s), str(i)) for s, i in episodes]
        self.root = root
        self.expected_fingerprint = fingerprint
        self.instruction: str = task_name
        self._embodiment = robotwin_embodiment()
        self._env: Any = None
        self._args: dict[str, Any] | None = None
        self._root: Path | None = None
        self._old_cwd: str | None = None
        self._live = False  # an episode is set up and not yet closed
        self._episodes_run = 0
        self._physics_steps = 0
        self._obs: Observation | None = None
        self.success, self.done, self.reward = False, False, 0.0

    @property
    def embodiment(self) -> Embodiment:
        return self._embodiment

    # ------------------------------------------------------------- lifecycle

    def connect(self) -> None:
        if self._env is not None:
            return
        self._args = self._load_args()
        self._env = self._create_env()

    def _enter_root(self) -> Path:
        root = resolve_root(self.root, self.root_env)
        for p in (str(root), str(root / "description" / "utils")):
            if p not in sys.path:
                sys.path.insert(0, p)
        if self._old_cwd is None:
            self._old_cwd = os.getcwd()
        os.chdir(root)
        self._root = root
        return root

    def _load_args(self) -> dict[str, Any]:
        """The ``setup_demo`` kwargs, resolved as RoboTwin's eval resolves them."""
        root = self._enter_root()
        args = resolve_task_args(root / self.config_dir, self.task_name, self.task_config)
        if self.expected_fingerprint is not None:
            got = fingerprint(args, root, self.task_name)
            if got != self.expected_fingerprint:
                raise RuntimeError(
                    f"{self.task_name}/{self.task_config}: RoboTwin checkout {root} has "
                    f"fingerprint {got}, the seed list was checked against "
                    f"{self.expected_fingerprint}; use the pinned RoboTwin commit")
        return args

    def _create_env(self) -> Any:
        try:
            module = importlib.import_module(f"envs.{self.task_name}")
        except ImportError as exc:
            raise ImportError(self.missing_message) from exc
        return getattr(module, self.task_name)()

    def reset(self, seed: int | None = None) -> None:
        if self._env is None or self._args is None:
            raise RuntimeError("RoboTwinRobot.connect() must be called before reset().")
        index, seed, instruction = self._episode(seed)
        self._close_episode()
        self._env.setup_demo(now_ep_num=index, seed=seed, is_test=True, **self._args)
        self._live = True
        self.success, self.done, self.reward = False, False, 0.0
        self.instruction = self._start_episode(index, instruction)
        self._count_physics_steps()
        self._obs = None

    def _start_episode(self, index: int, instruction: str) -> str:
        """After ``setup_demo``: set the episode's instruction and return it."""
        self._env.set_instruction(instruction=instruction)
        return instruction

    def _episode(self, seed: int | None) -> tuple[int, int, str]:
        if seed is None:
            if not self.episodes:
                raise ValueError("reset() needs a seed: the driver has no episode list")
            seed = self.episodes[0][0]
        for i, (s, instruction) in enumerate(self.episodes):
            if s == int(seed):
                return i, s, instruction
        return 0, int(seed), self.task_name

    def _count_physics_steps(self) -> None:
        """Count ``scene.step`` calls from here on; ``setup_demo`` builds a new scene each time."""
        self._physics_steps = 0
        scene = self._env.scene
        step = type(scene).step

        def counted(*a: Any, **kw: Any) -> Any:
            self._physics_steps += 1
            return step(scene, *a, **kw)

        scene.step = counted

    def _close_episode(self) -> None:
        if not self._live:
            return
        self._live = False
        self._episodes_run += 1
        self._end_episode()
        every = int(self._args.get("clear_cache_freq") or 0) if self._args else 0
        self._env.close_env(clear_cache=bool(every) and self._episodes_run % every == 0)

    def _end_episode(self) -> None:
        """Before ``close_env`` of an episode that was set up."""

    def disconnect(self) -> None:
        if self._env is not None:
            if self._live:
                self._live = False
                self._end_episode()
                self._env.close_env(clear_cache=True)
            self._env = None
        self._obs = None
        if self._old_cwd is not None:
            os.chdir(self._old_cwd)
            self._old_cwd = None

    def now(self) -> float:
        """Simulated seconds since the reset: physics steps x 1/250 s."""
        return self._physics_steps * PHYSICS_DT

    # --------------------------------------------------------------- observe

    def get_observation(self) -> Observation:
        if not self._live:
            raise RuntimeError("RoboTwinRobot.reset() must be called before get_observation().")
        if self._obs is None:
            self._obs = self._convert(self._env.get_obs())
        return self._obs

    def _convert(self, raw: dict[str, Any]) -> Observation:
        cams = raw["observation"]
        joints = raw["joint_action"]
        ends = raw["endpose"]
        qpos = np.asarray(joints["vector"], dtype=np.float64)
        return Observation(
            joint_pos=np.concatenate([joints["left_arm"], joints["right_arm"]]).astype(np.float64),
            gripper={"left": float(joints["left_gripper"]),
                     "right": float(joints["right_gripper"])},
            ee_poses={a: wxyz_to_xyzw(ends[f"{a}_endpose"]) for a in ARMS},
            images={c: np.ascontiguousarray(cams[c]["rgb"]) for c in CAMERAS},
            instruction=self.instruction,
            extra={"qpos": qpos},
        )

    # --------------------------------------------------------------- command

    def _current(self) -> tuple[np.ndarray, dict[str, float]]:
        """Current arm joint targets and gripper values, read without rendering."""
        robot = self._env.robot
        left = list(robot.get_left_arm_jointState())
        right = list(robot.get_right_arm_jointState())
        joints = np.asarray(left[:-1] + right[:-1], dtype=np.float64)
        return joints, {"left": float(left[-1]), "right": float(right[-1])}

    def hold(self) -> None:
        """Command the current joint targets and grippers (one RoboTwin step)."""
        if not self._live:
            return
        joints, grippers = self._current()
        self.send_action(Action(mode=ControlMode.POSITION, joint_target=joints, gripper=grippers))

    def _send_action(self, action: Action) -> None:
        if not self._live:
            raise RuntimeError("RoboTwinRobot.reset() must be called before send_action().")
        if action.mode != ControlMode.POSITION:
            raise ValueError(f"RoboTwin takes POSITION actions, got {action.mode}")
        if action.joint_target is None:
            raise ValueError("RoboTwin action needs joint_target (12 arm joints)")
        target = np.asarray(action.joint_target, dtype=np.float64).reshape(-1)
        if target.shape[0] != len(ARM_JOINTS):
            raise ValueError(f"joint_target has {target.shape[0]} values, expected "
                             f"{len(ARM_JOINTS)} (left 6 then right 6 arm joints)")
        _, current = self._current()
        grip = {a: float(action.gripper.get(a, current[a])) for a in ARMS}
        self._step(np.concatenate([target[:6], [grip["left"]], target[6:], [grip["right"]]]))

    def _idle_step(self) -> None:
        """One RoboTwin step to the current joint targets and grippers."""
        if not self._live:
            return
        joints, grippers = self._current()
        self._step(np.concatenate([joints[:6], [grippers["left"]], joints[6:],
                                   [grippers["right"]]]))

    def _step(self, qpos: np.ndarray) -> None:
        self._env.take_action(qpos, action_type="qpos")
        self._obs = None
        self.success = self.success or bool(self._env.eval_success)
        ended = self._after_action()
        self.reward = 1.0 if self.success else 0.0
        self.done = (self.success or ended
                     or self._env.take_action_cnt >= self._env.step_lim)

    def _after_action(self) -> bool:
        """After each ``take_action``: extra checks; True ends the episode. None here."""
        return False

    def set_gains(self, kp, kd) -> None:
        pass


def resolve_task_args(config_dir: Path, task_name: str, task_config: str) -> dict[str, Any]:
    """The ``setup_demo`` kwargs as RoboTwin's eval builds them (``get_task_args``).

    Reads ``<task_config>.yml``, the embodiment and camera configs, and sets
    ``eval_mode`` (which loads ``step_lim`` from ``_eval_step_limit.yml``). Paths
    in the embodiment config are relative to the checkout (the working directory).
    """
    import yaml

    with open(config_dir / f"{task_config}.yml", encoding="utf-8") as f:
        args: dict[str, Any] = yaml.safe_load(f)
    args["task_name"] = task_name
    args["task_config"] = task_config
    with open(config_dir / "_embodiment_config.yml", encoding="utf-8") as f:
        embodiments = yaml.safe_load(f)
    kind = args["embodiment"]
    if len(kind) == 1:
        args["left_robot_file"] = embodiments[kind[0]]["file_path"]
        args["right_robot_file"] = embodiments[kind[0]]["file_path"]
        args["dual_arm_embodied"] = True
    elif len(kind) == 3:
        args["left_robot_file"] = embodiments[kind[0]]["file_path"]
        args["right_robot_file"] = embodiments[kind[1]]["file_path"]
        args["embodiment_dis"] = kind[2]
        args["dual_arm_embodied"] = False
    else:
        raise ValueError(f"embodiment must list 1 or 3 items, got {kind!r}")
    for side in ARMS:
        with open(Path(args[f"{side}_robot_file"]) / "config.yml", encoding="utf-8") as f:
            args[f"{side}_embodiment_config"] = yaml.safe_load(f)
    with open(config_dir / "_camera_config.yml", encoding="utf-8") as f:
        cameras = yaml.safe_load(f)
    head = args["camera"]["head_camera_type"]
    args["head_camera_h"] = cameras[head]["h"]
    args["head_camera_w"] = cameras[head]["w"]
    args["eval_mode"] = True
    return args


def fingerprint(args: dict[str, Any], root: Path, task_name: str) -> str:
    """vla-evaluation-harness's expert-seed fingerprint: resolved args, task and base-task code.

    Same rule as ``RoboTwinBenchmark.fingerprint`` in vla-evaluation-harness
    (``src/vla_eval/benchmarks/robotwin/benchmark.py``, Apache-2.0): sha256 over the
    args as sorted JSON, then ``envs/<task>.py`` and ``envs/_base_task.py``; the
    first 16 hex digits.
    """
    h = hashlib.sha256(json.dumps(args, sort_keys=True, default=str).encode())
    for name in (task_name, "_base_task"):
        h.update((root / "envs" / f"{name}.py").read_bytes())
    return h.hexdigest()[:16]
