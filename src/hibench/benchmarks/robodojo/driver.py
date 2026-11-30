"""RoboDojo simulator driver: one RoboDojo task (dual ARX X5 arms, Isaac Sim 5.1) as a hiRobot robot.

Reproduces the environment side of RoboDojo's own eval (``src/eval_client/main.py``
and ``eval_env.py`` at commit ``c3af1ac``, one env per process as for a policy whose
``deploy.yml`` has no ``eval_batch``), so a policy sees what RoboDojo's eval gives it:

* The env is RoboDojo's ``EvalEnv`` for the task, built from the same configs
  (``env_cfg/<config>.yml`` and its sim / scene / camera / robot files, the task's
  ``task/RoboDojo/config/<task>.yml``, ``process_randomization`` and
  ``process_config``). Its policy websocket client is replaced by a stub: hiBench
  is the policy side.
* ``reset(seed)`` takes the trial index. Trial ``k`` plays eval layout ``k`` of
  ``Assets/Eval_Layout/RoboDojo/<config>/<seed>/<task>_<k>.json`` (sorted by ``k``),
  shifted past the layouts skipped so far: as in RoboDojo's eval, a layout whose
  scene comes out unstable (``UnStableError``) or invalid is not an episode, and the
  next one is tried. RoboDojo ships spare layouts for this (55 for 50 episodes, 30
  for 25). The env is closed before each new layout and its simulation relaunched,
  as RoboDojo's eval loop does; that also settles the scene (300 + 200 physics
  steps), which are not episode steps.
* One ``send_action`` is one ``take_action``: the arm joints and grippers are
  interpolated to the target over ``1 / (dt * collect_freq)`` physics steps (10 at
  ``dt = 0.004`` s and 25 Hz), then the task's reward checks run. A step is 0.04 s
  of simulated time; ``step_lim`` counts these calls.
* Actions are :attr:`~hirobot.ControlMode.POSITION`: ``joint_target`` holds the 12
  arm joints (left ``joint1-6``, then right) and ``gripper["left"]`` /
  ``gripper["right"]`` the openings. RoboDojo's ``ee_joint_state`` is already
  hiRobot's convention (``[0, 1]``, 0 closed, 1 open; the arms start open), so it is
  passed through. A missing gripper keeps its last commanded value.
* Observations: ``images`` from ``cam_head``, ``cam_left_wrist`` and
  ``cam_right_wrist`` (480x640 RGB). ``joint_pos`` is the 12 arm joints, ``gripper``
  the two openings, ``ee_poses`` the ``link6`` poses in the env frame converted from
  RoboDojo's ``[x, y, z, qw, qx, qy, qz]`` to hiRobot's ``[x, y, z, qx, qy, qz, qw]``,
  ``extra["qpos"]`` the 14-D ``[left 6, left gripper, right 6, right gripper]`` and
  ``extra["detailed_instruction"]`` RoboDojo's long task text. Rendering is slow, so
  it happens only when the policy asks for an observation.
* ``success`` is RoboDojo's verdict at the end of the episode (the task's reward
  reaching 1, before ``step_lim``); ``done`` is RoboDojo's ``end_flag``.
  :meth:`episode_score` is RoboDojo's per-episode score (100 on success, else the
  task's partial-credit score).
* ``hold()`` and ``idle_step()`` send the current arm joints and the last grippers
  (one ``take_action``, so RoboDojo counts it too).

RoboDojo's eval also runs a PhysX log monitor for articulated-object tasks and drops
the episodes it flags; hiBench does not, so such an episode ends in an error instead.
Isaac Sim, Isaac Lab, torch and RoboDojo are imported in :meth:`connect`. RoboDojo
imports its own packages (``env``, ``task``, ``utils``) from the checkout, so the
driver puts the checkout on ``sys.path`` and works from it while connected.
"""

from __future__ import annotations

import atexit
import importlib
import logging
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

logger = logging.getLogger(__name__)

ARMS = ("left", "right")
ARM_JOINTS = tuple(f"{a}_joint{i}" for a in ARMS for i in range(1, 7))
#: Cameras of the ``arx_x5`` config: the head camera and one wrist camera per arm.
CAMERAS = ("cam_head", "cam_left_wrist", "cam_right_wrist")
CAMERA_HW = (480, 640)
#: Physics timestep (``env_cfg/sim/sim_config.yml``) and observation rate (``arx_x5.yml``).
PHYSICS_DT = 0.004
CONTROL_HZ = 25

#: Kit extensions RoboDojo's ``scripts/eval_policy.sh`` enables.
KIT_EXTENSIONS = ("isaacsim.replicator.behavior", "isaacsim.sensors.camera")

MISSING = ("The robodojo benchmark needs RoboDojo, Isaac Sim 5.1 and RoboDojo's Isaac Lab and "
           "cuRobo forks; install hibench[robodojo] in its own environment "
           "(see docs/benchmarks/robodojo.md).")

_APP: Any = None


def robodojo_embodiment() -> Embodiment:
    """Two ARX X5 arms as RoboDojo's eval drives them: 2 x 6 joints, 2 grippers, 3 cameras."""
    h, w = CAMERA_HW
    return Embodiment(
        name="robodojo-dual-x5",
        kind=EmbodimentKind.ARM,
        control_hz=CONTROL_HZ,
        floating_base=False,
        joints=[Joint(name=n) for n in ARM_JOINTS],
        end_effectors=[EndEffector(name=a, has_gripper=True) for a in ARMS],
        cameras=[Camera(name=c, width=w, height=h) for c in CAMERAS],
    )


def wxyz_to_xyzw(pose: Sequence[float]) -> np.ndarray:
    """RoboDojo pose ``[x, y, z, qw, qx, qy, qz]`` -> hiRobot ``[x, y, z, qx, qy, qz, qw]``."""
    p = np.asarray(pose, dtype=np.float64).reshape(-1)
    if p.shape[0] != 7:
        raise ValueError(f"pose must have 7 values, got {p.shape[0]}")
    return np.concatenate([p[:3], p[4:7], p[3:4]])


def resolve_root(root: str | os.PathLike | None) -> Path:
    """The RoboDojo checkout: ``root`` if given, else ``$ROBODOJO_ROOT``."""
    value = root or os.environ.get("ROBODOJO_ROOT")
    if not value:
        raise RuntimeError("set the RoboDojo checkout with -o root=<path> or $ROBODOJO_ROOT")
    path = Path(value).expanduser().resolve()
    if not (path / "task" / "RoboDojo" / "task_registry.py").is_file():
        raise RuntimeError(f"{path} is not a RoboDojo checkout (no task/RoboDojo/task_registry.py)")
    return path


def layout_files(root: Path, config_name: str, seed: int, task_name: str) -> list[Path]:
    """The task's eval layouts, in RoboDojo's order (``SeedManager.init_eval``)."""
    import re

    folder = root / "Assets" / "Eval_Layout" / "RoboDojo" / config_name / str(seed)
    if not folder.is_dir():
        raise RuntimeError(f"no eval layouts at {folder}; download RoboDojo's assets "
                           "(see docs/benchmarks/robodojo.md)")
    pattern = re.compile(rf"{re.escape(task_name)}_\d+\.json")
    files = [p for p in folder.iterdir() if pattern.fullmatch(p.name)]
    return sorted(files, key=lambda p: int(p.stem.rsplit("_", 1)[-1]))


def _app() -> Any:
    """Start the headless Isaac Sim app once per process, as RoboDojo's eval launches it."""
    global _APP
    if _APP is None:
        import argparse

        try:
            from isaaclab.app import AppLauncher
        except ImportError as exc:
            raise ImportError(MISSING) from exc
        from env.camera_manager.capture.render_sync import add_zero_delay_kit_args

        parser = argparse.ArgumentParser()
        AppLauncher.add_app_launcher_args(parser)
        args = parser.parse_args([])
        args.headless = True
        args.enable_cameras = True
        args.kit_args = " ".join(f"--enable {e}" for e in KIT_EXTENSIONS)
        add_zero_delay_kit_args(args)
        _APP = AppLauncher(args).app
        # Closing the app ends the process; leave that to interpreter exit.
        atexit.register(_APP.close)
    return _APP


class _NoPolicyClient:
    """Stands in for RoboDojo's websocket model client: hiBench is the policy side."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        pass

    def call(self, func_name: str | None = None, obs: Any = None, **kwargs: Any) -> Any:
        return None

    def close(self) -> None:
        pass


class RoboDojoRobot(Robot):
    """Drive one RoboDojo task through the Robot interface.

    Args:
        task_name: RoboDojo task (``task/RoboDojo/tasks/<task_name>.py``).
        config_name: Eval config under ``env_cfg/`` (``arx_x5``, the only one shipped).
        seed: Eval-layout set (``Assets/Eval_Layout/RoboDojo/<config>/<seed>``; 0, 1
            or 2), RoboDojo's ``--seed``.
        root: RoboDojo checkout; ``$ROBODOJO_ROOT`` when ``None``.
    """

    simulated = True
    action_modes = (ControlMode.POSITION,)

    def __init__(self, task_name: str, config_name: str = "arx_x5", seed: int = 0,
                 root: str | None = None) -> None:
        self.task_name = task_name
        self.config_name = config_name
        self.seed = int(seed)
        self.root = root
        self.instruction: str = task_name
        self.layout_id: int | None = None
        self._embodiment = robodojo_embodiment()
        self._env: Any = None
        self._root: Path | None = None
        self._old_cwd: str | None = None
        self._layouts: list[Path] = []
        self._skipped = 0  # layouts skipped as unstable or invalid so far
        self._unstable: tuple[type[BaseException], ...] = ()
        self._live = False
        self._physics_steps = 0
        self._grip = {a: 1.0 for a in ARMS}
        self._obs: Observation | None = None
        self._score = 0.0
        self._played = False  # the live scene is an episode (not a skipped layout)
        self.success, self.done, self.reward = False, False, 0.0

    @property
    def embodiment(self) -> Embodiment:
        return self._embodiment

    # ------------------------------------------------------------- lifecycle

    def connect(self) -> None:
        if self._env is not None:
            return
        root = self._enter_root()
        self._layouts = layout_files(root, self.config_name, self.seed, self.task_name)
        if not self._layouts:
            raise RuntimeError(f"no eval layouts for {self.task_name} "
                               f"({self.config_name}, seed {self.seed})")
        self._env = self._create_env()

    def _enter_root(self) -> Path:
        root = resolve_root(self.root)
        for p in (str(root / "XPolicyLab"), str(root)):
            if p not in sys.path:
                sys.path.insert(0, p)
        if self._old_cwd is None:
            self._old_cwd = os.getcwd()
        os.chdir(root)
        self._root = root
        return root

    def _create_env(self) -> Any:
        """RoboDojo's ``EvalEnv`` for the task, configured as ``src/eval_client/main.py`` does."""
        app = _app()
        from omegaconf import OmegaConf

        eval_env = importlib.import_module("src.eval_client.eval_env")
        from env.global_configs import ENV_CONFIG_PATH, ROOT_DIR
        from utils.cluttered_generator import UnStableError
        from utils.load_file import load_yaml
        from utils.pipeline_utils import process_config, process_randomization

        self._unstable = (UnStableError,)
        registry = importlib.import_module("task.RoboDojo.task_registry")
        eval_cfg = load_yaml(os.path.join(ENV_CONFIG_PATH, self.config_name + ".yml"))
        eval_cfg.update(task_name=self.task_name, num_envs=1, device_id=0, eval_batch=False,
                        policy_name="hibench", additional_info="hibench", seed=self.seed,
                        physx_monitor_enabled=False)
        parts = eval_cfg["config"]
        deploy_cfg = {"policy_name": "hibench", "port": 0, "host": "localhost",
                      "protocol": "ws", "policy_server_url": "ws://localhost:0"}
        cfg = OmegaConf.create({
            "sim": load_yaml(os.path.join(ENV_CONFIG_PATH, "sim", parts["sim"] + ".yml")),
            "scene": load_yaml(os.path.join(ENV_CONFIG_PATH, "scene", parts["scene"] + ".yml")),
            "camera": load_yaml(os.path.join(ENV_CONFIG_PATH, "camera", parts["camera"] + ".yml")),
            "robot": load_yaml(os.path.join(ENV_CONFIG_PATH, "robot", parts["robot"] + ".yml")),
            "task_env": load_yaml(registry.task_config_path(
                os.path.join(ROOT_DIR, "task", "RoboDojo", "config"), self.task_name)),
            "eval_cfg": eval_cfg,
            "deploy_cfg": deploy_cfg,
        })
        OmegaConf.update(cfg, "sim.scene.num_envs", 1, force_add=True)
        cfg = process_randomization(cfg)
        cfg, _ = process_config(cfg, task_name=self.task_name)
        OmegaConf.update(cfg, "camera.default_frequency",
                         eval_cfg["observation"].get("collect_freq", 0), force_add=True)
        cfg.sim.seed = [0]
        eval_env.WsModelClient = _NoPolicyClient
        env = eval_env.create_eval_env(cfg, app)
        env._stream_vision = lambda *a, **kw: None  # no episode videos
        step = env.sim_step

        def counted(*a: Any, **kw: Any) -> Any:
            self._physics_steps += 1
            return step(*a, **kw)

        env.sim_step = counted
        return env

    def reset(self, seed: int | None = None) -> None:
        if self._env is None:
            raise RuntimeError("RoboDojoRobot.connect() must be called before reset().")
        trial = 0 if seed is None else int(seed)
        env = self._env
        while True:
            layout = trial + self._skipped
            if layout >= len(self._layouts):
                raise RuntimeError(
                    f"{self.task_name}: trial {trial} needs layout {layout}, but only "
                    f"{len(self._layouts)} exist ({self._skipped} skipped as unstable)")
            self._close_episode()
            self._live, self._played = True, False
            try:
                env.reset(seed=[layout])
            except self._unstable:
                logger.info("%s: layout %d unstable, skipped", self.task_name, layout)
                self._skipped += 1
                continue
            if env.end_flag[0]:  # the layout came out invalid
                logger.info("%s: layout %d invalid, skipped", self.task_name, layout)
                self._skipped += 1
                continue
            break
        self.layout_id = layout
        self._played = True
        # What RoboDojo's run_eval does before handing over to the policy.
        env.run_reward()
        if hasattr(env, "get_score"):
            env.get_score()
        if getattr(env, "interact", False) and hasattr(env, "query_support_arm_traj"):
            env.query_support_arm_traj(env_idx=0)
        self.instruction = str(env.obs_manager.instruction[0])
        self.success, self.done, self.reward = False, False, 0.0
        self._grip = {a: 1.0 for a in ARMS}
        self._physics_steps = 0
        self._obs = None

    def _close_episode(self) -> None:
        if self._live:
            if self._played:  # the env forgets the score on close
                self._score = self._read_score()
            self._live = False
            self._env.close()

    def disconnect(self) -> None:
        if self._env is not None:
            self._close_episode()
            self._env = None
        self._obs = None
        if self._old_cwd is not None:
            os.chdir(self._old_cwd)
            self._old_cwd = None

    def now(self) -> float:
        """Simulated seconds since the reset: physics steps x 0.004 s."""
        return self._physics_steps * PHYSICS_DT

    def episode_score(self) -> float:
        """RoboDojo's score of the episode, 0-100: 100 on success, else the task's partial credit.

        Read from the live env, or from the snapshot taken when the episode was closed.
        """
        return self._read_score() if self._live and self._played else self._score

    def _read_score(self) -> float:
        if self.success:
            return 100.0
        if not hasattr(self._env, "get_score"):
            return 0.0
        return float(self._env.reward_manager.get_score()[0])

    # --------------------------------------------------------------- observe

    def get_observation(self) -> Observation:
        if not self._live:
            raise RuntimeError("RoboDojoRobot.reset() must be called before get_observation().")
        if self._obs is None:
            om = self._env.obs_manager
            om.render_for_capture()
            self._obs = self._convert(om.get_obs(env_idx_list=[0])[0])
        return self._obs

    def _convert(self, raw: dict[str, Any]) -> Observation:
        state = raw["state"]
        vision = raw["vision"]
        joints = {a: np.asarray(state[f"{a}_arm_joint_state"], dtype=np.float64) for a in ARMS}
        grip = {a: float(np.asarray(state[f"{a}_ee_joint_state"]).reshape(-1)[0]) for a in ARMS}
        qpos = np.concatenate([joints["left"], [grip["left"]], joints["right"], [grip["right"]]])
        extra: dict[str, Any] = {"qpos": qpos}
        detailed = (raw.get("extra_info") or {}).get("detailed_instruction")
        if detailed:
            extra["detailed_instruction"] = detailed
        return Observation(
            joint_pos=np.concatenate([joints["left"], joints["right"]]),
            gripper=grip,
            ee_poses={a: wxyz_to_xyzw(state[f"{a}_ee_pose"]) for a in ARMS},
            images={c: np.ascontiguousarray(vision[c]["color"]) for c in CAMERAS},
            instruction=self.instruction,
            extra=extra,
        )

    # --------------------------------------------------------------- command

    def _current_joints(self) -> np.ndarray:
        """The 12 arm joints, read without rendering."""
        rm = self._env.robot_manager
        arms = [r for r in rm.robot_list if r.type == "target"]
        return np.concatenate([np.asarray(rm.get_joint(r, env_idx_list=[0])[0], dtype=np.float64)
                               for r in arms])

    def hold(self) -> None:
        """Command the current arm joints and last grippers (one RoboDojo step)."""
        if not self._live:
            return
        self.send_action(Action(mode=ControlMode.POSITION, joint_target=self._current_joints(),
                                gripper=dict(self._grip)))

    def _idle_step(self) -> None:
        if not self._live:
            return
        self._step(self._current_joints(), dict(self._grip))

    def _send_action(self, action: Action) -> None:
        if not self._live:
            raise RuntimeError("RoboDojoRobot.reset() must be called before send_action().")
        if action.mode != ControlMode.POSITION:
            raise ValueError(f"RoboDojo takes POSITION actions, got {action.mode}")
        if action.joint_target is None:
            raise ValueError("RoboDojo action needs joint_target (12 arm joints)")
        target = np.asarray(action.joint_target, dtype=np.float64).reshape(-1)
        if target.shape[0] != len(ARM_JOINTS):
            raise ValueError(f"joint_target has {target.shape[0]} values, expected "
                             f"{len(ARM_JOINTS)} (left 6 then right 6 arm joints)")
        grip = {a: float(action.gripper.get(a, self._grip[a])) for a in ARMS}
        self._step(target, grip)

    def _step(self, target: np.ndarray, grip: dict[str, float]) -> None:
        self._grip = grip
        self._env.take_action({
            "left_arm_joint_state": target[:6].tolist(),
            "left_ee_joint_state": [grip["left"]],
            "right_arm_joint_state": target[6:].tolist(),
            "right_ee_joint_state": [grip["right"]],
        })
        self._obs = None
        env = self._env
        self.done = bool(env.end_flag[0])
        self.success = self.done and bool(env.success[0])
        self.reward = 1.0 if self.success else 0.0

    def set_gains(self, kp, kd) -> None:
        pass
