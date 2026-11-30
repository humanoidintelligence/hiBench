"""SIMPLE simulator driver: one G1 whole-body Teleop task (SONIC WBC) as a hiRobot robot.

Reproduces the environment side of SIMPLE's ``eval-decoupled-wbc`` client
(``src/simple/cli/eval_decoupled_wbc.py`` at 5d6c6a8) with its LeRobot eval data:

* ``reset(seed)`` treats ``seed`` as the episode index in the eval data of one
  DR level (``USC-PSI-Lab/SIMPLE-eval``, ``<task>/<level>/meta/episodes.jsonl``).
  The episode's ``environment_config`` is passed to ``env.reset(options=
  {"state_dict": ...})``, which rebuilds that exact scene. Then the WBC is reset
  and the robot stabilises: up to 300 control steps of the WBC driving the upper
  body to its default pose, until ``robot.stabilized`` (base velocity below
  1e-3 after 100 checks). These steps are not episode steps; their count is
  the ``stabilize_steps`` metric.
* Control is 50 Hz (4 MuJoCo steps of 5 ms). Each step feeds one goal to
  SIMPLE's decoupled WBC (SONIC lower body, interpolating upper body), as SIMPLE's
  Psi0 agent does, and applies the resulting joint targets.
* Time: the WBC is given simulated time (``ticks * 0.02 s``) in ``reset``,
  ``set_goal`` and ``get_action``. Upstream passes ``time.monotonic()`` and
  sleeps to keep real-time pace; with sim time the interpolation sees exactly
  one control period per step, whatever the wall clock does. Nothing sleeps.
* Rendering (``isaac_render``): ``"on-query"`` (default, as SIMPLE's
  ``launch_psi0_eval_pair.sh``) steps MuJoCo only and syncs and renders Isaac
  when :meth:`get_observation` is called, so steps whose observation nobody
  reads cost no Isaac render. ``"always"`` renders Isaac on every step.
  ``sim_mode="mujoco"`` renders with MuJoCo only (not the published setup).
* Success is SIMPLE's ``terminated`` (``task.check_success``: reward >= the
  task's threshold), latched in :attr:`success`. ``success_criteria`` overrides
  the threshold the way the upstream ``--success-criteria`` flag does.

Observation: ``joint_pos`` = SIMPLE's ``joint_qpos`` (43, :data:`ALL_JOINTS`
order), base pose and velocities from the free joint, ``images`` = the head
stereo pair (``head_stereo_left`` / ``_right``, 640x360 RGB),
``instruction`` = the episode's filled-in instruction. ``extra["base_height_command"]``
is the last commanded base height (Psi0 feeds it back as state).

Actions: see :mod:`hibench.benchmarks.simple.actions`. A plain ``POSITION``
action over all 43 joints is also accepted, as "hold this pose standing": the
31 upper-body values become the upper target and the base stands still
(zero velocity, current heading, last base height). The built-in ``idle``
policy sends that.

SIMPLE, Isaac Sim and torch are imported in :meth:`connect`; run from SIMPLE's
own environment (its ``.venv`` from ``uv sync``). Isaac Sim starts once per
process and closing it ends the process, so :meth:`disconnect` leaves that to
interpreter exit; run one task per process (``--tasks N``).
"""

from __future__ import annotations

import atexit
import json
import math
import os
from pathlib import Path
from typing import Any

import numpy as np
from hirobot import (
    Action,
    Camera,
    ControlMode,
    Embodiment,
    EmbodimentKind,
    Joint,
    Observation,
    Robot,
    register_body,
)

from hibench.benchmarks.simple.actions import ALL_JOINTS, STAND_HEIGHT, UPPER_JOINTS, wbc_command

CONTROL_HZ = 50
CONTROL_DT = 1.0 / CONTROL_HZ
#: Upstream's stabilisation cap (control steps).
MAX_STABILIZE_STEPS = 300
#: The eval data's Hugging Face dataset repo.
EVAL_REPO = "USC-PSI-Lab/SIMPLE-eval"
ISAAC_RENDER_MODES = ("on-query", "always")
SIM_MODES = ("mujoco_isaac", "mujoco")
CAMERAS = ("head_stereo_left", "head_stereo_right")

_N_UPPER = len(UPPER_JOINTS)
_UPPER_START = len(ALL_JOINTS) - _N_UPPER  # joint_pos index of the first upper joint
_isaac_used = False  # Isaac Sim was started (and closed) in this process


def simple_embodiment() -> Embodiment:
    """The Unitree G1 with Dex3 hands in SIMPLE: 43 joints, head stereo camera, 50 Hz."""
    return Embodiment(
        name="simple-g1-sonic",
        kind=EmbodimentKind.HUMANOID,
        control_hz=CONTROL_HZ,
        floating_base=True,
        joints=[Joint(name=n) for n in ALL_JOINTS],
        cameras=[Camera(name=c, width=640, height=360) for c in CAMERAS],
    )


def yaw_of(quat_wxyz: Any) -> float:
    """Heading (rad) of a ``[w, x, y, z]`` quaternion, as the SONIC WBC computes it."""
    w, x, y, z = (float(v) for v in quat_wxyz)
    return math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))


def default_data_dir() -> Path:
    """``<SIMPLE checkout>/data/SIMPLE-eval``, where SIMPLE's own scripts put the eval data."""
    from simple.utils import get_data_dir

    return Path(get_data_dir()) / "SIMPLE-eval"


def load_episode_configs(meta_dir: Path) -> dict[int, dict]:
    """``episode_index -> environment_config`` from a LeRobot ``meta/episodes.jsonl``.

    Applies the scene-uid fix SIMPLE's ``get_episode_lerobot`` applies.
    """
    configs = {}
    with open(meta_dir / "episodes.jsonl") as f:
        for line in f:
            if not line.strip():
                continue
            row = json.loads(line)
            conf = json.loads(row["environment_config"])
            scene = conf["dr_state_dict"]["scene"]
            scene["uid"] = scene["uid"].replace("102344280", "scene3")
            configs[int(row["episode_index"])] = conf
    return configs


class SonicWbc:
    """SIMPLE's decoupled WBC pipeline (as its Psi0 agent drives it), on simulated time.

    Wraps a ``SonicDecoupledWbcAgent`` for its policy, robot model and
    observation conversion; the goal building is the agent's, with ``t`` in
    place of ``time.monotonic()``.
    """

    def __init__(self, agent: Any) -> None:
        self.agent = agent
        model = agent._dwbc_robot_model
        indices = set(model.get_joint_group_indices("upper_body"))
        self.upper_names = [n for n, i in model.joint_to_dof_index.items() if i in indices]
        if sorted(self.upper_names) != sorted(UPPER_JOINTS):
            raise RuntimeError(f"SIMPLE's WBC upper body is {self.upper_names}, "
                               f"expected the joints of UPPER_JOINTS")
        self._order = [UPPER_JOINTS.index(n) for n in self.upper_names]
        self.control_freq = agent._control_frequency
        self.default_upper = self.to_hibench(model.get_initial_upper_body_pose())

    def to_hibench(self, upper_wbc: Any) -> np.ndarray:
        """WBC upper-body order -> :data:`UPPER_JOINTS` order."""
        out = np.empty(_N_UPPER)
        out[self._order] = np.asarray(upper_wbc, dtype=float)
        return out

    def reset(self, t: float) -> None:
        a = self.agent
        a._action_queue.clear()
        a._cached_target_q = a._cached_left_hand_q = a._cached_right_hand_q = None
        a._wbc_policy.reset(init_time=t)
        a._wbc_policy.lower_body_policy.use_policy_action = True  # upstream: engage at once

    def start_episode(self) -> None:
        """What upstream does between stabilisation and the first policy step."""
        import torch

        self.agent._wbc_policy.lower_body_policy.gait_indices = torch.zeros(
            (1), dtype=torch.float32)

    def command(self, t: float, upper: np.ndarray, nav: np.ndarray, height: float,
                ramp_s: float | None = None) -> Any:
        """One control step's ``ActionCmd`` for ``upper`` (UPPER_JOINTS order) at time ``t``."""
        from simple.core.action import ActionCmd

        a = self.agent
        policy, model = a._wbc_policy, a._dwbc_robot_model
        policy.set_observation(a._build_wbc_observation(a.robot.prepare_obs()))
        period = 1.0 / self.control_freq
        policy.set_goal({
            "target_upper_body_pose": np.asarray(upper, dtype=np.float32)[self._order],
            "navigate_cmd": np.asarray(nav, dtype=float),
            "base_height_command": np.array([height], dtype=float),
            "target_time": t + (period if ramp_s is None else ramp_s),
            "interpolation_garbage_collection_time": t - 2 * period,
            "timestamp": t,
        })
        # set_goal stamps its teleop timeout with time.monotonic(); keep it on sim time.
        policy.last_goal_time = t
        q = policy.get_action(time=t)["q"]
        a._cached_target_q = model.get_body_actuated_joints(q)
        a._cached_left_hand_q = model.get_hand_actuated_joints(q, side="left")
        a._cached_right_hand_q = model.get_hand_actuated_joints(q, side="right")
        return ActionCmd("decoupled_wbc", target_q=a._cached_target_q,
                         left_hand_q=a._cached_left_hand_q,
                         right_hand_q=a._cached_right_hand_q)


@register_body("simple")
class SimpleRobot(Robot):
    """Drive one SIMPLE G1 Teleop task through the Robot interface.

    Args:
        env_id: SIMPLE env id without the ``simple/`` prefix.
        level: DR level of the eval data (``dr-level-0`` ... ``dr-level-hard``).
        data_dir: Root of the eval data (``<task>/<level>/meta``); default
            :func:`default_data_dir`. Missing metadata is downloaded from
            :data:`EVAL_REPO` (a few hundred KB; no videos).
        success_criteria: Reward threshold for success; ``None`` keeps the task's.
        isaac_render: ``"on-query"`` or ``"always"`` (see the module docstring).
        sim_mode: ``"mujoco_isaac"`` (published) or ``"mujoco"``.
    """

    simulated = True
    action_modes = (ControlMode.POSITION, ControlMode.BASE_VELOCITY)
    accepts_parts = True

    def __init__(
        self,
        env_id: str = "G1WholebodyXMovePickTeleop-v0",
        level: str = "dr-level-0",
        data_dir: str | os.PathLike | None = None,
        success_criteria: float | None = None,
        isaac_render: str = "on-query",
        sim_mode: str = "mujoco_isaac",
        embodiment: Embodiment | None = None,
    ) -> None:
        if isaac_render not in ISAAC_RENDER_MODES:
            raise ValueError(f"isaac_render must be one of {ISAAC_RENDER_MODES}, "
                             f"got {isaac_render!r}")
        if sim_mode not in SIM_MODES:
            raise ValueError(f"sim_mode must be one of {SIM_MODES}, got {sim_mode!r}")
        self.env_id = env_id
        self.level = level
        self.data_dir = Path(data_dir) if data_dir else None
        self.success_criteria = success_criteria
        self.isaac_render = isaac_render
        self.sim_mode = sim_mode
        self._embodiment = embodiment or simple_embodiment()
        self.instruction = ""
        self._env: Any = None  # the gym env (closed on disconnect)
        self._raw: Any = None  # its unwrapped SonicLocoManipEnv
        self._wbc: SonicWbc | None = None
        self._configs: dict[int, dict] = {}
        self._obs: dict[str, Any] | None = None
        self._stale = False  # Isaac has not rendered the current state (on-query)
        self._ticks = 0
        self._last: tuple[np.ndarray, np.ndarray, float] | None = None  # upper, nav, height
        self.stabilize_steps = 0
        self.reward = 0.0
        self.success = False
        self.done = False

    @property
    def embodiment(self) -> Embodiment:
        return self._embodiment

    def now(self) -> float:
        """Simulated seconds since the last reset (stabilisation included): ticks / 50 Hz."""
        return self._ticks * CONTROL_DT

    # ------------------------------------------------------------ lifecycle

    def _meta_dir(self) -> Path:
        root = self.data_dir or default_data_dir()
        meta = root / self.env_id / self.level / "meta"
        if not (meta / "episodes.jsonl").exists():
            from huggingface_hub import snapshot_download

            snapshot_download(EVAL_REPO, repo_type="dataset", local_dir=str(root),
                              allow_patterns=[f"{self.env_id}/{self.level}/meta/*"])
        return meta

    def _create_env(self) -> tuple[Any, SonicWbc]:
        """Build the gym env and the WBC; tests replace this."""
        global _isaac_used
        if "isaac" in self.sim_mode:
            if _isaac_used:
                raise RuntimeError("Isaac Sim was already started and closed in this "
                                   "process; run one SIMPLE task per process (--tasks N)")
            _isaac_used = True
        os.environ.setdefault("MUJOCO_GL", "egl")
        os.environ.setdefault("OMNI_KIT_ACCEPT_EULA", "YES")
        try:
            import gymnasium as gym
            import simple.envs  # noqa: F401  (registers the simple/* envs)
            from gear_sonic.utils.mujoco_sim.configs import SimLoopConfig
            from simple.agents.sonic_decoupled_wbc_agent import SonicDecoupledWbcAgent
        except ImportError as exc:
            raise ImportError(
                "The simple benchmark needs SIMPLE (Isaac Sim 4.5, MuJoCo, torch); it has "
                "no extra: run hibench from SIMPLE's own uv environment "
                "(see docs/benchmarks/simple.md).") from exc
        sonic_config = SimLoopConfig().load_wbc_yaml()
        sonic_config["ENV_NAME"] = "simple"
        env = gym.make(f"simple/{self.env_id}", sim_mode=self.sim_mode,
                       render_hz=CONTROL_HZ, headless=True, sonic_config=sonic_config)
        raw = env.unwrapped
        agent = SonicDecoupledWbcAgent(raw.task.robot, sonic_config=sonic_config)
        return env, SonicWbc(agent)

    def _load_configs(self) -> dict[int, dict]:
        """The level's ``episode_index -> environment_config``; tests replace this."""
        return load_episode_configs(self._meta_dir())

    def connect(self) -> None:
        if self._env is not None:
            return
        self._configs = self._load_configs()
        self._env, self._wbc = self._create_env()
        self._raw = self._env.unwrapped
        if self._raw.isaac is not None and self.isaac_render == "on-query":
            self._raw.sync_isaac_every_substep = False  # as upstream on-query
        task = self._raw.task
        if self.success_criteria is not None:  # as upstream --success-criteria
            task.success_criteria = float(self.success_criteria)
            task.metadata["success_criteria"] = float(self.success_criteria)

    @property
    def _on_query(self) -> bool:
        return self.isaac_render == "on-query" and self._raw.isaac is not None

    def reset(self, seed: int | None = None) -> None:
        """Start eval episode ``seed`` of the level, then stabilise (not episode steps)."""
        if self._env is None:
            raise RuntimeError("SimpleRobot.connect() must be called before reset().")
        index = 0 if seed is None else int(seed)
        if index not in self._configs:
            raise ValueError(f"{self.env_id}/{self.level} has eval episodes "
                             f"{sorted(self._configs)}, not {index}")
        raw, wbc = self._raw, self._wbc
        raw.render_isaac = True
        obs, _ = raw.reset(options={"state_dict": self._configs[index]})
        self.instruction = str(raw.task.instruction)
        self._ticks = 0
        self.reward, self.success, self.done = 0.0, False, False
        wbc.reset(t=0.0)

        # Upstream stabilisation: the WBC ramps the upper body to its default
        # pose (2 s on the first step) with a zero walking command.
        raw.render_isaac = not self._on_query
        robot = raw.task.robot
        steps = 0
        nav = np.zeros(4)  # DEFAULT_NAV_CMD
        while not robot.stabilized and steps < MAX_STABILIZE_STEPS:
            cmd = wbc.command(self.now(), wbc.default_upper, nav, STAND_HEIGHT,
                              ramp_s=2.0 if steps == 0 else None)
            obs, *_ = raw.step(cmd)
            self._ticks += 1
            steps += 1
        self.stabilize_steps = steps
        if self._on_query:
            raw.render_isaac = True
            obs = raw.refresh_obs()
            raw.render_isaac = False
        self._obs, self._stale = obs, False
        wbc.start_episode()
        self._last = (wbc.default_upper.copy(), self._stand_nav(), STAND_HEIGHT)

    # --------------------------------------------------------------- observe

    def _base_state(self) -> dict[str, np.ndarray]:
        return self._raw.task.robot.prepare_obs()

    def get_observation(self) -> Observation:
        if self._obs is None:
            raise RuntimeError("SimpleRobot.reset() must be called before get_observation().")
        if self._stale:
            raw = self._raw
            raw.render_isaac = True
            self._obs = raw.refresh_obs()
            raw.render_isaac = False
            self._stale = False
        obs = self._obs
        base = self._base_state()
        pose = np.asarray(base["floating_base_pose"], dtype=np.float64)
        vel = np.asarray(base["floating_base_vel"], dtype=np.float64)
        joint_pos = np.asarray(obs["joint_qpos"], dtype=np.float32)
        if joint_pos.shape != (len(ALL_JOINTS),):
            raise RuntimeError(f"SIMPLE joint_qpos has shape {joint_pos.shape}, "
                               f"expected ({len(ALL_JOINTS)},)")
        return Observation(
            joint_pos=joint_pos,
            base_position=pose[:3].astype(np.float32),
            base_orientation=pose[[4, 5, 6, 3]].astype(np.float32),  # wxyz -> xyzw
            base_linear_velocity=vel[:3].astype(np.float32),
            base_angular_velocity=vel[3:6].astype(np.float32),
            images={k: np.asarray(obs[k]) for k in CAMERAS if k in obs},
            instruction=self.instruction,
            extra={"base_height_command": float(self._last[2]) if self._last else STAND_HEIGHT},
        )

    # --------------------------------------------------------------- command

    def _stand_nav(self) -> np.ndarray:
        """Stand still facing the current heading: ``[0, 0, 0, yaw]``."""
        return np.array([0.0, 0.0, 0.0, yaw_of(self._base_state()["floating_base_pose"][3:7])])

    def hold(self) -> None:
        """Make the next idle steps stand still at the current heading; steps nothing."""
        if self._last is not None:
            upper, _, height = self._last
            self._last = (upper, self._stand_nav(), height)

    def _send_action(self, action: Action) -> None:
        """Step the sim one control period (50 Hz) under a WBC command."""
        if self._obs is None:
            raise RuntimeError("SimpleRobot.reset() must be called before send_action().")
        if not action.parts and action.mode == ControlMode.POSITION:
            q = None if action.joint_target is None else np.asarray(action.joint_target, float)
            if q is None or q.shape != (len(ALL_JOINTS),) or action.joint_names is not None:
                raise ValueError(f"a plain POSITION action must give all {len(ALL_JOINTS)} "
                                 f"joints (ALL_JOINTS order); use parts for walking")
            command = (q[_UPPER_START:], self._stand_nav(), self._last[2])
        else:
            upper, nav, height = wbc_command(action)
            command = (upper, nav, height)
        self._step(*command)

    def _idle_step(self) -> None:
        """One control period under the last command (after :meth:`hold`: standing)."""
        if self._obs is not None and self._last is not None:
            self._step(*self._last)

    def _step(self, upper: np.ndarray, nav: np.ndarray, height: float) -> None:
        raw = self._raw
        if self._on_query:
            raw.render_isaac = False
        cmd = self._wbc.command(self.now(), upper, nav, height)
        obs, reward, terminated, _, _ = raw.step(cmd)
        self._ticks += 1
        self._last = (np.asarray(upper, float), np.asarray(nav, float), float(height))
        self._obs, self._stale = obs, self._on_query
        self.reward = float(reward)
        self.done = bool(terminated)
        self.success = self.success or self.done

    def disconnect(self) -> None:
        if self._env is not None:
            if self._raw.isaac is not None:
                # SIMPLE's env.close() closes the SimulationApp, which ends the
                # process there and then: the runner would never record this
                # episode or write the summary. Close it at interpreter exit
                # instead (the exit code is kept; atexit handlers registered
                # before this one are skipped).
                atexit.register(self._env.close)
            else:
                self._env.close()
            self._env = self._raw = self._wbc = None
        self._obs = None
