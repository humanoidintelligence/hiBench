"""VLN-CE simulator driver: one episode in habitat-sim 0.1.7 as a hiRobot robot.

Reproduces the environment side of VLN-CE's discrete-action task
(``jacobkrantz/VLN-CE@729d141``, ``habitat_extensions/config/vlnce_task.yaml`` and
``rxr_vlnce_english_task.yaml``, on habitat-lab ``v0.1.7``) with habitat-sim
alone; habitat-lab is not imported.

The agent is habitat's cylinder: ``MOVE_FORWARD`` 0.25 m and ``TURN_LEFT`` /
``TURN_RIGHT`` (15 degrees in R2R, 30 in RxR) are instantaneous, with no
dynamics. It stands for the navigation decision layer above a humanoid's
walking controller, not for locomotion. hiRobot has no mobile-base
``EmbodimentKind``, so the embodiment keeps the default (``humanoid``) with no
joints and a floating base.

Commands, both executed synchronously (the simulator has finished when the
call returns):

* onboard skills (``run_robot_skill``): ``move_forward`` / ``turn_left`` /
  ``turn_right`` with ``steps`` (one simulator step each), ``look_up`` /
  ``look_down`` (RxR's official profile only) and ``stop``;
* ``send_action`` with :attr:`~hirobot.ControlMode.BASE_VELOCITY`, one
  simulator step per action (``control_hz = 1``): ``base_velocity`` must be
  exactly ``[0.25, 0, 0]`` (forward), ``[0, 0, +turn]`` (left), ``[0, 0, -turn]``
  (right), ``turn`` in radians, or ``[0, 0, 0]``, which is **STOP**: VLN-CE has no
  wait action, so zero velocity means "I have arrived". Anything else raises
  ``ValueError``; quantising a continuous command is the model's business.
  Actions in other modes (the ``idle`` policy's empty ``POSITION``) do nothing.

``hold()`` and ``idle_step()`` do nothing: hold must not turn into STOP, and
time does not pass by itself in a discrete world.

STOP ends the episode (``done``); success is judged once, there, by the
official rule (geodesic distance to the goal below 3 m). The driver also caps
the episode at ``max_steps`` simulator steps (VLN-CE's ``MAX_EPISODE_STEPS =
500``, STOP included), because skills can take many steps per call and do not
pass the evaluator's step count. An episode cut off there has not stopped and
fails.

Observations: ``images["rgb"]`` (uint8 HxWx3), ``depth["rgb"]`` (float32 metres,
clipped to the sensor range; habitat-lab's ``[0, 1]`` normalisation is the
model's business) and ``instruction``. In R2R the depth image is 256x256 while
RGB is 224x224 (the official config); both come from the same viewpoint and
field of view. No GPS, compass or pose, as in the official task; ``pose_obs``
adds ``base_position`` and ``base_orientation`` (``[x, y, z, w]``), which makes
results incomparable with the leaderboards.

``reset(seed)`` places the agent at the episode's start position and rotation;
the episode is fixed, so ``seed`` changes nothing (it only seeds the simulator).

habitat-sim is imported in :meth:`VlnCeRobot.connect`. Building a scene takes
seconds, so one simulator is cached per process and reused while the scene,
settings and thread stay the same.
"""

from __future__ import annotations

import atexit
import json
import math
import threading
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from typing import Any, Callable

import numpy as np
from hirobot import (
    Action,
    Camera,
    ControlMode,
    Embodiment,
    Observation,
    Robot,
    RobotSkillError,
    RobotSkillSpec,
)

from hibench.benchmarks.vln_ce.measures import SUCCESS_DISTANCE, EpisodeMeasures

#: VLN-CE ``ENVIRONMENT.MAX_EPISODE_STEPS`` (``vlnce_task.yaml:2``).
MAX_EPISODE_STEPS = 500

#: Tolerance on ``base_velocity`` components when matching a discrete action.
VELOCITY_TOL = 1e-6


@dataclass(frozen=True)
class SimSettings:
    """Agent, sensors and action space of one VLN-CE task config."""

    rgb_size: tuple[int, int] = (224, 224)  # (width, height)
    rgb_hfov: float = 90.0
    depth_size: tuple[int, int] = (256, 256)
    depth_hfov: float = 90.0
    min_depth: float = 0.0
    max_depth: float = 10.0
    sensor_height: float = 1.25
    agent_height: float = 1.5
    agent_radius: float = 0.1
    allow_sliding: bool = True
    forward_step: float = 0.25
    turn_angle: float = 15.0
    tilt_angle: float | None = None  # degrees; None: no look_up / look_down
    gpu_device_id: int = 0

    def key(self) -> str:
        return json.dumps(asdict(self), sort_keys=True)


#: Official VLN-CE task configs and the NaVILA / StarVLA evaluation config.
PROFILES: dict[tuple[str, str], SimSettings] = {
    # habitat_extensions/config/vlnce_task.yaml; sensor height, agent size and
    # depth range from habitat-lab v0.1.7 habitat/config/default.py.
    ("r2r", "official"): SimSettings(),
    # habitat_extensions/config/rxr_vlnce_english_task.yaml
    ("rxr", "official"): SimSettings(
        rgb_size=(640, 480), rgb_hfov=79.0, depth_size=(640, 480), depth_hfov=79.0,
        min_depth=0.5, max_depth=5.0, sensor_height=0.88, agent_height=0.88,
        agent_radius=0.18, allow_sliding=False, turn_angle=30.0, tilt_angle=30.0),
    # NaVILA evaluation/habitat_extensions/config/{vlnce,rxr_vlnce_english}_task.yaml
    # (StarVLA-VLN-CE-Evaluation has the same): RGB 512x512, 15 degree turns, no tilt.
    ("r2r", "navila"): SimSettings(rgb_size=(512, 512)),
    ("rxr", "navila"): SimSettings(rgb_size=(512, 512)),
}


@dataclass
class VlnEpisode:
    """One VLN-CE episode, as read from the dataset file."""

    episode_id: str
    scene_id: str  # path relative to the scenes directory
    start_position: list[float]
    start_rotation: list[float]  # [x, y, z, w]
    instruction: str
    goals: list[list[float]] | None = None  # None on the test split
    gt_locations: list[list[float]] | None = None
    instruction_id: str | None = None
    language: str | None = None


# ----------------------------------------------------------------- geometry


def heading_from_quat(rotation: Sequence[float]) -> float:
    """VLN-CE's heading of an ``[x, y, z, w]`` agent rotation (``environments.py``).

    The forward axis ``-z`` rotated by the inverse rotation, then
    ``atan2(v_x, -v_z)``: the yaw about ``+y``, counter-clockwise from above.
    """
    x, y, z, w = (float(c) for c in rotation)
    # R(q); its transpose rotates by the inverse quaternion.
    r = np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ])
    v = r.T @ np.array([0.0, 0.0, -1.0])
    return float(math.atan2(v[0], -v[2]))


# ------------------------------------------------------------ habitat world


class HabitatWorld:
    """The few habitat-sim calls the driver makes, on one scene.

    Tests use a fake with the same methods instead.
    """

    def __init__(self, scene: str, settings: SimSettings) -> None:
        try:
            import habitat_sim
        except ImportError as exc:
            raise ImportError(
                "The vln_ce benchmark needs habitat-sim 0.1.7 (built from source); install "
                "hibench[vln_ce] in its own environment (see docs/benchmarks/vln_ce.md)."
            ) from exc

        self._hs = habitat_sim
        self.scene = scene
        self.settings = settings
        s = settings
        sim_cfg = habitat_sim.SimulatorConfiguration()
        sim_cfg.scene_id = scene
        sim_cfg.allow_sliding = s.allow_sliding
        sim_cfg.gpu_device_id = s.gpu_device_id
        sim_cfg.enable_physics = False

        def sensor(uuid: str, kind: Any, size: tuple[int, int], hfov: float) -> Any:
            spec = habitat_sim.SensorSpec()
            spec.uuid = uuid
            spec.sensor_type = kind
            spec.resolution = [size[1], size[0]]
            spec.position = [0.0, s.sensor_height, 0.0]
            spec.parameters["hfov"] = str(hfov)
            return spec

        agent_cfg = habitat_sim.AgentConfiguration()
        agent_cfg.height = s.agent_height
        agent_cfg.radius = s.agent_radius
        agent_cfg.sensor_specifications = [
            sensor("rgb", habitat_sim.SensorType.COLOR, s.rgb_size, s.rgb_hfov),
            sensor("depth", habitat_sim.SensorType.DEPTH, s.depth_size, s.depth_hfov),
        ]
        act = habitat_sim.ActionSpec
        amt = habitat_sim.ActuationSpec
        space = {
            "move_forward": act("move_forward", amt(amount=s.forward_step)),
            "turn_left": act("turn_left", amt(amount=s.turn_angle)),
            "turn_right": act("turn_right", amt(amount=s.turn_angle)),
        }
        if s.tilt_angle is not None:
            space["look_up"] = act("look_up", amt(amount=s.tilt_angle))
            space["look_down"] = act("look_down", amt(amount=s.tilt_angle))
        agent_cfg.action_space = space
        self.sim = habitat_sim.Simulator(habitat_sim.Configuration(sim_cfg, [agent_cfg]))

    def seed(self, seed: int) -> None:
        self.sim.seed(int(seed))

    def set_state(self, position: Sequence[float], rotation: Sequence[float]) -> None:
        from habitat_sim.utils.common import quat_from_coeffs

        state = self._hs.AgentState()
        state.position = np.asarray(position, dtype=np.float32)
        state.rotation = quat_from_coeffs(np.asarray(rotation, dtype=np.float64))
        # reset_sensors: a look_up / look_down tilt from the last episode is undone.
        self.sim.get_agent(0).set_state(state, reset_sensors=True)

    def state(self) -> tuple[np.ndarray, np.ndarray]:
        """Agent position and ``[x, y, z, w]`` rotation."""
        from habitat_sim.utils.common import quat_to_coeffs

        st = self.sim.get_agent(0).get_state()
        return np.asarray(st.position, dtype=float), np.asarray(quat_to_coeffs(st.rotation))

    def step(self, action: str) -> dict[str, np.ndarray]:
        return self.sim.step(action)

    def observe(self) -> dict[str, np.ndarray]:
        return self.sim.get_sensor_observations()

    def geodesic(self, position: Sequence[float], goals: Sequence[Sequence[float]]) -> float:
        """habitat-lab ``HabitatSim.geodesic_distance`` to the nearest goal."""
        path = self._hs.MultiGoalShortestPath()
        path.requested_start = np.asarray(position, dtype=np.float32)
        path.requested_ends = np.asarray(goals, dtype=np.float32)
        self.sim.pathfinder.find_path(path)
        return float(path.geodesic_distance)

    def close(self) -> None:
        self.sim.close()


_cache: dict[str, Any] = {"key": None, "world": None}
_cache_lock = threading.Lock()


def cached_world(scene: str, settings: SimSettings) -> HabitatWorld:
    """The process's one simulator, rebuilt when scene, settings or thread change.

    Only one is kept, to bound GPU memory; a scene change closes the old one.
    """
    key = (scene, settings.key(), threading.get_ident())
    with _cache_lock:
        if _cache["key"] == key:
            return _cache["world"]
        close_cached_world()
        world = HabitatWorld(scene, settings)
        _cache["key"], _cache["world"] = key, world
        return world


def close_cached_world() -> None:
    """Close the cached simulator, if any (also run at interpreter exit)."""
    world, _cache["world"], _cache["key"] = _cache["world"], None, None
    if world is not None:
        world.close()


atexit.register(close_cached_world)


# -------------------------------------------------------------------- driver

class VlnCeRobot(Robot):
    """Drive one VLN-CE episode through the Robot interface.

    Args:
        episode: The episode to run.
        scene_path: Path of the episode's scene file (``.glb``).
        settings: Agent, sensors and action space (:data:`PROFILES`).
        max_steps: Simulator steps before the episode is cut off (STOP included).
        pose_obs: Add the agent pose to observations (not in the official task).
        success_distance: Success radius in metres.
        world_factory: ``(scene_path, settings) -> world``; tests pass a fake.
            Defaults to the process-wide cached habitat-sim world.
    """

    simulated = True
    action_modes = (ControlMode.BASE_VELOCITY,)

    def __init__(
        self,
        episode: VlnEpisode,
        scene_path: str,
        settings: SimSettings | None = None,
        max_steps: int = MAX_EPISODE_STEPS,
        pose_obs: bool = False,
        success_distance: float = SUCCESS_DISTANCE,
        world_factory: Callable[[str, SimSettings], Any] | None = None,
    ) -> None:
        self.vln_episode = episode
        self.scene_path = scene_path
        self.settings = settings or PROFILES[("r2r", "official")]
        self.max_steps = int(max_steps)
        self.pose_obs = bool(pose_obs)
        self.success_distance = float(success_distance)
        self.instruction = episode.instruction
        self._world_factory = world_factory or cached_world
        self._world: Any = None
        self._obs: dict[str, np.ndarray] | None = None
        self.measures: EpisodeMeasures | None = None
        #: Per simulator state (the start included): ``position``, ``heading``, ``stop``,
        #: VLN-CE's R2R inference format (``vlnce_baselines/common/environments.py``).
        self.trajectory: list[dict[str, Any]] = []
        self.sim_steps = 0
        self.reward, self.success, self.done = 0.0, False, False
        w, h = self.settings.rgb_size
        self._embodiment = Embodiment(
            name="vln-ce-agent",
            control_hz=1,
            joints=[],
            floating_base=True,
            cameras=[Camera(name="rgb", width=w, height=h, depth=True)],
        )

    @property
    def embodiment(self) -> Embodiment:
        return self._embodiment

    def now(self) -> float:
        """Simulated time: one second per simulator step (``control_hz = 1``)."""
        return float(self.sim_steps)

    # ------------------------------------------------------------ lifecycle

    def connect(self) -> None:
        if self._world is None:
            self._world = self._world_factory(self.scene_path, self.settings)

    def disconnect(self) -> None:
        # The cached simulator outlives the episode (the next one may share the
        # scene); it is closed on a scene change or at exit.
        self._world = None
        self._obs = None

    def reset(self, seed: int | None = None) -> None:
        """Put the agent at the episode's start; ``seed`` only seeds the simulator."""
        if self._world is None:
            raise RuntimeError("VlnCeRobot.connect() must be called before reset().")
        ep = self.vln_episode
        self._world.seed(0 if seed is None else int(seed))
        self._world.set_state(ep.start_position, ep.start_rotation)
        self._obs = self._world.observe()
        geodesic = None
        if ep.goals:
            goals = ep.goals
            world = self._world

            def geodesic(p: np.ndarray) -> float:
                return world.geodesic(p, goals)

        self.measures = EpisodeMeasures(geodesic, ep.gt_locations, self.success_distance)
        position, rotation = self._world.state()
        self.measures.reset(position)
        self.trajectory = [self._info(position, rotation, False)]
        self.sim_steps = 0
        self.reward, self.success, self.done = 0.0, False, False

    @staticmethod
    def _info(position: np.ndarray, rotation: np.ndarray, stop: bool) -> dict[str, Any]:
        return {"position": [float(c) for c in position],
                "heading": heading_from_quat(rotation), "stop": bool(stop)}

    # ----------------------------------------------------------- observing

    def get_observation(self) -> Observation:
        if self._obs is None:
            raise RuntimeError("VlnCeRobot.reset() must be called before get_observation().")
        s = self.settings
        rgb = np.ascontiguousarray(np.asarray(self._obs["rgb"])[..., :3], dtype=np.uint8)
        depth = np.asarray(self._obs["depth"], dtype=np.float32)
        if depth.ndim == 3:
            depth = depth[..., 0]
        depth = np.clip(depth, s.min_depth, s.max_depth)
        obs = Observation(
            images={"rgb": rgb},
            depth={"rgb": depth},
            instruction=self.instruction,
            extra={"episode_id": self.vln_episode.episode_id},
        )
        if self.pose_obs:
            position, rotation = self._world.state()
            obs.base_position = position
            obs.base_orientation = rotation
        return obs

    # ------------------------------------------------------------ commands

    def _sim_step(self, name: str) -> None:
        """One habitat step (``stop`` included), with the measures updated after it."""
        if self.done:
            raise RuntimeError("the VLN-CE episode is over; reset() starts the next")
        stop = name == "stop"
        if not stop:  # habitat's STOP only marks the task; the agent stays put
            self._obs = self._world.step(name)
        self.sim_steps += 1
        position, rotation = self._world.state()
        self.measures.update(position, stop=stop)
        self.trajectory.append(self._info(position, rotation, stop))
        if stop:
            self.done = True
            self.success = self.measures.success
        elif self.sim_steps >= self.max_steps:
            self.done = True  # out of steps without STOP: a failure

    @property
    def episode_success(self) -> bool:
        """The official verdict: STOP called within the success radius."""
        return self.measures is not None and self.measures.success

    def measure_values(self) -> dict[str, float]:
        """The episode's metrics (see :mod:`.measures`); empty without a goal."""
        return {} if self.measures is None else self.measures.values()

    def _discrete_action(self, action: Action) -> str:
        if action.base_velocity is None:
            raise ValueError("VLN-CE BASE_VELOCITY actions need base_velocity [vx, vy, wz]")
        v = np.asarray(action.base_velocity, dtype=float).reshape(-1)
        if v.shape[0] != 3:
            raise ValueError(f"base_velocity has {v.shape[0]} values, expected [vx, vy, wz]")
        turn = math.radians(self.settings.turn_angle)
        table = {
            "stop": (0.0, 0.0, 0.0),
            "move_forward": (self.settings.forward_step, 0.0, 0.0),
            "turn_left": (0.0, 0.0, turn),
            "turn_right": (0.0, 0.0, -turn),
        }
        for name, ref in table.items():
            if np.all(np.abs(v - np.asarray(ref)) <= VELOCITY_TOL):
                return name
        raise ValueError(
            f"VLN-CE takes discrete moves only; base_velocity {v.tolist()} is none of "
            f"{ {k: list(r) for k, r in table.items()} } (the zero velocity is STOP)")

    def _send_action(self, action: Action) -> None:
        """One control period: a discrete move from ``base_velocity``; other modes do nothing."""
        if self._world is None or self.measures is None:
            raise RuntimeError("VlnCeRobot.reset() must be called before send_action().")
        if action.mode != ControlMode.BASE_VELOCITY:
            return
        self._sim_step(self._discrete_action(action))

    def hold(self) -> None:
        """Nothing to do: the agent stands still between commands (and must not STOP)."""

    def set_gains(self, kp, kd) -> None:
        pass

    # -------------------------------------------------------------- skills

    @property
    def has_onboard_skills(self) -> bool:
        return True

    def list_onboard_skills(self) -> list[RobotSkillSpec]:
        s = self.settings

        def steps(maximum: int) -> dict[str, Any]:
            return {"type": "object", "properties": {"steps": {
                "type": "integer", "minimum": 1, "maximum": maximum, "default": 1,
                "description": "How many times to repeat the move."}}}

        specs = [
            RobotSkillSpec(name="move_forward", parameters=steps(40),
                           description=f"Move forward {s.forward_step:g} m per step; "
                                       "blocked by walls."),
            RobotSkillSpec(name="turn_left", parameters=steps(int(360 // s.turn_angle)),
                           description=f"Turn left in place by {s.turn_angle:g} degrees "
                                       "per step."),
            RobotSkillSpec(name="turn_right", parameters=steps(int(360 // s.turn_angle)),
                           description=f"Turn right in place by {s.turn_angle:g} degrees "
                                       "per step."),
        ]
        if s.tilt_angle is not None:
            for d in ("up", "down"):
                specs.append(RobotSkillSpec(
                    name=f"look_{d}", parameters=steps(int(90 // s.tilt_angle)),
                    description=f"Tilt the camera {d} by {s.tilt_angle:g} degrees per step."))
        specs.append(RobotSkillSpec(
            name="stop", description="Declare that you have arrived at the goal. "
                                     "Ends the episode."))
        return specs

    def _run_onboard_skill(self, spec: RobotSkillSpec, args: dict[str, Any]) -> float | None:
        if self._world is None or self.measures is None:
            raise RobotSkillError("VlnCeRobot.reset() must be called before running a skill")
        if self.done:
            raise RobotSkillError("the VLN-CE episode is over")
        if spec.name == "stop":
            self._sim_step("stop")
            return None
        for _ in range(int(args.get("steps", 1))):
            if self.done:  # the step cap ended the episode mid-skill
                break
            self._sim_step(spec.name)
        return None
