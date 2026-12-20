"""RoboCasa GR-1 tabletop driver: one ``GrootRoboCasaEnv`` task as a hiRobot robot.

Ported from hiRobot's ``drivers/sim/robocasa.py`` (tag ``dev/pre-bench-split``),
the driver behind the old GR00T N1.6 evaluation. The env speaks GR00T's grouped
format; this driver flattens it:

* ``state.<group>`` arrays are concatenated into ``joint_pos`` in ``GROUPS``
  order (``left_arm 7 | right_arm 7 | left_hand 6 | right_hand 6 | waist 3``,
  29 joints), GR00T's gr1 order, so the vector goes to a model unchanged.
* ``Action.joint_target`` (29) is split back into ``action.<group>``. Targets
  are absolute joint positions as GR00T emits them; the env's BASIC controller
  takes them as they are (its ``[-1, 1]`` action-space bounds are nominal).
  The hands are joint targets too (6 actuated DoF each, robocasa's units), so
  the driver takes no ``Action.gripper`` and has no gripper conversion.
* ``images["ego_view"]`` is ``video.ego_view_bg_crop_pad_res256_freq20``
  (256x256 RGB), GR00T's input. It needs no flip.
* ``instruction`` is ``annotation.human.coarse_action`` exactly as the env
  gives it: ``"unlocked_waist: " + ep_meta["lang"]``. The prefix is the env's
  own conditioning text for this robot (``gymnasium_groot.py``; GR1ArmsOnly
  gets ``"locked_waist: "``), and GR00T was trained on it, so the driver keeps
  it. ``extra["lang"]`` holds the bare ``ep_meta["lang"]``; dropping the prefix
  is the model's choice, not the environment's.

Episode outcome: :attr:`reward` is the env's last reward, :attr:`success` is
``info["success"]`` (``reward > 0``, ``gymnasium_basic.py``), latched, and
:attr:`done` is the env's ``terminated or truncated`` (never true: the env runs
with ``ignore_done``; the 720-step budget is the benchmark's) or a sim fault.

Seeding (``seed_mode``):

* ``"trial"`` (default): ``reset(seed)`` sets the robosuite env's own
  generator, ``inner.rng = np.random.default_rng(seed)``, then calls
  ``env.reset(seed=seed)``. The scene is drawn from ``inner.rng`` (layout,
  objects, placements); ``env.reset(seed=...)`` alone only calls
  ``np.random.seed`` and leaves that generator running from construction, so
  the same seed gives a different scene each time. With the reseed the seed
  alone fixes the scene, whatever ran before.
* ``"groot"``: the GR00T eval's seeding (Isaac-GR00T ``gr00t/eval/simulation.py``,
  ``n_envs=1``): the env is built with ``gym.make(..., seed=groot_env_index)``,
  the first reset after a build passes ``seed=groot_env_index`` and later
  resets pass none, as a gym vector env's autoreset does. The ``seed``
  argument is ignored, so episode ``k``'s scene is the ``k``-th one the env
  draws: it depends on run order, and a resumed or split run, or a rebuild
  after a sim fault, does not reproduce it.

``GrootRoboCasaEnv.reset`` also seeds the global ``np.random``. hiBench runs
one env per process on one thread, so nothing else draws from it in between;
several envs in one process on threads would interleave those draws (the old
hiRobot eval held a process-wide lock around reset for that, commit
``e2b879e``). Parallel workers must be separate processes.

Sim faults: if ``env.step`` raises (MuJoCo instability, robosuite
``SimulationError``), the episode ends: :attr:`done` turns true,
:attr:`sim_fault` holds the error text, and the next :meth:`reset` closes and
rebuilds the env. The episode is a failure, as in the old eval.

``hold()`` sends nothing: it makes the measured pose the command that
:meth:`idle_step` repeats, so the robot stays where it is when the sim next
advances. ``idle_step()`` steps one tick under the last command (after a
reset, the reset pose). ``now()`` is simulated time: ticks since reset / 20 Hz.

``robocasa``, ``robosuite`` and ``gymnasium`` are imported in :meth:`connect`.
"""

from __future__ import annotations

import logging
import os
from collections.abc import Sequence
from typing import Any

import numpy as np
from hirobot import Action, ControlMode, Embodiment, Observation, Robot, register_body

from hibench.benchmarks._scene import scene_mjcf, scene_qpos

#: State / action groups, in ``joint_pos`` order (GR00T's gr1 order).
GROUPS = ("left_arm", "right_arm", "left_hand", "right_hand", "waist")

#: Joints per group in GR1ArmsAndWaistFourierHands.
GROUP_DIMS = {"left_arm": 7, "right_arm": 7, "left_hand": 6, "right_hand": 6, "waist": 3}

CONTROL_HZ = 20  # robosuite control_freq of the tabletop envs

VIDEO_KEY = "video.ego_view_bg_crop_pad_res256_freq20"
LANGUAGE_KEY = "annotation.human.coarse_action"
CAMERA = "ego_view"

SEED_MODES = ("trial", "groot")

logger = logging.getLogger(__name__)

DEFAULT_ENV = "gr1_unified/PnPBottleToCabinetClose_GR1ArmsAndWaistFourierHands_Env"


@register_body("robocasa_gr1")
class RoboCasaGR1Robot(Robot):
    """Drive one RoboCasa GR-1 tabletop task through the Robot interface.

    Built by :func:`hirobot.make_robot` from ``robocasa_gr1.yaml``, which
    supplies ``embodiment``; the other arguments come from the body's
    ``driver:`` section.

    Args:
        embodiment: The embodiment; ``num_dofs`` must equal the summed group
            dims (29).
        env_name: Gym id of the task, e.g. :data:`DEFAULT_ENV`.
        seed_mode: ``"trial"`` or ``"groot"`` (see the module docstring).
        groot_env_index: In ``groot`` mode, the env index the GR00T eval seeds
            its single env with (0).
        groups: State / action groups, in ``joint_pos`` order.
        env_kwargs: Extra keyword arguments for ``gym.make``.
    """

    simulated = True
    action_modes = (ControlMode.POSITION,)

    def __init__(
        self,
        embodiment: Embodiment,
        env_name: str = DEFAULT_ENV,
        seed_mode: str = "trial",
        groot_env_index: int = 0,
        groups: Sequence[str] = GROUPS,
        env_kwargs: dict[str, Any] | None = None,
    ) -> None:
        if seed_mode not in SEED_MODES:
            raise ValueError(f"seed_mode must be one of {SEED_MODES}, got {seed_mode!r}")
        self._embodiment = embodiment
        self.env_name = env_name
        self.seed_mode = seed_mode
        self.groot_env_index = int(groot_env_index)
        self.groups = list(groups)
        self._env_kwargs = dict(env_kwargs or {})
        self._env: Any = None
        self._resets_since_build = 0
        self._obs: dict[str, Any] | None = None
        self._dims: dict[str, int] = {}
        self._target: np.ndarray | None = None  # what idle_step repeats
        self._ticks = 0
        self.instruction = ""
        self.sim_fault: str | None = None
        self.reward = 0.0
        self.success = False
        self.done = False
        self.info: dict[str, Any] = {}

    @property
    def embodiment(self) -> Embodiment:
        return self._embodiment

    def now(self) -> float:
        """Simulated seconds since the last reset: control ticks / 20 Hz."""
        return self._ticks / CONTROL_HZ

    # ------------------------------------------------------------ lifecycle

    def _create_env(self) -> Any:
        """Build the gym env; tests replace this with a fake."""
        os.environ.setdefault("MUJOCO_GL", "egl")
        if os.environ["MUJOCO_GL"] == "egl":
            os.environ.setdefault("PYOPENGL_PLATFORM", "egl")
        try:
            import gymnasium as gym
            import robocasa  # noqa: F401  (registers the tabletop envs)
            from robocasa.utils.gym_utils import GrootRoboCasaEnv  # noqa: F401
        except ImportError as exc:
            raise ImportError(
                "The robocasa benchmark needs robocasa-gr1-tabletop-tasks (robocasa, robosuite, "
                "gymnasium); install hibench[robocasa] in its own environment "
                "(see docs/benchmarks/robocasa.md)."
            ) from exc
        kwargs = dict(self._env_kwargs)
        if self.seed_mode == "groot":
            kwargs["seed"] = self.groot_env_index
        return gym.make(self.env_name, enable_render=True, **kwargs)

    # Private: for a viewer (``--monitor``) only; the evaluator never forwards them.

    def _scene_mjcf(self) -> str | None:
        return scene_mjcf(self._env) if self._env is not None else None

    def _scene_qpos(self) -> list[float] | None:
        return scene_qpos(self._env) if self._env is not None else None

    def connect(self) -> None:
        if self._env is None:
            self._env = self._create_env()
            self._resets_since_build = 0

    def _close_env(self) -> None:
        if self._env is not None:
            env, self._env = self._env, None
            try:
                env.close()
            except Exception:  # a faulted sim may fail to close; it is dropped anyway
                logger.exception("closing %s failed; dropping it", self.env_name)

    def reset(self, seed: int | None = None) -> None:
        """Start an episode; in ``trial`` mode ``seed`` alone fixes the scene."""
        if self.sim_fault is not None:  # rebuild after a sim fault
            self._close_env()
            self.sim_fault = None
        self.connect()
        if self.seed_mode == "trial":
            # The scene is drawn from robosuite's per-env generator, which
            # env.reset(seed=) does not touch; reseed it first.
            self._env.unwrapped.env.rng = np.random.default_rng(seed)
            env_seed = seed
        else:
            env_seed = self.groot_env_index if self._resets_since_build == 0 else None
        obs, info = self._env.reset(seed=env_seed)
        self._resets_since_build += 1
        self._set_obs(obs)
        self._target = self._joint_pos(obs)
        self._ticks = 0
        self.reward, self.success, self.done = 0.0, False, False
        self.info = dict(info)

    def disconnect(self) -> None:
        self._close_env()
        self._obs = None

    # --------------------------------------------------------------- observe

    def _set_obs(self, obs: dict[str, Any]) -> None:
        dims = {g: int(np.asarray(obs[f"state.{g}"]).shape[-1]) for g in self.groups}
        if not self._dims:
            total = sum(dims.values())
            if total != self._embodiment.num_dofs:
                layout = ", ".join(f"{g}:{d}" for g, d in dims.items())
                raise ValueError(f"env state has {total} dims ({layout}) but the embodiment "
                                 f"lists {self._embodiment.num_dofs} joints")
            self._dims = dims
        self._obs = obs
        lang = str(obs[LANGUAGE_KEY])
        self.instruction = lang

    def _joint_pos(self, obs: dict[str, Any]) -> np.ndarray:
        return np.concatenate([np.asarray(obs[f"state.{g}"], dtype=np.float64).reshape(-1)
                               for g in self.groups])

    def get_observation(self) -> Observation:
        if self._obs is None:
            raise RuntimeError("RoboCasaGR1Robot.reset() must be called before get_observation().")
        obs = self._obs
        lang = self.instruction
        prefix, sep, rest = lang.partition(": ")
        return Observation(
            joint_pos=self._joint_pos(obs),
            images={CAMERA: np.asarray(obs[VIDEO_KEY], dtype=np.uint8)},
            instruction=lang,
            extra={"lang": rest if sep and prefix.endswith("waist") else lang},
        )

    # ----------------------------------------------------------------- act

    def _send_action(self, action: Action) -> None:
        """Step the sim one control tick (20 Hz) toward ``action.joint_target``."""
        if self._env is None or self._obs is None:
            raise RuntimeError("RoboCasaGR1Robot.reset() must be called before send_action().")
        if action.mode != ControlMode.POSITION:
            raise ValueError(f"robocasa GR-1 takes POSITION targets, got {action.mode}")
        if action.joint_target is None:
            raise ValueError("robocasa GR-1 action needs joint_target")
        target = np.asarray(action.joint_target, dtype=np.float64).reshape(-1)
        if target.shape[0] != self._embodiment.num_dofs:
            raise ValueError(f"joint_target has {target.shape[0]} dims, "
                             f"expected {self._embodiment.num_dofs}")
        self._step(target)

    def _idle_step(self) -> None:
        """One tick under the last command (the reset pose before any action)."""
        if self._env is None or self._obs is None or self._target is None or self.done:
            return
        self._step(self._target)

    def hold(self) -> None:
        """Make the measured pose the command; nothing is sent and the sim does not advance."""
        if self._obs is not None:
            self._target = self._joint_pos(self._obs)

    def split_action(self, target: np.ndarray) -> dict[str, np.ndarray]:
        """``joint_target`` (29) -> the env's ``action.<group>`` arrays."""
        out, start = {}, 0
        for g in self.groups:
            n = self._dims.get(g, GROUP_DIMS[g])
            out[f"action.{g}"] = np.asarray(target[start:start + n], dtype=np.float32)
            start += n
        return out

    def _step(self, target: np.ndarray) -> None:
        self._target = np.array(target, dtype=np.float64)
        try:
            obs, reward, terminated, truncated, info = self._env.step(self.split_action(target))
        except Exception as exc:  # MuJoCo instability, robosuite SimulationError, ...
            logger.exception("%s: env.step raised; the episode ends as a failure", self.env_name)
            self._ticks += 1
            self.sim_fault = f"{type(exc).__name__}: {exc}"
            self.done = True
            self.info = {"sim_fault": self.sim_fault}
            self._set_fault(f"sim fault: {self.sim_fault}")
            return
        self._ticks += 1
        self._set_obs(obs)
        self.reward = float(reward)
        self.success = self.success or bool(info.get("success", False))
        self.done = bool(terminated or truncated)
        self.info = dict(info)
