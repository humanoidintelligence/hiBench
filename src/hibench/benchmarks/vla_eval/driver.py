"""A vla-evaluation-harness ``StepBenchmark`` as a hiRobot robot.

vla-eval (AllenAI, Apache-2.0, https://github.com/allenai/vla-evaluation-harness)
wraps each simulator in a ``StepBenchmark``: ``reset(task)``, ``step(action)``,
``make_obs``, ``check_done``, ``get_step_result``
(``src/vla_eval/benchmarks/base.py:230``). Its orchestrator drives that loop
and asks a model server for every action. :class:`VlaEvalRobot` calls the same
sync methods from the policy's thread instead, so a hiBench policy drives the
simulator through the ordinary :class:`hirobot.Robot` interface, and the
environment side (settle steps, image flips, gripper binarisation, success)
stays exactly vla-eval's. No code is copied from vla-eval; it is imported.

Mapping:

* ``reset(seed)``: ``seed`` is vla-eval's ``episode_idx`` (the LIBERO init
  state, the SimplerEnv ``obj_init_options.episode_id``). For the LIBERO
  family the env is reseeded with the benchmark's ``seed`` (7) first, so an
  episode does not depend on the ones run before it. vla-eval itself seeds
  once per task, when it builds the env, so there episode ``k`` depends on the
  episodes run before it in the same env.
* Actions are ``CARTESIAN_DELTA``: ``ee_targets["eef"]`` is the 6-D delta
  ``[dx, dy, dz, rx, ry, rz]`` and ``gripper["eef"]`` hiRobot's opening in
  ``[0, 1]`` (0 closed, 1 open). The driver builds vla-eval's 7-D action from
  them; the profile's ``to_raw`` converts the gripper (see
  :mod:`~hibench.benchmarks.vla_eval.profiles`). ``gripper="raw"`` passes
  ``gripper["eef"]`` through unchanged instead, for policies that emit the
  benchmark's own convention.
* Observations: vla-eval's ``images`` dict becomes ``Observation.images``
  (same camera names), ``task_description`` becomes ``instruction``, and every
  other key (``states``, ``controller_states``, ``base_pose``, ``tcp_pose``)
  goes to ``Observation.extra`` under its vla-eval name.
* ``success`` is vla-eval's ``get_step_result(...)["success"]`` on the step
  where ``check_done`` first holds; ``done`` is ``check_done``. Reporting
  success only at that step keeps SimplerEnv's ``truncation`` mode (success
  is the env's ``terminated`` on the last step) intact under the evaluator,
  which latches any success it sees. :attr:`result` holds the last
  ``get_step_result`` for a verdict at a budget cut.
* Chained benchmarks (CALVIN): :attr:`completed_subtasks` counts the subtasks
  of the chain completed so far, also when the episode is cut mid-chain.
* ``hold()`` sends nothing (the controllers take deltas). ``idle_step()``
  steps with a zero delta and the last raw gripper command (SimplerEnv's
  sticky gripper gets 0.5, its "no change"). ``now()`` is ``steps * step_dt`` since reset.

vla-eval and the simulator are imported in :meth:`connect`.
"""

from __future__ import annotations

import importlib
import os
from collections.abc import Mapping
from typing import Any, Callable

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
)

from hibench.benchmarks._gripper import gripper_mode
from hibench.benchmarks.vla_eval.profiles import Profile

#: The opening the driver assumes before the first action: open.
_START_OPENING = 1.0


def load_class(path: str) -> type:
    """``"pkg.module:Class"`` -> the class."""
    module, _, name = path.partition(":")
    return getattr(importlib.import_module(module), name)


def build_benchmark(profile: Profile, params: Mapping[str, Any], render: str = "gpu") -> Any:
    """Construct the vla-eval benchmark for ``params``, its renderer configured first.

    The renderer binds at the first simulator import, so ``configure_render``
    runs before the class is instantiated, as vla-eval's orchestrator does.
    """
    os.environ.setdefault("MUJOCO_GL", "egl")
    try:
        cls = load_class(profile.cls)
    except ImportError as exc:
        raise ImportError(
            f"The vla_eval benchmark needs vla-evaluation-harness and the {profile.name} "
            "simulator; install hibench[vla_eval] and that simulator in its own "
            "environment (see docs/benchmarks/vla_eval.md)."
        ) from exc
    cls.configure_render(render)
    return cls(**dict(params))


class _NoRecorder:
    """Stand-in for vla-eval's ``NullEpisodeRecorder`` when vla-eval is not importable (tests)."""

    def record_video(self, frame: Any) -> None:
        pass

    def record_step(self, **fields: Any) -> None:
        pass


class _Step:
    """Stand-in for vla-eval's ``StepResult``."""

    def __init__(self, obs: Any, reward: float, done: bool, info: dict) -> None:
        self.obs, self.reward, self.done, self.info = obs, reward, done, info


def _vla_eval_types() -> tuple[type, type]:
    """vla-eval's ``StepResult`` and ``NullEpisodeRecorder``, or the stand-ins without it."""
    try:
        from vla_eval.benchmarks.base import StepResult
        from vla_eval.recording import NullEpisodeRecorder
    except ImportError:
        return _Step, _NoRecorder
    return StepResult, NullEpisodeRecorder


def vla_eval_embodiment(profile: Profile) -> Embodiment:
    """A delta-pose arm with one gripper and the profile's cameras (nominal sizes)."""
    return Embodiment(
        name=f"vla-eval-{profile.name}",
        kind=EmbodimentKind.ARM,
        control_hz=profile.control_hz,
        floating_base=False,
        end_effectors=[EndEffector(name="eef", has_gripper=True)],
        cameras=[Camera(name=n, width=w, height=h) for n, w, h in profile.cameras],
    )


class VlaEvalRobot(Robot):
    """Drive one task of a vla-eval ``StepBenchmark`` through the Robot interface.

    Args:
        profile: Which benchmark and its conversions (:data:`~.profiles.PROFILES`).
        params: Constructor params of the vla-eval benchmark.
        task: Name of the task in the benchmark's ``get_tasks()``; ``None`` for
            the first (one-task benchmarks such as SimplerEnv).
        gripper: ``"openness"`` (hiRobot's ``[0, 1]``) or ``"raw"`` (the
            benchmark's own value, passed through).
        render: vla-eval render backend, ``"gpu"`` or ``"cpu"``.
        factory: Builds the benchmark from ``(profile, params, render)``;
            tests pass a fake.
    """

    simulated = True
    action_modes = (ControlMode.CARTESIAN_DELTA,)

    ee_name = "eef"

    def __init__(
        self,
        profile: Profile,
        params: Mapping[str, Any] | None = None,
        task: str | None = None,
        gripper: str = "openness",
        render: str = "gpu",
        factory: Callable[[Profile, Mapping[str, Any], str], Any] = build_benchmark,
    ) -> None:
        gripper = gripper_mode(gripper)
        self.profile = profile
        self.params = dict(params or {})
        self.task_name = task
        self.gripper_mode = gripper
        self.render = render
        self._factory = factory
        self._embodiment = vla_eval_embodiment(profile)
        self.bench: Any = None
        self._task: dict[str, Any] | None = None
        self._last: Any = None  # vla-eval StepResult
        self._last_raw_gripper = self._raw_gripper(_START_OPENING)
        self._steps = 0
        self.step_dt = 1.0 / profile.control_hz
        self.instruction = ""
        self.result: dict[str, Any] = {}
        self.reward = 0.0
        self.success = False
        self.done = False

    @property
    def embodiment(self) -> Embodiment:
        return self._embodiment

    def _read_step_dt(self) -> float:
        """Seconds of simulated time per step: the benchmark's ``step_dt``, else the profile's rate.

        Read after reset (SimplerEnv sets it from the env there) and kept, so
        ``now()`` still answers after :meth:`disconnect`.
        """
        dt = getattr(self.bench, "step_dt", None)
        return float(dt) if dt else 1.0 / self.profile.control_hz

    # -------------------------------------------------------------- lifecycle

    def connect(self) -> None:
        if self.bench is not None:
            return
        self.bench = self._factory(self.profile, self.params, self.render)
        tasks = self.bench.get_tasks()
        if self.task_name is None:
            self._task = dict(tasks[0])
        else:
            match = [t for t in tasks if t.get("name") == self.task_name]
            if not match:
                raise KeyError(f"{self.profile.name}: no task {self.task_name!r} in "
                               f"{[t.get('name') for t in tasks]}")
            self._task = dict(match[0])

    def reset(self, seed: int | None = None) -> None:
        """Start episode ``seed`` (vla-eval's ``episode_idx``; ``None`` is 0)."""
        if self.bench is None or self._task is None:
            raise RuntimeError("VlaEvalRobot.connect() must be called before reset().")
        StepResult, NullEpisodeRecorder = _vla_eval_types()
        episode = 0 if seed is None else int(seed)
        if self.profile.reseed_env:
            self._reseed()
        task = {**self._task, "episode_idx": episode}
        # StepBenchmark.start_episode, without its event loop (base.py:280).
        self.bench._task = task
        self.bench._recorder = NullEpisodeRecorder()
        raw_obs = self.bench.reset(task)
        self.bench._last_result = StepResult(obs=raw_obs, reward=0.0, done=False, info={})
        self._last = self.bench._last_result
        self.step_dt = self._read_step_dt()
        self._last_raw_gripper = self._raw_gripper(_START_OPENING)
        self._steps = 0
        self.result = {}
        self.reward, self.success, self.done = 0.0, False, False

    def _reseed(self) -> None:
        """Reseed a reused LIBERO env with the benchmark's seed, as a fresh env would be."""
        env = getattr(self.bench, "_env", None)
        seed = getattr(self.bench, "env_seed", None)
        if env is not None and seed is not None:
            env.seed(seed)

    def now(self) -> float:
        """Simulated seconds since the last reset."""
        return self._steps * self.step_dt

    def disconnect(self) -> None:
        if self.bench is not None:
            self.bench.cleanup()
            self.bench = None
        self._last = None

    @property
    def completed_subtasks(self) -> int:
        """Subtasks of a chained episode completed so far (CALVIN); 0 before the first step."""
        return int(self.result.get("completed_subtasks", 0))

    # --------------------------------------------------------------- sensing

    def get_observation(self) -> Observation:
        if self._last is None or self._task is None:
            raise RuntimeError("VlaEvalRobot.reset() must be called before get_observation().")
        obs = dict(self.bench.make_obs(self._last.obs, self.bench._task))
        images = {k: np.ascontiguousarray(v) for k, v in (obs.pop("images", None) or {}).items()}
        self.instruction = str(obs.pop("task_description", "") or self.instruction)
        extra = {k: (np.asarray(v) if isinstance(v, (list, tuple, np.ndarray)) else v)
                 for k, v in obs.items()}
        return Observation(images=images, instruction=self.instruction, extra=extra)

    # --------------------------------------------------------------- command

    def hold(self) -> None:
        """Send nothing: the controllers take deltas, so no command keeps the arm still."""

    def _raw_gripper(self, opening: float) -> float:
        return float(opening) if self.gripper_mode == "raw" else self.profile.to_raw(opening)

    def _send_action(self, action: Action) -> None:
        if self._last is None:
            raise RuntimeError("VlaEvalRobot.reset() must be called before send_action().")
        if action.mode != ControlMode.CARTESIAN_DELTA:
            raise ValueError(f"{self.profile.name} takes CARTESIAN_DELTA actions, got {action.mode}")
        if self.ee_name not in action.ee_targets or self.ee_name not in action.gripper:
            raise ValueError(f"{self.profile.name} action needs ee_targets[{self.ee_name!r}] and "
                             f"gripper[{self.ee_name!r}] (got {sorted(action.ee_targets)}, "
                             f"{sorted(action.gripper)})")
        delta = np.asarray(action.ee_targets[self.ee_name], dtype=np.float64).reshape(-1)
        if delta.shape[0] != 6:
            raise ValueError(f"ee_targets[{self.ee_name!r}] has {delta.shape[0]} dims, expected 6")
        self._step(delta, self._raw_gripper(action.gripper[self.ee_name]))

    def _idle_step(self) -> None:
        """One step with a zero delta and the gripper left as it is."""
        if self._last is None or self.done:
            return
        self._step(np.zeros(6), self._idle_gripper())

    def _idle_gripper(self) -> float:
        """The last gripper command; 0.5 (no change) for SimplerEnv's relative sticky gripper.

        In ``gripper_mode="sticky"`` vla-eval reads the value as a relative
        command (``simpler/benchmark.py:285``): repeating an open or close would
        start another 15-step gripper move, 0.5 maps to zero.
        """
        if self.params.get("gripper_mode") == "sticky":
            return 0.5
        return self._last_raw_gripper

    def _step(self, delta: np.ndarray, raw_gripper: float) -> None:
        raw = np.concatenate([delta, [raw_gripper]]).astype(np.float64)
        self._last = self.bench.step({"actions": raw})
        self.bench._last_result = self._last
        self._last_raw_gripper = float(raw_gripper)
        self._steps += 1
        self.reward = float(self._last.reward)
        self.done = bool(self.bench.check_done(self._last))
        self.result = dict(self.bench.get_step_result(self._last))
        # Success counts only where vla-eval would read it: the step that ends the episode.
        self.success = self.done and bool(self.result.get("success", False))
