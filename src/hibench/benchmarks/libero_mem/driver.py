"""LIBERO-Mem simulator driver: one LIBERO-Mem task as a hiRobot robot.

A :class:`~hibench.benchmarks.libero.LiberoRobot` (same Franka Panda, OSC_POSE
controller, 20 Hz, Cartesian-delta actions, gripper conventions, ``joint_pos`` and
``ee_poses`` layout) set up as LIBERO-Mem's own eval does it
(``scripts/mem_6_run_evaluation_env_pred.py`` and ``get_libero_env`` in
``scripts/experiments/robot/libero/libero_utils.py`` at LIBERO-Mem commit ``0eee0de``):

* ``reset(seed)`` treats ``seed`` as the episode index: reseed with ``env_seed``
  (0), reset, rebuild the sim from its model XML (upstream's
  ``DeterministicInitWrapper``; the dynamics differ without it), restore
  ``init_states[seed % 120]``, clear the subgoal tracker
  (``reset_subgoal_progress``, which also clears the overshoot flag here: upstream
  builds a fresh env per task and leaves the flag over from the previous episode),
  then 20 settle ticks of ``[0]*6 + [-1]``. The settle ticks are not episode steps.
* every action first advances LIBERO-Mem's subgoal tracker on the current state
  (``_check_success(inc=True)``), then steps the env, in the eval loop's order.
  LIBERO-Mem's goals are ``Sequence`` / ``Or`` nodes: a subgoal counts once it has
  held for 6 ticks after 16 ticks of not holding, and once all are done the final
  state must keep holding, or the episode is marked overshot and can no longer
  succeed.
* :attr:`goal_holds` is the step's ``done`` (the goal holds now), what the eval
  reads after its last action; :attr:`success` latches it, as hiRobot drivers do.
  The benchmark judges on :attr:`goal_holds` at the end of the episode.
* :attr:`subgoals_done` / :attr:`num_subgoals` give tiered success
  (:attr:`tiered_success`), the fraction of ordered subgoals reached, as the eval
  reports it.
* ``images["agentview"]`` / ``images["wrist"]`` are the 256x256 renders flipped
  vertically (``[::-1]``): upstream's ``get_libero_image`` rotates 180 degrees and the
  eval then flips left-right, which nets to an up-down flip, the way the LIBERO-Mem
  training data stores the frames. Pass ``image_flip="rot180"`` for LIBERO's
  rotation instead, for policies trained on LIBERO data.
* the env has robosuite's ``ignore_done`` set, as upstream's has: the episode
  length is the benchmark's step budget alone.

The env is LIBERO-Mem's ``OffScreenRenderEnv`` (cameras ``agentview`` and
``robot0_eye_in_hand``, no depth or segmentation, which a policy does not get).
Upstream's eval builds the env directly with depth and segmentation cameras (for its
annotations) and ``reward_shaping``; neither changes the dynamics, so the driver does
without them. Its ``DeterministicInitWrapper`` model-XML reload after each reset does
change them, so the driver repeats it.

LIBERO-Mem, its robosuite fork and torch are imported in :meth:`connect`. Run it
from an environment with the ``libero_mem`` extra and ``MUJOCO_GL=egl``; LIBERO-Mem
reads ``LIBERO_CONFIG_PATH`` (default ``~/.libero``) for its paths, and its
``init_files/libero_mem`` must hold the 10 ``.pruned_init`` files (see
``docs/benchmarks/libero_mem.md``).
"""

from __future__ import annotations

import os
from typing import Any

import numpy as np
from hirobot import Embodiment, Observation, register_body

from hibench.benchmarks.libero.driver import NOOP_ACTION, LiberoRobot
from hibench.benchmarks.libero_mem.tasks import TASKS

SUITE = "libero_mem"

#: Settle ticks after reset (the eval's ``num_steps_wait``).
NUM_STEPS_WAIT = 20

#: ``env.seed`` in the eval's ``get_libero_env``.
ENV_SEED = 0

#: Image flips: ``vflip`` is LIBERO-Mem's (its eval and training data), ``rot180`` LIBERO's.
IMAGE_FLIPS = ("vflip", "rot180")


def _instruction(language: str) -> str:
    """LIBERO-Mem's ``task.language`` keeps the task number from the file name
    (``"3 lift the bowl ..."``); drop it, as the eval's ``get_libero_env`` does."""
    words = language.strip().split(" ")
    if words and words[0].isdigit():
        words = words[1:]
    return " ".join(words)


def _flip(img: np.ndarray, mode: str) -> np.ndarray:
    return np.ascontiguousarray(img[::-1] if mode == "vflip" else img[::-1, ::-1])


@register_body("libero_mem")
class LiberoMemRobot(LiberoRobot):
    """Drive one LIBERO-Mem task through the Robot interface.

    Args:
        embodiment: The embodiment; LIBERO's Panda when ``None``.
        task_id: Task index in LIBERO-Mem's order (0-9).
        gripper: ``"openness"`` (``[0, 1]``, 0 closed) or ``"raw"`` (LIBERO's
            ``[-1, 1]``, -1 open), as in :class:`~hibench.benchmarks.libero.LiberoRobot`.
        resolution: Camera render size (256, the eval's ``IMAGE_RESOLUTION``).
        env_seed: Seed passed to ``env.seed`` before each episode.
        num_steps_wait: No-op ticks after reset, not counted as episode steps.
        image_flip: ``"vflip"`` (LIBERO-Mem's) or ``"rot180"`` (LIBERO's).
    """

    def __init__(
        self,
        embodiment: Embodiment | None = None,
        task_id: int = 0,
        gripper: str = "openness",
        resolution: int = 256,
        env_seed: int = ENV_SEED,
        num_steps_wait: int = NUM_STEPS_WAIT,
        image_flip: str = "vflip",
    ) -> None:
        if not 0 <= int(task_id) < len(TASKS):
            raise ValueError(f"LIBERO-Mem has tasks 0-{len(TASKS) - 1}, got {task_id}")
        if image_flip not in IMAGE_FLIPS:
            raise ValueError(f"image_flip must be one of {IMAGE_FLIPS}, got {image_flip!r}")
        super().__init__(embodiment=embodiment, suite="libero_10", task_id=task_id,
                         gripper=gripper, resolution=resolution, env_seed=env_seed,
                         num_steps_wait=num_steps_wait)
        self.suite = SUITE
        self.image_flip = image_flip
        self.num_subgoals = int(TASKS[self.task_id][3])
        self.subgoals_done = 0
        #: Whether LIBERO-Mem's goal holds after the last step (the eval's final ``done``).
        self.goal_holds = False

    @property
    def tiered_success(self) -> float:
        """Fraction of the ordered subgoals reached this episode; 1.0 if the goal holds at the end."""
        if self.goal_holds:
            return 1.0
        return min(self.subgoals_done, self.num_subgoals) / max(self.num_subgoals, 1)

    # ------------------------------------------------------------ lifecycle

    def _create_env(self) -> Any:
        """Build the task env, load its 120 init states and instruction; tests replace this."""
        os.environ.setdefault("MUJOCO_GL", "egl")
        if os.environ["MUJOCO_GL"] == "egl":
            os.environ.setdefault("PYOPENGL_PLATFORM", "egl")
        try:
            import torch
            from libero.libero import benchmark, get_libero_path
            from libero.libero.envs import OffScreenRenderEnv
        except ImportError as exc:
            raise ImportError(
                "The libero_mem benchmark needs LIBERO-Mem with its bundled robosuite and "
                "torch; install hibench[libero_mem] and LIBERO-Mem in their own environment "
                "(see docs/benchmarks/libero_mem.md)."
            ) from exc
        suites = benchmark.get_benchmark_dict()
        if SUITE not in suites:
            raise ImportError("the installed LIBERO has no libero_mem suite; install "
                              "LIBERO-Mem, not LIBERO (see docs/benchmarks/libero_mem.md)")
        task = suites[SUITE]().get_task(self.task_id)
        self.instruction = _instruction(str(task.language))
        path = os.path.join(get_libero_path("init_states"), task.problem_folder,
                            task.init_states_file)
        if not os.path.exists(path):
            raise FileNotFoundError(
                f"no LIBERO-Mem init states at {path}; build them from the LIBERO-Mem-Raw "
                "demos (see docs/benchmarks/libero_mem.md)")
        self._init_states = torch.load(path, weights_only=False)
        bddl = os.path.join(get_libero_path("bddl_files"), task.problem_folder, task.bddl_file)
        env = OffScreenRenderEnv(bddl_file_name=bddl, camera_heights=self.resolution,
                                 camera_widths=self.resolution, ignore_done=True)
        self.num_subgoals = int(env.env.get_goal_sequence_len())
        return env

    def reset(self, seed: int | None = None) -> None:
        """Start episode ``seed``: init state ``seed % 120``, cleared subgoals, settle ticks."""
        if self._env is None:
            raise RuntimeError("LiberoMemRobot.connect() must be called before reset().")
        episode = 0 if seed is None else int(seed)
        self._env.seed(self.env_seed)
        self._env.reset()
        inner = self._env.env
        self._reload_model(inner)
        obs = self._env.set_init_state(self._init_states[episode % self.num_init_states])
        inner.reset_subgoal_progress()
        inner._overshot = False
        self.reward, self.success, self.done = 0.0, False, False
        self.goal_holds = False
        self.subgoals_done = 0
        self._ticks = 0
        self._last_gripper = NOOP_ACTION[-1]
        for _ in range(self.num_steps_wait):
            obs, _, _, _ = self._env.step(list(NOOP_ACTION))
            self._ticks += 1
        self._obs = obs
        self._read_base_pose()

    @staticmethod
    def _reload_model(inner: Any) -> None:
        """Rebuild the sim from its own XML and keep the state, as upstream's
        ``DeterministicInitWrapper`` does after every reset. Without it the restored
        init state evolves differently and recorded demos fail where upstream's pass."""
        xml = inner.sim.model.get_xml()
        state = np.array(inner.sim.get_state().flatten())
        inner.reset_from_xml_string(xml)
        inner.sim.reset()
        inner.sim.set_state_from_flattened(state)
        inner.sim.forward()

    # --------------------------------------------------------------- observe

    def get_observation(self) -> Observation:
        observation = super().get_observation()
        obs = self._obs
        observation.images = {
            "agentview": _flip(obs["agentview_image"], self.image_flip),
            "wrist": _flip(obs["robot0_eye_in_hand_image"], self.image_flip),
        }
        return observation

    # --------------------------------------------------------------- command

    def _step(self, env_action: list) -> None:
        """Advance the subgoal tracker on the current state, then step, as the eval loop does."""
        inner = self._env.env
        inner._check_success(inc=True)
        obs, reward, done, _ = self._env.step(env_action)
        self._ticks += 1
        self._last_gripper = float(env_action[-1])
        self._obs = obs
        self.reward = float(reward)
        self.subgoals_done = len(inner._satisfied_subgoals)
        self.goal_holds = bool(done)
        self.success = self.success or self.goal_holds
        self.done = False
