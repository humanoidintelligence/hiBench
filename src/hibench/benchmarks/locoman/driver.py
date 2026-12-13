"""LocoMan driver: one fixed evaluation scene (MuJoCo, a G1 under SONIC v1.1) as a hiRobot robot.

Follows LocoMan's synchronous MuJoCo evaluator at commit ``1ccfdde``
(``eval/sync_eval_mujoco/run.py`` ``episode`` and ``loop.py`` ``run_loop``, with
the GR00T entry point's defaults from ``eval/sync_eval_mujoco_gr00t/run.py``),
and imports its physics, controller, camera and checker from the checkout
(:func:`load_upstream`), so a policy sees the world the published evaluation
gives it and is judged by the same code:

* ``reset(seed)``: scene ``scene_<k>`` of the task (the seed names it, see
  :func:`scene_for_seed`) is loaded by upstream's ``Physics`` with the dataset
  stance (``initial_pose="dataset"``: the calibrated standing pose of
  ``standing_pose.json``, the scene's own position and heading kept), the head
  camera is set from the task's ``camera.json`` (``configure_training_camera``),
  the task's checker is built (``scoring.checker_for``: hold 0 s, objects under
  0.05 m/s), and SONIC stands the robot for 0.4 s (20 control steps, the
  ``warmup``) before the first observation. The task clock starts after it.
* ``send_action``: one 50 Hz control step. The 64-D token goes through the
  SONIC v1.1 decoder (``SonicController.action``, 10 frames of history), the
  joint targets through upstream's PD and the scene's physics substeps
  (``Physics.step``; 0.5 ms timestep, 40 substeps; the hands' targets move at most
  0.25 rad every 2 ms toward
  open or closed).
* After each step the checker runs on the new state at ``elapsed`` = steps x
  0.02 s; a success latches :attr:`success`; a checker failure, or the pelvis
  below 0.4 m or tipped over (z-axis up-component under 0.25) for 0.5 s,
  ends the episode (:attr:`done`, :attr:`reason` ``robot_fell``). Tasks whose
  checker judges falls itself (``handles_fall_detection``) skip the generic test.
* :attr:`progress` is the checker's ordered-subtask score in [0, 1]
  (``normalized_score``), the partial credit upstream reports next to success.

Observation (the raw state upstream's ``ObservationBuilder`` formats; any
reordering a model wants, such as GR00T's finger order, is the model's):

* ``joint_pos`` / ``joint_vel`` (43): the 29 body joints, then the left and the
  right Dex3 hand (thumb 0-2, index 0-1, middle 0-1), :data:`JOINTS` order.
* ``base_orientation``: the pelvis quaternion ``[x, y, z, w]`` (MuJoCo's wxyz
  reordered); ``base_angular_velocity``: the free joint's angular velocity
  (pelvis frame); ``base_position``: the pelvis in the world frame.
* ``extra["projected_gravity"]``: gravity in the pelvis frame, from its
  rotation matrix (what the SONIC decoder reads).
* ``images["head_camera_left"]``: 376x672x3 uint8 from the calibrated head
  camera, rendered at the state the observation describes.
* ``instruction``: the task's annotated prompt, verbatim.

Action: ``MOTION_LATENT`` with ``latent`` the 64-D SONIC token
(``|x| <= 1.25``, upstream's bound) and optionally ``gripper`` ``{"left": g,
"right": g}`` in [0, 1] (0 closed, 1 open). Upstream's hands are binary: a hand
closes when ``g <= 0.5`` (upstream's ``hand_close >= 0.5``); a hand not named
stays open.

``hold()`` makes the standing command (SONIC's ``initial_token``, hands as in
the stance) the held one; :meth:`idle_step` steps once under the held command,
which after a reset is the standing one: exactly upstream's ``--smoke-test``
``StandingPolicy``. ``now()`` is simulated time, warmup included.

Faults: an exception from the physics (MuJoCo's bad-state warnings raise
there), or a fall during the warmup, ends the episode (:attr:`done`,
:attr:`sim_fault`). Upstream marks such a trial invalid; here it is a failure.
"""

from __future__ import annotations

import math
import os
from pathlib import Path
from types import SimpleNamespace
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

#: Upstream constants (``eval/sync_eval_mujoco_gr00t/run.py`` defaults, ``dataset.py``).
CONTROL_DT = 0.02
CONTROL_HZ = 50
WARMUP_S = 0.4
FALL_HEIGHT = 0.4
FALL_HOLD_S = 0.5
SUCCESS_HOLD_S = 0.0
MAX_OBJECT_SPEED = 0.05
INITIAL_POSE = "dataset"
CAMERA = "head_camera_left"
IMAGE_W, IMAGE_H = 672, 376
TOKEN_DIM = 64
TOKEN_ABS_MAX = 1.25
HANDS = ("left", "right")
SCENES = 20

#: The 43 joints in upstream's controller order (``eval/sync_eval_mujoco/sonic.py``).
BODY_JOINTS = (
    [f"{side}_{joint}_joint" for side in ("left", "right")
     for joint in ("hip_pitch", "hip_roll", "hip_yaw", "knee", "ankle_pitch", "ankle_roll")]
    + [f"waist_{axis}_joint" for axis in ("yaw", "roll", "pitch")]
    + [f"{side}_{joint}_joint" for side in ("left", "right")
       for joint in ("shoulder_pitch", "shoulder_roll", "shoulder_yaw", "elbow",
                     "wrist_roll", "wrist_pitch", "wrist_yaw")]
)
HAND_JOINTS = [f"{side}_hand_{joint}_joint" for side in ("left", "right")
               for joint in ("thumb_0", "thumb_1", "thumb_2", "index_0", "index_1",
                             "middle_0", "middle_1")]
JOINTS = BODY_JOINTS + HAND_JOINTS

#: GR00T's per-scene model seed, ``42 + (task_index*100 + scene)*100000``
#: (``eval/sync_eval_mujoco_gr00t/run.py``).
SEED_BASE = 42
SEED_STRIDE = 100000


def task_index(source: str) -> int:
    """Upstream's ``task_ids.task_index`` for a ``<collection>/task<n>`` source."""
    collection, _, task = source.partition("/")
    offset = {"sonic_1_1": 0, "sonic_0": 1000, "sonic_real": 2000}[collection]
    return offset + int(task.removeprefix("task"))


def episode_seed(source: str, scene: int) -> int:
    """The seed GR00T's evaluator sends the model for ``scene`` of task ``source``."""
    return SEED_BASE + (task_index(source) * 100 + int(scene)) * SEED_STRIDE


def scene_for_seed(source: str, seed: int | None) -> int:
    """The scene a reset seed names: a scene index itself, or an :func:`episode_seed`.

    Raises:
        ValueError: ``seed`` is neither a scene index nor this task's episode seed.
    """
    if seed is None:
        return 0
    seed = int(seed)
    if 0 <= seed < SCENES:
        return seed
    scene, rest = divmod(seed - SEED_BASE, SEED_STRIDE)
    scene -= task_index(source) * 100
    if rest or not 0 <= scene < SCENES:
        raise ValueError(f"seed {seed} is neither a scene index (0-{SCENES - 1}) nor an "
                         f"episode seed of {source}")
    return scene


def locoman_embodiment() -> Embodiment:
    """The LocoMan G1: 43 joints, two binary Dex3 hands, the head camera, 50 Hz."""
    return Embodiment(
        name="locoman-g1-sonic",
        kind=EmbodimentKind.HUMANOID,
        control_hz=CONTROL_HZ,
        floating_base=True,
        joints=[Joint(name=n) for n in JOINTS],
        end_effectors=[EndEffector(name=h, has_gripper=True) for h in HANDS],
        cameras=[Camera(name=CAMERA, width=IMAGE_W, height=IMAGE_H)],
    )


def locoman_root(root: str | None = None) -> Path:
    """The LocoMan code checkout: ``root`` if given, else ``$LOCOMAN_ROOT``."""
    value = root or os.environ.get("LOCOMAN_ROOT")
    if not value:
        raise RuntimeError("set the LocoMan checkout with -o root=<path> or $LOCOMAN_ROOT")
    path = Path(value).expanduser()
    if not (path / "eval/sync_eval_mujoco/physics.py").is_file():
        raise RuntimeError(f"{path} is not a LocoMan checkout (no eval/sync_eval_mujoco/physics.py)")
    return path


def locoman_assets(assets: str | None, root: Path) -> Path:
    """The directory holding ``data/``, ``mujoco/`` and ``sonic/``: ``assets``,
    ``$LOCOMAN_ASSETS``, or the checkout (upstream downloads them into it)."""
    value = assets or os.environ.get("LOCOMAN_ASSETS")
    path = Path(value).expanduser() if value else root
    if not (path / "data/eval_tasks_six_categories/task_profiles.json").is_file():
        raise RuntimeError(f"{path} has no data/eval_tasks_six_categories; download the assets "
                           "(docs/benchmarks/locoman.md) and pass -o assets=<dir> or $LOCOMAN_ASSETS")
    return path


def load_upstream(root: Path) -> SimpleNamespace:
    """Upstream's evaluator modules, imported from the checkout.

    Their package is named ``eval`` and imports itself by that name, so the
    checkout goes on ``sys.path``. A different ``eval`` already imported is an error.
    """
    import importlib
    import sys

    root = root.resolve()
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))
    os.environ.setdefault("MUJOCO_GL", "egl")
    package = importlib.import_module("eval")
    where = Path(package.__file__).resolve().parent
    if where != root / "eval":
        raise RuntimeError(f"an unrelated 'eval' package is imported from {where}")
    names = {
        "paths": "eval.sync_eval_mujoco.paths",
        "dataset": "eval.sync_eval_mujoco.dataset",
        "physics": "eval.sync_eval_mujoco.physics",
        "run": "eval.sync_eval_mujoco.run",
        "sonic": "eval.sync_eval_mujoco.sonic",
        "render": "eval.sync_eval_mujoco.render",
        "scoring": "eval.sync_eval_mujoco_gr00t.scoring",
    }
    return SimpleNamespace(**{k: importlib.import_module(v) for k, v in names.items()})


MISSING = ("The locoman benchmark needs MuJoCo 3.2.0 and onnxruntime (pip install "
           "hibench[locoman]) in its own environment, plus the LocoMan checkout and assets; "
           "see docs/benchmarks/locoman.md.")


def _xyzw(wxyz: np.ndarray) -> np.ndarray:
    return np.asarray([wxyz[1], wxyz[2], wxyz[3], wxyz[0]], dtype=np.float32)


@register_body("locoman")
class LocoManRobot(Robot):
    """Drive one LocoMan task (its 20 fixed MuJoCo scenes) through the Robot interface.

    See the module docstring for the episode, the observation and the action.

    Args:
        task: category-qualified task, e.g. ``Upper-Body-Manipulation/task3``.
        source: the task's source ID ``<collection>/task<n>`` (seeds key on it).
        prompt: the task's annotated instruction.
        root: the LocoMan checkout; ``$LOCOMAN_ROOT`` when ``None``.
        assets: the directory with ``data/``, ``mujoco/``, ``sonic/``;
            ``$LOCOMAN_ASSETS``, else ``root``.
        onnx_threads: intra-op threads of the SONIC decoder (upstream: 1).
    """

    simulated = True
    action_modes = (ControlMode.MOTION_LATENT,)

    def __init__(self, task: str, source: str, prompt: str = "", root: str | None = None,
                 assets: str | None = None, onnx_threads: int = 1) -> None:
        self.task_name = task
        self.source = source
        self.instruction = prompt
        self.root = root
        self.assets = assets
        self.onnx_threads = int(onnx_threads)
        self._embodiment = locoman_embodiment()
        self._up: Any = None
        self._sonic: Any = None
        self._profile: dict[str, Any] | None = None
        self._task_dir: Path | None = None
        self._physics: Any = None
        self._camera: Any = None
        self._checker: Any = None
        self._handles_fall = False
        self._held: tuple[np.ndarray, np.ndarray] | None = None
        self.scene = 0
        self.steps = 0
        self._fall_ticks = 0
        self.criteria: dict[str, Any] = {}
        self.reward = 0.0
        self.success = False
        self.done = False
        self.reason: str | None = None
        self.progress = 0.0
        self.sim_fault: str | None = None

    @property
    def embodiment(self) -> Embodiment:
        return self._embodiment

    def now(self) -> float:
        """Simulated seconds since the scene was loaded (warmup included); 0 before."""
        return 0.0 if self._physics is None else float(self._physics.data.time)

    # ------------------------------------------------------------- lifecycle

    def connect(self) -> None:
        if self._up is not None:
            return
        root = locoman_root(self.root)
        assets = locoman_assets(self.assets, root)
        try:
            up = load_upstream(root)
        except ImportError as exc:
            raise ImportError(MISSING) from exc
        eval_root = (assets / "data/eval_tasks_six_categories").resolve()
        profile = up.dataset.profiles(eval_root)[self.task_name]
        reference = up.paths.dataset_standing_pose()["reference"]
        policy_dir = assets / "sonic/sonic_v1_1"
        self._sonic = up.sonic.SonicController(
            policy_dir, assets / "sonic/policy_parameters.hpp", self.onnx_threads, None,
            standing_reference=reference)
        self._checker_type = up.scoring.checker_for(self.task_name)
        self._profile = profile
        self._task_dir = eval_root / profile.get("task_dir", self.task_name)
        self._up = up

    def scene_path(self, scene: int) -> Path:
        path = self._task_dir / f"scene_{scene:02d}" / "scene_43dof.xml"
        if not path.is_file():
            raise FileNotFoundError(f"{self.task_name} has no {path.parent.name}")
        return path

    def reset(self, seed: int | None = None) -> None:
        """Load the seed's scene, build its checker, stand 0.4 s under SONIC (see the module doc)."""
        if self._up is None:
            raise RuntimeError("LocoManRobot.connect() must be called before reset().")
        up, sonic = self._up, self._sonic
        self._close_camera()
        self.scene = scene_for_seed(self.source, seed)
        scene = self.scene_path(self.scene)
        self.steps = self._fall_ticks = 0
        self.reward, self.success, self.done = 0.0, False, False
        self.reason, self.sim_fault, self.progress, self.criteria = None, None, 0.0, {}
        self._held = (sonic.initial_token, np.asarray(sonic.initial_hands))
        # upstream run.episode, in its order
        args = SimpleNamespace(control_dt=CONTROL_DT, physics_dt=None, hand_update_dt=0.002,
                               hand_delta=0.25, hand_kp=1.5, hand_kd=0.1, max_close_ratio=1.0,
                               initial_pose=INITIAL_POSE, fall_height=FALL_HEIGHT)
        try:
            physics = up.run.episode_physics(scene, sonic, args)
            up.dataset.configure_training_camera(physics.model, physics.data, scene,
                                                 profile=dict(self._profile))
            self._physics = physics
            self._checker = self._checker_type(physics.model, hold_seconds=SUCCESS_HOLD_S,
                                               max_speed=MAX_OBJECT_SPEED)
            self._handles_fall = bool(getattr(self._checker, "handles_fall_detection", False))
            self._camera = up.render.Camera(physics.model, CAMERA, IMAGE_W, IMAGE_H)
            warmup = round(WARMUP_S / CONTROL_DT)
            up.run.warmup(physics, sonic, args, warmup)
            # run_loop: the checker sees the start state before the first query
            self._criteria(self._checker.evaluate(physics.data, 0.0))
        except Exception as exc:  # noqa: BLE001 -- an invalid start ends this episode
            self._fault(exc)

    # --------------------------------------------------------------- observe

    def get_observation(self) -> Observation:
        if self._physics is None:
            raise RuntimeError("LocoManRobot.reset() must be called before get_observation().")
        physics = self._physics
        state = physics.state()
        q = physics.data.qpos[physics.qadr]
        dq = physics.data.qvel[physics.vadr]
        root = physics.data.qpos[physics.root_q:physics.root_q + 3]
        rgb = self._camera.render(physics.data) if self._camera is not None else None
        return Observation(
            joint_pos=np.asarray(q, dtype=np.float32),
            joint_vel=np.asarray(dq, dtype=np.float32),
            base_orientation=_xyzw(state["base_quat"]),
            base_angular_velocity=np.asarray(state["angular_velocity"], dtype=np.float32),
            base_position=np.asarray(root, dtype=np.float32),
            base_frame="world",
            images={} if rgb is None else {CAMERA: np.ascontiguousarray(rgb, dtype=np.uint8)},
            instruction=self.instruction,
            extra={"projected_gravity": np.asarray(state["gravity"], dtype=np.float32)},
        )

    # --------------------------------------------------------------- command

    def hold(self) -> None:
        """Make SONIC's standing command (its ``initial_token``, stance hands) the held one."""
        if self._sonic is not None:
            self._held = (self._sonic.initial_token, np.asarray(self._sonic.initial_hands))

    def _send_action(self, action: Action) -> None:
        if self._physics is None:
            raise RuntimeError("LocoManRobot.reset() must be called before send_action().")
        token, hands = to_command(action)
        self._held = (token, hands)
        self._tick(token, hands)

    def _idle_step(self) -> None:
        """One control step under the held command (after a reset: standing)."""
        if self._physics is not None and self._held is not None:
            self._tick(*self._held)

    def _tick(self, token: np.ndarray, hands: np.ndarray) -> None:
        """upstream run_loop, the body of its inner loop."""
        if self.done:
            return
        physics, sonic = self._physics, self._sonic
        try:
            measured = physics.state()
            target, _raw, _obs = sonic.action(token, measured["body_q"], measured["body_dq"],
                                              measured["angular_velocity"], measured["gravity"])
            physics.step(target, hands)
        except Exception as exc:  # noqa: BLE001 -- a sim fault ends this episode as a failure
            self._fault(exc)
            return
        self.steps += 1
        criteria = self._checker.evaluate(physics.data, self.steps * CONTROL_DT)
        self._criteria(criteria)
        if criteria.get("failure", False):
            self.done, self.reason = True, criteria.get("reason", "task_failure")
            return
        if criteria["success"]:
            self.success, self.reward = True, 1.0
            self.reason = criteria.get("reason", "task_success")
            return
        fallen = not self._handles_fall and physics.fallen(FALL_HEIGHT)
        self._fall_ticks = self._fall_ticks + 1 if fallen else 0
        if self._fall_ticks >= max(1, math.ceil(FALL_HOLD_S / CONTROL_DT)):
            self.done, self.reason = True, "robot_fell"

    def _criteria(self, criteria: dict[str, Any]) -> None:
        self.criteria = criteria
        score = criteria.get("normalized_score", criteria.get("score", float(criteria["success"])))
        self.progress = float(score)

    def _fault(self, exc: Exception) -> None:
        self.sim_fault = f"{type(exc).__name__}: {exc}"
        self.done, self.reason = True, "sim_fault"

    def set_gains(self, kp: Any, kd: Any) -> None:
        pass

    def _close_camera(self) -> None:
        if self._camera is not None:
            try:
                self._camera.close()
            finally:
                self._camera = None

    def disconnect(self) -> None:
        try:
            self._close_camera()
        finally:
            self._physics = self._checker = None
            self._up = self._sonic = None


def to_command(action: Action) -> tuple[np.ndarray, np.ndarray]:
    """``(token float32[64], hands int32[2])`` for upstream's controller from an Action.

    Raises ``ValueError`` on a wrong mode, a misshapen or out-of-range token or
    an unknown hand.
    """
    if action.parts:
        raise ValueError("a locoman action takes no parts")
    if action.mode != ControlMode.MOTION_LATENT or action.latent is None:
        raise ValueError("a locoman action is MOTION_LATENT with latent (the 64-D SONIC token)")
    token = np.asarray(action.latent, dtype=np.float32).reshape(-1)
    if token.shape != (TOKEN_DIM,) or not np.all(np.isfinite(token)):
        raise ValueError(f"latent must be {TOKEN_DIM} finite values, got shape {token.shape}")
    if np.abs(token).max() > TOKEN_ABS_MAX:
        raise ValueError(f"latent exceeds |{TOKEN_ABS_MAX}|, upstream's bound on SONIC tokens")
    unknown = set(action.gripper) - set(HANDS)
    if unknown:
        raise ValueError(f"gripper names must be {HANDS}, got {sorted(unknown)}")
    hands = np.array([int(float(action.gripper.get(h, 1.0)) <= 0.5) for h in HANDS],
                     dtype=np.int32)
    return token, hands
