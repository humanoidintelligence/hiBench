"""LocoManiLab driver: one benchmark task (a robosuite env on a G1 with a WBC) as a hiRobot robot.

Follows LocoManiLab's own eval client, ``src/locomanilab/runtime/sim_client.py``
at commit ``306d62d`` (``run`` and the helpers it calls), so a policy sees the
same world it would under ``lab eval --task``:

* The env is ``robosuite.make(env, robots="G1FloatingBody")`` with the
  ``G1_BRIDGE`` composite controller of the chosen WBC (``sonic`` / ``heft`` /
  ``amo``, built by ``robocasa.g1_host.bridge.load_sim2real_controller_config``
  with a mock operator source), 50 Hz control, ``ignore_done``, the ego camera
  ``robot0_head_camera`` at 320x240, and the scene pinned with
  ``scene_ids=<scene>`` and ``fixed_scene_seed=0``.
* Before the env is built, the per-(env, scene) task overrides of
  ``sim_task_overrides.yaml`` are applied to the task class (the client's
  ``apply_task_overrides``), so seeded initial states match the published ones.
* ``reset(seed)``: ``env.reset()``, then the client's reset jitter: robot within
  0.05 m and objects within 0.02 m, drawn from ``np.random.default_rng(seed)``
  (the client passes ``jitter_seed + episode``; the benchmark gives that as the
  seed). The observation is re-read after the jitter.
* ``send_action``: the Action (see :mod:`.actions`) becomes the WBC's command
  dict, handed to ``composite.set_vla_action`` and held until replaced; then
  one ``env.step`` with a zero action (the composite reads the command, not the
  env action). The policy drives from tick 0: the bridge has no settling window
  under a policy (``G1BridgeComposite.SETTLE_UNDER_VLA = False``).
* :attr:`success` is ``env._check_success()`` after each step, latched (the
  client stops the episode at the first success).

Observation (the client's ``build_observation`` inputs, without the model-side
formatting):

* ``joint_pos`` (43): ``sonic_state_43``, LocoManiLab's ``observation.state``:
  legs, waist, left arm, left fingers, right arm, right fingers
  (:data:`~.actions.STATE_JOINTS`). ``joint_vel`` is not given.
* ``base_orientation``: ``robot0_base_quat`` (robosuite's xyzw, hiRobot's order);
  the client converts it to wxyz for the model. ``base_position``:
  ``robot0_base_pos``.
* ``images["ego_view"]``: the head camera, flipped upright (the client's
  ``[::-1]``), 240x320x3 uint8.
* ``instruction``: the task prompt from LocoManiLab's task table.
* ``extra["state"]``: the WBC's full ``observation.state`` vector when its
  layout is not the 43 joints (``amo``: hands, arms, previous torso command
  rpy and height; the client's ``state_observation``), and
  ``extra["torso_rpy"]`` / ``extra["torso_height"]``: the client's
  ``torso_state``.

``hold()`` clears the command (``set_vla_action(None)``), which hands the robot
back to the WBC's own standing behaviour; :meth:`idle_step` steps once under the
held command. ``now()`` is simulated time.

Sim faults: an exception from ``env.step`` ends the episode (:attr:`done`,
:attr:`sim_fault`) and the next reset rebuilds the env, as the client counts an
error episode as a failure.
"""

from __future__ import annotations

import contextlib
import os
from pathlib import Path
from typing import Any

import numpy as np
from hirobot import (
    Action,
    ActionModeInfo,
    Camera,
    ControlMode,
    Embodiment,
    EmbodimentKind,
    Joint,
    Observation,
    Robot,
    register_body,
)

from hibench.benchmarks._scene import absolute_files, scene_qpos
from hibench.benchmarks.locomanilab.actions import (
    AMO_VELOCITY_MAX,
    ARM_IN_STATE,
    HAND_JOINTS,
    LEFT_LEG,
    RIGHT_LEG,
    STATE_JOINTS,
    WAIST,
    WBCS,
    compose_amo,
    to_wbc_action,
)

#: The client's ego camera and its policy-side size.
EGO_CAMERA = "robot0_head_camera"
EGO_H, EGO_W = 240, 320
CONTROL_HZ = 50
ROBOT = "G1FloatingBody"
#: tasks.yaml defaults: the fixed-scene seed and the reset jitter radii (m).
SCENE_SEED = 0
RESET_JITTER = 0.05
RESET_OBJECT_JITTER = 0.02
#: WBC -> the g1_backend policy config it runs (sonic: the v1_1 export tasks.yaml names).
POLICY_CONFIGS = {
    "sonic": "checkpoints/sonic/v1_1/g1/policy.yaml",
    "heft": None,
    "amo": None,
}
#: WBC -> the ``action_modes`` its command uses (see :mod:`.actions`).
_ACTION_MODES = {
    "sonic": (ControlMode.MOTION_LATENT,),
    "heft": (ControlMode.MOTION_CLIP,),
    "amo": (ControlMode.BASE_VELOCITY, ControlMode.POSITION),
}

def load_client(root: Path) -> Any:
    """LocoManiLab's ``sim_client.py``, imported from the checkout by path.

    The driver uses its env construction, task overrides, reset jitter and state
    reads as they are, so they cannot drift from the published eval. The module
    imports nothing from the ``locomanilab`` package, so the package need not be
    installed.
    """
    import importlib.util
    import sys

    name = "_locomanilab_sim_client"
    if name in sys.modules:
        return sys.modules[name]
    path = root / "src/locomanilab/runtime/sim_client.py"
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def client_args(env: str, scene_id: int, wbc: str, policy_config: str | None,
                inference_backend: str | None) -> Any:
    """The ``argparse`` namespace ``sim_client`` reads, as ``lab eval --task`` fills it."""
    from types import SimpleNamespace

    return SimpleNamespace(
        backend=wbc, policy_config=policy_config, inference_backend=inference_backend,
        env=env, robot=ROBOT, scene_id=scene_id, layout=None, style=None,
        fixed_scene=True, scene_seed=SCENE_SEED, no_task_overrides=False,
        control_freq=CONTROL_HZ, render="video", render_scale=1, seed=0,
        reset_jitter=RESET_JITTER, reset_object_jitter=RESET_OBJECT_JITTER,
        jitter_seed=0)


def locomanilab_embodiment(wbc: str = "sonic") -> Embodiment:
    """The G1 with Dex3 hands in LocoManiLab: 43 joints (state order), head camera, 50 Hz."""
    return Embodiment(
        name=f"locomanilab-g1-{wbc}",
        kind=EmbodimentKind.HUMANOID,
        control_hz=CONTROL_HZ,
        floating_base=True,
        joints=[Joint(name=n) for n in STATE_JOINTS],
        cameras=[Camera(name="ego_view", width=EGO_W, height=EGO_H)],
        action_mode_info=_AMO_MODE_INFO if wbc == "amo" else {},
    )


#: What amo's two plain modes mean (see :func:`~.actions.compose_amo`); shown to agents.
_AMO_MODE_INFO = {
    ControlMode.BASE_VELOCITY.value: ActionModeInfo(
        units="[vx, vy, wz]: m/s, m/s, rad/s",
        frame="torso: x forward, y left, wz yaw rate about +z (up)",
        notes=(f"The recorded commands stay within |vx| <= {AMO_VELOCITY_MAX[0]}, "
               f"|vy| <= {AMO_VELOCITY_MAX[1]}, |wz| <= {AMO_VELOCITY_MAX[2]}; larger "
               "values are passed on unclipped. The arms keep their last commanded "
               "targets (before any, where they were at reset) and the hands keep "
               "theirs; 14 hand targets may be named in joint_names. Send [0, 0, 0] "
               "to stop: the command holds until the next one."),
    ),
    ControlMode.POSITION.value: ActionModeInfo(
        units="rad",
        notes=("joint_target over all 43 joints, but only the 14 arm and 14 hand joints "
               "are commanded. The 15 leg and waist joints belong to the whole-body "
               "controller and their values are ignored. Base velocity is 0 for "
               "this step."),
        ignored_joints=tuple(LEFT_LEG + RIGHT_LEG + WAIST),
    ),
}


def locomanilab_root(root: str | None = None) -> Path:
    """The LocoManiLab checkout: ``root`` if given, else ``$LOCOMANILAB_ROOT``."""
    value = root or os.environ.get("LOCOMANILAB_ROOT")
    if not value:
        raise RuntimeError("set the LocoManiLab checkout with -o root=<path> or $LOCOMANILAB_ROOT")
    path = Path(value).expanduser()
    if not (path / "src/locomanilab/runtime/sim_client.py").is_file():
        raise RuntimeError(f"{path} is not a LocoManiLab checkout (no "
                           f"src/locomanilab/runtime/sim_client.py)")
    return path


def _policy_config(root: Path, wbc: str) -> str | None:
    """Absolute ``policy.yaml`` for ``wbc``, or ``None`` to use the backend's own default.

    sonic is pinned to the v1_1 export ``tasks.yaml`` names (``sonic_ckpt: v1_1``);
    upstream's ``resolve_policy_config_path`` only expands ``~``, so the path is
    made absolute against the controller checkpoints here. heft and amo keep their
    backend default (``None``), the same one ``lab eval`` resolves.
    """
    rel = POLICY_CONFIGS.get(wbc)
    if rel is None:
        return None
    return str((root / "external/g1_backend" / rel).resolve())


MISSING = ("The locomanilab benchmark needs LocoManiLab's simulator (humanoid_benchmark / "
           "robosuite, robocasa) and g1_backend (the G1 whole-body controllers); install "
           "hibench[locomanilab] in its own environment (see docs/benchmarks/locomanilab.md).")


@register_body("locomanilab")
class LocoManiLabRobot(Robot):
    """Drive one LocoManiLab task (a robosuite G1 env under a WBC) through the Robot interface.

    Reproduces the environment side of LocoManiLab's eval client
    (:func:`load_client`), so a policy sees what ``lab eval --task`` gives it.
    See the module docstring for the env, the reset jitter, the step and the
    observation.

    Args:
        env: robosuite task env name (``tasks.yaml`` ``env``).
        scene_id: iTHOR / Holodeck scene the task is pinned to (``scene_id``).
        wbc: whole-body controller (``sonic`` default, ``heft``, ``amo``); fixes
            the action space, see :mod:`.actions`.
        prompt: the task's language instruction.
        root: the LocoManiLab checkout; ``$LOCOMANILAB_ROOT`` when ``None``.
        inference_backend: the controller's onnxruntime backend; ``None`` picks
            ``onnx-gpu`` when CUDA is available, else ``onnx-cpu``.
    """

    simulated = True
    accepts_parts = True
    motion_spaces = ("joint",)

    def __init__(self, env: str, scene_id: int, wbc: str = "sonic", prompt: str = "",
                 root: str | None = None, inference_backend: str | None = None) -> None:
        if wbc not in WBCS:
            raise ValueError(f"wbc must be one of {sorted(WBCS)}, got {wbc!r}")
        self.env_name = env
        self.scene_id = int(scene_id)
        self.wbc = wbc
        self.instruction = prompt
        self.root = root
        self.inference_backend = inference_backend
        self.action_modes = _ACTION_MODES[wbc]
        self.direct_joints = tuple(HAND_JOINTS)
        self._embodiment = locomanilab_embodiment(wbc)
        self._client: Any = None
        self._root: Path | None = None
        self._env: Any = None
        self._base: Any = None  # the unwrapped env
        self._composite: Any = None  # the WBC composite controller (rebuilt each reset)
        self._zero_ac: Any = None
        self._obs: Any = None  # the latest robosuite obs dict
        self._ticks = 0
        # amo: the last commanded arm / hand targets a plain action keeps (see compose_amo)
        self._amo_arms: np.ndarray | None = None
        self._amo_hands: np.ndarray | None = None
        self.reward = 0.0
        self.success = False
        self.done = False
        self.sim_fault: str | None = None

    @property
    def embodiment(self) -> Embodiment:
        return self._embodiment

    def now(self) -> float:
        """Simulated seconds since the last reset: ``env.sim.data.time`` when live, else 0."""
        if self._base is None:
            return 0.0
        return float(self._base.sim.data.time)

    # ------------------------------------------------------------- lifecycle

    def connect(self) -> None:
        if self._env is not None:
            return
        root = locomanilab_root(self.root)
        self._root = root
        self._client = load_client(root)
        args = client_args(self.env_name, self.scene_id, self.wbc,
                           _policy_config(root, self.wbc), self.inference_backend)
        try:
            controller_config = self._client.build_controller_config(args)
            self._env = self._client.make_env(args, controller_config)
        except ImportError as exc:
            raise ImportError(MISSING) from exc
        self._base = getattr(self._env, "unwrapped", self._env)
        self._zero_ac = np.zeros(self._env.action_dim)
        self._args = args

    def reset(self, seed: int | None = None) -> None:
        """Reset the scene, then apply the client's seeded reset jitter (jitter_seed + seed)."""
        if self._env is None:
            raise RuntimeError("LocoManiLabRobot.connect() must be called before reset().")
        episode = 0 if seed is None else int(seed)
        client, base, args = self._client, self._base, self._args
        obs = self._env.reset()
        obs = client._apply_reset_jitter(self._env, base, args, obs, episode=episode)
        self._obs = obs
        self._composite = self._env.robots[0].composite_controller  # rebuilt by reset
        self._ticks = 0
        self._amo_arms = self._amo_hands = None
        self.reward, self.success, self.done = 0.0, False, False
        self.sim_fault = None

    # --------------------------------------------------------------- observe

    def get_observation(self) -> Observation:
        if self._obs is None:
            raise RuntimeError("LocoManiLabRobot.reset() must be called before get_observation().")

        client, obs = self._client, self._obs
        # joint_pos is always the 43-DoF canonical state (the embodiment's joints);
        # state_observation builds the WBC's observation.state vector, which is the
        # 43 for sonic/heft but a different layout for amo (packed as extra["state"]).
        joint_pos = client.canonical_joint_pos(self._composite, obs)
        state_vec, slices, _extra = client.state_observation(self._composite, obs, self.wbc)
        img = np.ascontiguousarray(obs[f"{EGO_CAMERA}_image"][::-1])
        extra: dict[str, Any] = {}
        if slices is not None:  # a non-43 layout (amo): hand the packed vector over
            extra["state"] = np.asarray(state_vec, dtype=np.float32).reshape(-1)
        torso = client.torso_state(obs, self._composite)
        if "rpy" in torso:
            extra["torso_rpy"] = np.asarray(torso["rpy"], dtype=np.float32).reshape(-1)
        if "height" in torso:
            extra["torso_height"] = np.asarray(torso["height"], dtype=np.float32).reshape(-1)
        base_pos = obs.get("robot0_base_pos")
        base_quat = obs.get("robot0_base_quat")  # robosuite xyzw == hiRobot order
        return Observation(
            joint_pos=np.asarray(joint_pos, dtype=np.float32),
            base_position=None if base_pos is None else np.asarray(base_pos, dtype=np.float32),
            base_orientation=None if base_quat is None else np.asarray(base_quat, dtype=np.float32),
            images={"ego_view": np.asarray(img, dtype=np.uint8)},
            instruction=self.instruction,
            extra=extra,
        )

    # --------------------------------------------------------------- command

    def hold(self) -> None:
        """Hand the robot back to the WBC's own standing behaviour (clear the command)."""
        if self._composite is not None:
            self._composite.set_vla_action(None)

    def _send_action(self, action: Action) -> None:
        if self._obs is None:
            raise RuntimeError("LocoManiLabRobot.reset() must be called before send_action().")
        if self.wbc == "amo":
            cmd = to_wbc_action(self._amo_parts(action), "amo")
            # What the next plain action keeps (see compose_amo).
            self._amo_arms = np.concatenate([cmd["left_arm"], cmd["right_arm"]])
            if "left_hand_joints" in cmd:
                self._amo_hands = np.concatenate([cmd["left_hand_joints"],
                                                  cmd["right_hand_joints"]])
        else:
            cmd = to_wbc_action(action, self.wbc)
        self._composite.set_vla_action(cmd)
        self._step()

    def _amo_parts(self, action: Action) -> Action:
        if self._amo_arms is None:  # before any command: hold the arms where they are
            q = self._client.canonical_joint_pos(self._composite, self._obs)
            self._amo_arms = np.asarray(q, dtype=np.float32).reshape(-1)[ARM_IN_STATE]
        return compose_amo(action, self._amo_arms, self._amo_hands)

    # Private: for a viewer (``--monitor``) only; the evaluator never forwards them.

    def _scene_mjcf(self) -> str | None:
        # robosuite's task model, not sim.model.get_xml(): that is MuJoCo's process-wide
        # "last XML", and g1_backend compiles its own reference G1 (no scene) after the env.
        model = getattr(self._base, "model", None)
        if model is None or not hasattr(model, "get_xml"):
            return None
        return absolute_files(model.get_xml())

    def _scene_qpos(self) -> list[float] | None:
        return scene_qpos(self._env) if self._env is not None else None

    def _idle_step(self) -> None:
        """One env step under the held command (after :meth:`hold`: the WBC's standing)."""
        if self._obs is not None:
            self._step()

    def _step(self) -> None:
        try:
            self._obs = self._env.step(self._zero_ac)[0]
        except Exception as exc:  # noqa: BLE001 -- a sim fault ends this episode as a failure
            self.sim_fault = f"{type(exc).__name__}: {exc}"
            self.done = True
            self._env = self._base = None  # the next connect rebuilds the env
            return
        self._ticks += 1
        if bool(self._base._check_success()):
            self.success = True
            self.reward = 1.0

    def set_gains(self, kp: Any, kd: Any) -> None:
        pass

    def disconnect(self) -> None:
        if self._env is not None:
            with contextlib.suppress(Exception):  # closing a dead env must not mask the result
                self._env.close()
        self._env = self._base = self._composite = None
        self._obs = None
