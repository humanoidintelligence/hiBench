"""HumanoidDojo driver: one Main task (MuJoCo + SONIC, Isaac-rendered ego camera) as a hiRobot robot.

Follows HumanoidDojo's reference episode at upstream ``93aa863``: the simulation
worker (``portable/evaluation/simulation_worker.py``) running the XR1-741
release's ``collect_trial.collect`` (``outcome_compact_v2_20261202``), one
control step per :meth:`send_action` instead of a policy socket. Physics,
controller, outcome rules and phase scorer are imported from upstream's
installed runtime (:func:`load_upstream`), not rewritten:

* ``reset(seed)``: ``seed`` is the index into the task's fixed initial-state
  bank (20 states, the paper protocol). ``native_worker.load_environment`` loads
  the task's compiled ``model.mjb``, ``SonicAdapter`` installs the SONIC motor
  dynamics, ``restore`` loads the frozen state, then the live visibility and the
  training camera are applied as upstream does. SONIC stands the robot for 100
  control steps (2 s, ``settle``; not part of the budget). Then upstream's
  ``OutcomeMonitor`` (rules ``outcome_rules_v1``) starts, wrapped by the phase
  observer (``stage_observer.install_outcome_tap``) that gives PS.
  With ``init="fresh"`` the start state is instead a new one from upstream's
  ``SpatialRandomizer`` (``random_start.generate``), seeded by ``seed``.
* ``send_action``: one 50 Hz control step. The 64-D token and 14 hand targets go
  through ``SonicPolicyBackend.step``; the command is applied for 10 physics steps
  of 2 ms, and the outcome monitor observes every physics step.
* The monitor ends the episode (:attr:`done`) on success, failure (a fall
  included) or an invalid run; :attr:`success` latches upstream's ``SUCCESS``.
  :meth:`finish_episode` closes it (``deadline`` once the budget is spent, else
  ``manual``, as upstream) and reads the verdict and the phase score.

Observation:

* ``joint_pos`` / ``joint_vel`` (43): :data:`JOINTS`, the controller's order: 29
  body joints, then each Dex3 hand thumb 0-2, index 0-1, middle 0-1. A model that
  wants another order (upstream's ``state_joint_names``) reorders itself.
* ``extra["gravity_direction"]``: upstream's ``native_gravity_direction`` of the
  pelvis quaternion, the 3 values a 46-D upstream state appends.
* ``base_orientation`` (xyzw), ``base_position``, ``base_angular_velocity``: the
  free joint.
* ``images["ego"]``: 480x640x3 uint8 from upstream's Isaac Sim 5.1 renderer,
  rendered when an observation is asked for at a new simulated time.
* ``extra["sample_seed"]``: upstream's per-trial seed (``case_seed``) for the
  policy's own sampling RNG; the environment does not use it.

Action: ``MOTION_LATENT`` with ``latent`` (64, the SONIC token) and optionally
``joint_target`` (14, hand joint targets in :data:`HAND_JOINTS` order); without
``joint_target`` the hands keep their last targets. ``hold()`` holds the last
command; after a reset that is the standing token of the settle phase.

Rendering is upstream's render server (``renderer_worker.py``, Isaac Sim
5.1, PathTracing) in its own interpreter, started once per process and shared
by every task, because its numpy differs from the simulation's. Requests are
synchronous on the caller's thread. ``renderer="none"`` skips it (no images;
for physics checks only).
"""

from __future__ import annotations

import atexit
import copy
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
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

CONTROL_HZ = 50
CONTROL_DT = 1.0 / CONTROL_HZ
SUBSTEPS = 10
#: Upstream's budget: 9000 control steps (180 s) after the 2 s stance.
MAX_CONTROL_STEPS = 9000
SETTLE_STEPS = 100
BANK_SIZE = 20
TOKEN_DIM = 64
HAND_DIM = 14
CAMERA = "ego"
IMAGE_W, IMAGE_H = 640, 480
INIT_MODES = ("bank", "fresh")
RENDERERS = ("isaac", "none")
#: The release the driver runs (``runtime/xr1-741/active/releases/<this>``).
RELEASE = "outcome_compact_v2_20261202"

BODY_JOINTS = (
    [f"{s}_{p}_joint" for s in ("left", "right")
     for p in ("hip_pitch", "hip_roll", "hip_yaw", "knee", "ankle_pitch", "ankle_roll")]
    + ["waist_yaw_joint", "waist_roll_joint", "waist_pitch_joint"]
    + [f"{s}_{p}_joint" for s in ("left", "right")
       for p in ("shoulder_pitch", "shoulder_roll", "shoulder_yaw", "elbow",
                 "wrist_roll", "wrist_pitch", "wrist_yaw")]
)
HAND_JOINTS = [f"{s}_hand_{p}_joint" for s in ("left", "right")
               for p in ("thumb_0", "thumb_1", "thumb_2", "index_0", "index_1",
                         "middle_0", "middle_1")]
JOINTS = BODY_JOINTS + HAND_JOINTS

MISSING = ("The humanoiddojo benchmark runs in HumanoidDojo's simulation environment "
           "(Python 3.11, mujoco 3.3.1, onnxruntime 1.32.0) with its installed runtime and "
           "scene bundle; see docs/benchmarks/humanoiddojo.md.")


def case_seed(master: int, task: str, trial: int) -> int:
    """Upstream's ``fullspeed.case_seed``: the policy's per-trial sampling seed."""
    digest = hashlib.sha256(f"{master}/{task}/{trial}".encode()).digest()
    return int.from_bytes(digest[:8], "big") & ((1 << 63) - 1)


def humanoiddojo_embodiment() -> Embodiment:
    """The HumanoidDojo G1: 43 joints, two Dex3 hands, the Isaac ego camera, 50 Hz."""
    return Embodiment(
        name="humanoiddojo-g1-sonic",
        kind=EmbodimentKind.HUMANOID,
        control_hz=CONTROL_HZ,
        floating_base=True,
        joints=[Joint(name=n) for n in JOINTS],
        end_effectors=[EndEffector(name=f"{s}_hand", joints=HAND_JOINTS[i * 7:i * 7 + 7])
                       for i, s in enumerate(("left", "right"))],
        cameras=[Camera(name=CAMERA, width=IMAGE_W, height=IMAGE_H)],
    )


def to_command(action: Action, hands: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """``(token float64[64], hand targets float64[14])`` from an Action.

    ``hands`` are kept when the action gives no ``joint_target``. Raises
    ``ValueError`` on a wrong mode or misshapen, non-finite values.
    """
    if action.parts or action.mode != ControlMode.MOTION_LATENT or action.latent is None:
        raise ValueError("a humanoiddojo action is MOTION_LATENT with latent (the 64-D "
                         "SONIC token) and optional joint_target (14 hand joints)")
    if action.joint_names is not None and list(action.joint_names) != HAND_JOINTS:
        raise ValueError(f"joint_target is the 14 hand joints in HAND_JOINTS order, got "
                         f"joint_names {action.joint_names}")
    token = np.asarray(action.latent, dtype=np.float64).reshape(-1)
    if token.shape != (TOKEN_DIM,) or not np.all(np.isfinite(token)):
        raise ValueError(f"latent must be {TOKEN_DIM} finite values, got shape {token.shape}")
    if action.joint_target is None:
        return token, np.asarray(hands, dtype=np.float64)
    target = np.asarray(action.joint_target, dtype=np.float64).reshape(-1)
    if target.shape != (HAND_DIM,) or not np.all(np.isfinite(target)):
        raise ValueError(f"joint_target must be {HAND_DIM} finite hand targets, got shape "
                         f"{target.shape}")
    return token, target


# ------------------------------------------------------------------ installation


def read_json(path: Path) -> Any:
    return json.loads(Path(path).read_text())


def resolve_install(config: str | None, root: str | None) -> SimpleNamespace:
    """The upstream checkout and its local evaluation config, checked.

    ``config``: upstream's ``evaluation-config.json`` (written by its
    ``evaluate.py configure``), else ``$HUMANOIDDOJO_EVAL_CONFIG``, else
    ``<root>/runs/evaluation-config.json``. ``root``: the HumanoidDojo checkout,
    else ``$HUMANOIDDOJO_ROOT``.
    """
    value = root or os.environ.get("HUMANOIDDOJO_ROOT")
    if not value:
        raise RuntimeError("set the HumanoidDojo checkout with -o root=<path> or "
                           "$HUMANOIDDOJO_ROOT")
    repo = Path(value).expanduser().resolve()
    if not (repo / "portable/evaluation/stage_observer.py").is_file():
        raise RuntimeError(f"{repo} is not a HumanoidDojo checkout "
                           "(no portable/evaluation/stage_observer.py)")
    cfg = Path(config or os.environ.get("HUMANOIDDOJO_EVAL_CONFIG")
               or repo / "runs/evaluation-config.json").expanduser()
    if not cfg.is_file():
        raise RuntimeError(f"no HumanoidDojo evaluation config at {cfg}; run upstream's "
                           "`evaluate.py configure` (docs/benchmarks/humanoiddojo.md)")
    local = read_json(cfg)
    reference = Path(local["reference_runtime"]) / "runtime/xr1-741"
    workspace = Path(local["workspace"])
    for path in (reference / "deployment/config.json", workspace / "assets-manifest.json"):
        if not path.is_file():
            raise RuntimeError(f"{path} is missing; install the runtime and run upstream's "
                               "`evaluate.py prepare` (docs/benchmarks/humanoiddojo.md)")
    return SimpleNamespace(repo=repo, local=local, reference=reference, workspace=workspace,
                           service=reference / "active/releases" / RELEASE,
                           capture=read_json(reference / "deployment/config.json"),
                           assets=read_json(workspace / "assets-manifest.json"))


def load_upstream(install: SimpleNamespace) -> SimpleNamespace:
    """Upstream's simulation modules, on the paths its simulation worker uses."""
    import importlib

    config = install.capture
    for path in reversed([str(install.service), config["batch_dir"], config["scoring_dir"],
                          config["humanoidbench_dir"], config["controller_dir"]]):
        if path not in sys.path:
            sys.path.insert(0, path)
    os.environ.setdefault("MUJOCO_GL", "disable")
    names = ("native_worker", "outcome_monitor", "terminal_monitor", "simulation_visibility",
             "scene_queue",
             "camera_profile", "g1_humanoidbench_bridge", "sonic_policy_backend")
    up = SimpleNamespace(**{n: importlib.import_module(n) for n in names})
    up.mujoco = importlib.import_module("mujoco")
    spec = importlib.util.spec_from_file_location(
        "humanoiddojo_stage_observer", install.repo / "portable/evaluation/stage_observer.py")
    up.stage_observer = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(up.stage_observer)
    # Phase evidence (PS) wraps the outcome monitor, as the simulation worker does.
    up.restore_stage = up.stage_observer.install_outcome_tap(up.outcome_monitor,
                                                             config["scoring_dir"])
    return up


class RenderServer:
    """Upstream's Isaac render server (``renderer_worker.py``) in its own interpreter."""

    def __init__(self, install: SimpleNamespace, output: Path, timeout_s: float = 900.0):
        local = install.local
        self.alias = Path(tempfile.mkdtemp(prefix="dojo-"))  # unix sockets: ~108 bytes
        self.socket = self.alias / "figure.sock"
        output.mkdir(parents=True, exist_ok=True)
        request = {"service_dir": str(install.service), "scene_bundle": local["scene_bundle"],
                       "gpu": local.get("gpu", 0), "batch_dir": install.capture["batch_dir"],
                       "assets_manifest": str(install.workspace / "assets-manifest.json"),
                       "render_socket": str(self.socket), "renderer_output": str(output)}
        (output / "request.json").write_text(json.dumps(request, indent=2))
        env = dict(os.environ, OMNI_KIT_ACCEPT_EULA="YES", MUJOCO_GL="disable",
                   PYTHONUNBUFFERED="1", XDG_CACHE_HOME=str(install.workspace / "cache"))
        for key in ("PYTHONPATH", "LD_PRELOAD", "LD_LIBRARY_PATH", "PYOPENGL_PLATFORM"):
            env.pop(key, None)
        self.log = (output / "renderer.log").open("w")
        self.process = subprocess.Popen(
            [local["isaac_python"], "-I", "-B",
             str(install.repo / "portable/evaluation/renderer_worker.py"),
             "--request", str(output / "request.json")],
            env=env, start_new_session=True, stdout=self.log, stderr=subprocess.STDOUT)
        deadline = time.monotonic() + timeout_s
        while not self.socket.is_socket():
            if self.process.poll() is not None:
                self.close()
                raise RuntimeError(f"the Isaac renderer exited; see {output / 'renderer.log'}")
            if time.monotonic() > deadline:
                self.close()
                raise TimeoutError(f"the Isaac renderer did not start in {timeout_s:.0f} s")
            time.sleep(0.5)

    def close(self) -> None:
        if self.process.poll() is None:
            self.process.terminate()
            try:
                self.process.wait(timeout=30)
            except subprocess.TimeoutExpired:
                self.process.kill()
                self.process.wait()
        self.log.close()
        shutil.rmtree(self.alias, ignore_errors=True)


_SERVER: RenderServer | None = None


def render_server(install: SimpleNamespace, output: Path) -> RenderServer:
    """The process's one render server; it switches scenes per registered task."""
    global _SERVER
    if _SERVER is None or _SERVER.process.poll() is not None:
        _SERVER = RenderServer(install, output / "renderer")
        atexit.register(_SERVER.close)
    os.environ["GUOBENCH_RENDER_SOCKET"] = str(_SERVER.socket)
    return _SERVER


# ------------------------------------------------------------------------- robot


@register_body("humanoiddojo")
class HumanoidDojoRobot(Robot):
    """Drive one HumanoidDojo Main task through the Robot interface.

    See the module docstring for the episode, the observation and the action.

    Args:
        task: the public task ID, e.g. ``"H04"``.
        runtime_task: the ID upstream's runtime keys on (``"H07"`` for public ``H04``).
        prompt: the task's instruction.
        init: ``"bank"`` (default; ``seed`` indexes the fixed initial-state bank) or
            ``"fresh"`` (a new spatial randomization seeded by ``seed``).
        renderer: ``"isaac"`` (default) or ``"none"`` (no images).
        config: upstream's ``evaluation-config.json``; see :func:`resolve_install`.
        root: the HumanoidDojo checkout; ``$HUMANOIDDOJO_ROOT`` when ``None``.
        output: where each episode's evidence goes (outcome stream, phase events);
            a temporary directory when ``None``.
        max_control_steps: the deadline the outcome rules see (default 9000).
    """

    simulated = True
    action_modes = (ControlMode.MOTION_LATENT,)

    def __init__(self, task: str, runtime_task: str, prompt: str = "", init: str = "bank",
                 renderer: str = "isaac", config: str | None = None, root: str | None = None,
                 output: str | None = None, max_control_steps: int = MAX_CONTROL_STEPS) -> None:
        if init not in INIT_MODES:
            raise ValueError(f"init must be one of {INIT_MODES}, got {init!r}")
        if renderer not in RENDERERS:
            raise ValueError(f"renderer must be one of {RENDERERS}, got {renderer!r}")
        self.task_id, self.runtime_task, self.instruction = task, runtime_task, prompt
        self.init, self.renderer = init, renderer
        self.config, self.root, self.output = config, root, output
        self.max_control_steps = int(max_control_steps)
        self._embodiment = humanoiddojo_embodiment()
        self._install: SimpleNamespace | None = None
        self._up: SimpleNamespace | None = None
        self._output: Path | None = None
        self._episodes = 0
        self._clear()

    def _clear(self) -> None:
        self._env: Any = None
        self._adapter: Any = None
        self._controller: Any = None
        self._camera: Any = None
        self._terminal: Any = None
        self._held: tuple[np.ndarray, np.ndarray] | None = None
        self._rgb: tuple[float, np.ndarray] | None = None
        self._closed = True
        self.episode_dir: Path | None = None
        self.sample_seed: int | None = None
        self.steps = 0
        self.reward, self.success, self.done = 0.0, False, False
        self.reason: str | None = None
        self.sim_fault: str | None = None
        self.outcome: dict[str, Any] | None = None
        self.stage: dict[str, Any] | None = None

    @property
    def embodiment(self) -> Embodiment:
        return self._embodiment

    def now(self) -> float:
        """Simulated seconds since the start state was restored (stance included)."""
        return 0.0 if self._env is None else float(self._env.data.time)

    # ------------------------------------------------------------- lifecycle

    def connect(self) -> None:
        if self._up is not None:
            return
        install = resolve_install(self.config, self.root)
        if self.runtime_task not in install.assets["tasks"]:
            raise RuntimeError(f"task {self.task_id} (runtime {self.runtime_task}) is not "
                               "prepared; run upstream's `evaluate.py prepare --tasks "
                               f"{self.task_id}`")
        try:
            up = load_upstream(install)
        except ImportError as exc:
            raise ImportError(MISSING) from exc
        base = (Path(self.output).expanduser() if self.output
                else Path(tempfile.mkdtemp(prefix="hibench-humanoiddojo-")))
        base.mkdir(parents=True, exist_ok=True)
        if self.renderer == "isaac":
            render_server(install, base)
        self._install, self._up, self._output = install, up, base.resolve()

    def _case(self, seed: int, folder: Path) -> tuple[dict, int]:
        """The task's asset entry (a copy) and the index of the start state in its ``cases``."""
        asset = copy.deepcopy(self._install.assets["tasks"][self.runtime_task])
        if self.init == "bank":
            if not 0 <= seed < len(asset["cases"]):
                raise ValueError(f"seed must index the {len(asset['cases'])}-state initial "
                                 f"bank of {self.task_id}, got {seed}")
            return asset, seed
        # upstream evaluate.run_case + random_start.generate, kept inside ``folder``
        evaluation = str(self._install.repo / "portable/evaluation")
        if evaluation not in sys.path:
            sys.path.append(evaluation)
        from random_start import generate

        asset["cases"] = []
        manifest = folder / "assets-manifest.json"
        manifest.write_text(json.dumps({"protocol": self._install.assets.get("protocol"),
                                            "tasks": {self.runtime_task: asset}}))
        (folder / "provenance.json").write_text("{}")
        generate({"assets_manifest": str(manifest), "internal_task": self.runtime_task,
                      "run_dir": str(folder), "random_seed": seed}, self._install.capture)
        return read_json(manifest)["tasks"][self.runtime_task], 0

    def reset(self, seed: int | None = None) -> None:
        """Restore the start state, stand 2 s under SONIC, start the outcome monitor."""
        if self._up is None:
            raise RuntimeError("HumanoidDojoRobot.connect() must be called before reset().")
        self._close_episode("manual")
        self._release()
        self._clear()
        seed = 0 if seed is None else int(seed)
        self._episodes += 1
        folder = self._output / f"{self.task_id}-{self._episodes:04d}-seed{seed}"
        shutil.rmtree(folder, ignore_errors=True)
        folder.mkdir(parents=True)
        self.episode_dir = folder
        try:
            self._start(seed, folder)
        except Exception as exc:  # noqa: BLE001 -- an invalid start ends this episode
            self._end_with_fault(exc)

    def _start(self, seed: int, folder: Path) -> None:
        """upstream collect_trial.collect, up to the first policy call."""
        up, capture = self._up, self._install.capture
        asset, trial = self._case(seed, folder)
        case = asset["cases"][trial]
        master = seed if self.init == "fresh" else int(capture["master_seed"])
        self.sample_seed = case_seed(master, self.runtime_task, trial)
        identity = {"checkpoint": "hibench", "task": self.runtime_task, "trial": trial,
                        "seed": self.sample_seed, "checkpoint_sha256": None, "smoke_test": False,
                        "max_control_steps": self.max_control_steps, "formal_denominator": 0}
        (folder / "episode_manifest.json").write_text(json.dumps(dict(
            identity, control_hz=CONTROL_HZ, physics_dt=CONTROL_DT / SUBSTEPS,
            ruleset=up.scene_queue.RULE_ID, initial_sha256=case["sha256"],
            model_sha256=asset["model_sha256"], policy_prompt=asset["prompt"])))
        sonic_root = Path(capture["sonic_root"])
        self._closed = False
        env = self._env = up.native_worker.load_environment(asset)
        adapter = self._adapter = up.g1_humanoidbench_bridge.SonicAdapter(env, sonic_root)
        up.native_worker.restore(env, adapter, case)
        visibility = up.simulation_visibility.apply_live_visibility(env.model, up.mujoco,
                                                                     self.runtime_task)
        (folder / "live-visibility.json").write_text(json.dumps(visibility))
        camera = capture.get("camera_overrides", {}).get(self.runtime_task)
        if camera:
            up.camera_profile.apply_camera(env, camera)
        encoder = up.sonic_policy_backend.SonicMotionEncoder(sonic_root=sonic_root)
        controller = self._controller = up.sonic_policy_backend.SonicPolicyBackend(
            env.model, env.data, adapter, sonic_root=sonic_root)
        if self.renderer == "isaac":
            from shared_renderer import SharedObservation

            settings = {**capture["rendering"], "task_id": self.runtime_task,
                        "save_observations": False}
            self._camera = SharedObservation(env, settings, folder)
        # SONIC stance: 100 control steps holding the restored pose (not scored)
        pose = env.data.qpos[adapter.qa].copy()
        q = np.tile(pose[:29], (10, 1))
        dq = np.zeros_like(q)
        root_quat = slice(adapter.rootqa + 3, adapter.rootqa + 7)
        quats = np.tile(env.data.qpos[root_quat], (10, 1))
        encoder.reset_heading(quats[0], quats[0])
        controller.history.clear()
        controller.last_action[:] = 0
        controller.policy_ticks = 0
        controller.previous_time = None
        self._physics_step = env.step  # the monitor observes each one once it runs
        env.step = self._observed_step
        token = None
        for _ in range(SETTLE_STEPS):
            token, _ = encoder.encode_g1(q, dq, quats, env.data.qpos[root_quat], playing=False)
            command, _ = controller.step(token, pose[29:])
            for _ in range(SUBSTEPS):
                adapter.apply_command(command)
                env.step()
                adapter.check()
        encoder.close()
        self._held = (np.asarray(token, dtype=np.float64), pose[29:].astype(np.float64))
        evidence = read_json(case["manifest"])
        self._terminal = up.outcome_monitor.OutcomeMonitor(env, folder, identity, evidence,
                                                           asset)
        try:
            self._terminal.check()
        except up.terminal_monitor.EpisodeTerminal as exc:
            self._terminate(exc)

    def _observed_step(self) -> None:
        """upstream collect's wrapped ``env.step``: physics, then the monitor."""
        self._physics_step()
        if self._terminal is not None:
            self._terminal.capture_step()

    # --------------------------------------------------------------- observe

    def _image(self) -> np.ndarray | None:
        """The Isaac frame of the current state, rendered once per simulated time."""
        if self._camera is None:
            return None
        at = float(self._env.data.time)
        if self._rgb is None or self._rgb[0] != at:
            self._rgb = (at, np.ascontiguousarray(self._camera.rgb(), dtype=np.uint8))
        return self._rgb[1]

    def get_observation(self) -> Observation:
        if self._env is None:
            raise RuntimeError("HumanoidDojoRobot.reset() must be called before "
                               "get_observation().")
        env, adapter = self._env, self._adapter
        qpos, qvel = env.data.qpos, env.data.qvel
        root_quat = qpos[adapter.rootqa + 3:adapter.rootqa + 7]
        gravity = self._up.sonic_policy_backend.native_gravity_direction(root_quat)
        images = {}
        if not self.done:
            rgb = self._image()
            if rgb is not None:
                images[CAMERA] = rgb
        return Observation(
            joint_pos=np.asarray(qpos[adapter.qa], dtype=np.float32),
            joint_vel=np.asarray(qvel[adapter.va], dtype=np.float32),
            base_position=np.asarray(qpos[adapter.rootqa:adapter.rootqa + 3], dtype=np.float32),
            base_orientation=np.asarray(root_quat[[1, 2, 3, 0]], dtype=np.float32),
            base_angular_velocity=np.asarray(qvel[adapter.rootva + 3:adapter.rootva + 6],
                                             dtype=np.float32),
            base_frame="world",
            images=images,
            instruction=self.instruction,
            extra={"gravity_direction": np.asarray(gravity, dtype=np.float32),
                   "sample_seed": self.sample_seed},
        )

    # --------------------------------------------------------------- command

    def hold(self) -> None:
        """Keep the held command (after a reset: the stance's standing token and pose)."""

    def _send_action(self, action: Action) -> None:
        if self._env is None:
            raise RuntimeError("HumanoidDojoRobot.reset() must be called before send_action().")
        token, hands = to_command(action, self._held[1])
        self._held = (token, hands)
        self._tick(token, hands)

    def _idle_step(self) -> None:
        """One control step under the held command."""
        if self._env is not None and self._held is not None:
            self._tick(*self._held)

    def _tick(self, token: np.ndarray, hands: np.ndarray) -> None:
        """upstream collect: one row of the action chunk, 10 physics steps of 2 ms."""
        if self.done:
            return
        env, adapter = self._env, self._adapter
        try:
            command, _ = self._controller.step(token, hands)
            for _ in range(SUBSTEPS):
                adapter.apply_command(command)
                env.step()
                if not all(np.isfinite(v).all() for v in (env.data.qpos, env.data.qvel,
                                                          env.data.ctrl)):
                    raise RuntimeError("Nonfinite MuJoCo state")
        except self._up.terminal_monitor.EpisodeTerminal as exc:
            self.steps += 1
            self._terminate(exc)
            return
        except Exception as exc:  # noqa: BLE001 -- a sim fault ends this episode
            self._end_with_fault(exc)
            return
        self.steps += 1

    def _terminate(self, exc: Any) -> None:
        """The monitor reached SUCCESS, FAILURE or INVALID; close it now."""
        self.done = True
        self.reason = exc.reason
        self._close_episode("manual")

    def _end_with_fault(self, exc: Exception) -> None:
        self.sim_fault = f"{type(exc).__name__}: {exc}"
        self.done, self.reason = True, "sim_fault"
        self._close_episode("system_error")

    # ----------------------------------------------------------------- close

    def finish_episode(self, budget_spent: bool) -> dict[str, Any] | None:
        """Close the episode as upstream does and return the outcome.

        ``deadline`` when the step budget is spent (``budget_spent``, or
        ``max_control_steps`` steps ran), else ``manual``; a terminal verdict
        reached earlier is kept. Idempotent: a policy's ``disconnect`` or the next
        ``reset`` closes an open episode the same way.
        """
        self._close_episode("deadline" if budget_spent else "manual")
        return self.outcome

    def _close_episode(self, reason: str) -> None:
        if self._closed:
            return
        self._closed = True
        if reason == "manual" and self.steps >= self.max_control_steps:
            reason = "deadline"  # upstream: the scored steps reached the limit
        terminal, self._terminal = self._terminal, None
        if terminal is not None:
            self.outcome = terminal.close(reason)
            status = self.outcome["status"]
            self.success = status == "SUCCESS"
            self.reward = 1.0 if self.success else 0.0
            self.reason = self.reason or f"outcome_{status.lower()}"
        path = self.episode_dir / "stage-score.json" if self.episode_dir else None
        if path is not None and path.is_file():
            self.stage = read_json(path)

    @property
    def outcome_status(self) -> str | None:
        """Upstream's verdict: SUCCESS, FAILURE, INVALID or REVIEW; None while running."""
        return None if self.outcome is None else self.outcome["status"]

    @property
    def phase_score(self) -> float | None:
        """PS in [0, 100]: the budgets of the completed phases, from the phase observer."""
        snapshot = (self.stage or {}).get("runtime_snapshot") or {}
        score = snapshot.get("process_score")
        return None if score is None else float(score)

    def _release(self) -> None:
        camera, self._camera = self._camera, None
        env, self._env = self._env, None
        if camera is not None:
            camera.close()
        if env is not None:
            env.close()

    def set_gains(self, kp: Any, kd: Any) -> None:
        pass

    def disconnect(self) -> None:
        try:
            self._close_episode("manual")
        finally:
            self._release()
            self._controller = self._adapter = None
