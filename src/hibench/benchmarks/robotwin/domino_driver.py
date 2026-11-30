"""DOMINO simulator driver: one DOMINO dynamic task (a RoboTwin 2.0 fork) as a hiRobot robot.

Reproduces the environment side of DOMINO's fixed-episode eval
(``script/eval_policy.py`` at commit ``9c94f2d3``, ``eval_policy`` with
``--episode_manifest``, lines 254-469). Everything :class:`RoboTwinRobot` documents
holds (actions, observations, step and time semantics); on top of it:

* Episodes come from a DOMINO episode manifest (``script/screen_episodes.py``): the
  seed, the instruction placeholders and the moving object's saved motion. ``reset``
  runs ``setup_demo``, restores the saved motion, draws the instruction the way
  DOMINO does (``np.random.choice`` over ``generate_episode_descriptions(..., 100)``
  of the chosen kind, from the RNG state ``setup_demo`` leaves), then starts the
  motion (``init_dynamic_motion_for_eval``). A manifest entry whose motion cannot
  start raises, as DOMINO does in manifest mode.
* After every action, the checks DOMINO's loop makes after every policy call, in
  its order: the lift check (a task whose dynamic config has ``check_z_threshold``
  must lift the object that far, or its success is a failure,
  ``fail_reason = "object_not_lifted"``); success; gripper contact stops the
  object (unless the task sets ``stop_on_contact: False``); while the object still
  moves, leaving the table bounds fails the episode (``"out_of_bounds"``); and the
  env's ``eval_fail``. DOMINO checks once per policy call, which may cover several
  actions; hiBench checks after each action, the same when a policy sends one
  action per call.
* :meth:`episode_scores` returns DOMINO's Manipulation Score and route completion
  (0-100) from DOMINO's own ``EvalMetricsTracker`` (``script/eval_metrics.py``).
* Between episodes ``close_env`` then ``release_episode_resources``, as DOMINO does.

DOMINO's ``script/`` and ``description/utils/`` modules are loaded from the
checkout in :meth:`connect`; the checkout is ``root`` or ``$DOMINO_ROOT``.
"""

from __future__ import annotations

import importlib.util
import pickle
from copy import deepcopy
from pathlib import Path
from typing import Any

import numpy as np

from hibench.benchmarks.robotwin.driver import RoboTwinRobot

#: Manifest format DOMINO writes (``episode_manifest.MANIFEST_FORMAT_VERSION``).
MANIFEST_FORMAT_VERSION = 1

#: Manifest metadata that must match the resolved args (DOMINO's ``validate_against``).
_CHECKED_KEYS = ("task_name", "task_config", "embodiment", "use_dynamic", "dynamic_level",
                 "dynamic_coefficient")


def load_manifest(path: str | Path) -> dict[str, Any]:
    """Read a DOMINO episode manifest (``seed<N>.pkl``): metadata, entries, rejected.

    Unpickles the file: only load manifests you made or trust.
    """
    with open(path, "rb") as f:
        payload = pickle.load(f)
    version = payload.get("metadata", {}).get("format_version")
    if version != MANIFEST_FORMAT_VERSION:
        raise ValueError(f"{path}: manifest format {version!r}, expected "
                         f"{MANIFEST_FORMAT_VERSION}")
    return payload


def check_manifest(metadata: dict[str, Any], args: dict[str, Any]) -> None:
    """Raise if the manifest was screened under other settings than ``args``."""
    current = {k: args.get(k) for k in _CHECKED_KEYS}
    current["use_dynamic"] = args.get("use_dynamic", False)
    bad = [f"{k}: manifest={metadata.get(k)!r}, config={v!r}"
           for k, v in current.items() if metadata.get(k) != v]
    if bad:
        raise ValueError("episode manifest does not match the task config:\n  " + "\n  ".join(bad))


def _load_module(name: str, path: Path) -> Any:
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class DominoRobot(RoboTwinRobot):
    """Drive one DOMINO task through the Robot interface, on a fixed episode manifest.

    Args:
        task_name: DOMINO task, e.g. ``"adjust_bottle"``.
        task_config: ``demo_clean_dynamic`` (Easy) or ``demo_random_dynamic`` (Hard).
        manifest: Path of the task's manifest pickle.
        seeds: The seeds the benchmark expects, in order (from the manifest's JSON
            summary); ``connect`` checks the pickle's entries start with them.
        instruction_kind: ``"unseen"`` (DOMINO's eval default) or ``"seen"``.
        root: DOMINO checkout; ``$DOMINO_ROOT`` when ``None``.
    """

    config_dir = "task_config"
    root_env = "DOMINO_ROOT"
    missing_message = (
        "The domino benchmark needs DOMINO, SAPIEN 3.0.0b1 and torch; install "
        "hibench[robotwin] in its own environment (see docs/benchmarks/robotwin.md).")

    def __init__(self, task_name: str, task_config: str, manifest: str | Path,
                 seeds: list[int], instruction_kind: str = "unseen",
                 root: str | None = None) -> None:
        super().__init__(task_name, task_config, episodes=[(s, "") for s in seeds], root=root)
        if instruction_kind not in ("seen", "unseen"):
            raise ValueError(f"instruction_kind must be 'seen' or 'unseen', got {instruction_kind!r}")
        self.manifest_path = Path(manifest)
        self.instruction_kind = instruction_kind
        self.fail_reason: str | None = None
        self._entries: list[dict[str, Any]] = []
        self._describe: Any = None
        self._tracker_cls: Any = None
        self._tracker: Any = None
        self._lift: tuple[Any, float, float] | None = None  # (actor, start z, threshold)
        self._lifted = False
        self._stop_on_contact = True
        self._seed: int | None = None
        self._scores: dict[str, float] | None = None

    # ------------------------------------------------------------- lifecycle

    def _load_args(self) -> dict[str, Any]:
        args = super()._load_args()
        root = self._root
        assert root is not None
        metrics = root / "script" / "eval_metrics.py"
        if not metrics.is_file():
            raise RuntimeError(f"{root} is not a DOMINO checkout (no script/eval_metrics.py)")
        payload = load_manifest(self.manifest_path)
        check_manifest(payload["metadata"], args)
        self._entries = payload["entries"]
        got = [int(e["seed"]) for e in self._entries[: len(self.episodes)]]
        want = [s for s, _ in self.episodes]
        if got != want:
            raise ValueError(f"{self.manifest_path}: entries {got} do not match its summary {want}")
        self._load_upstream(root)
        return args

    def _load_upstream(self, root: Path) -> None:
        """DOMINO's instruction generator and metrics tracker, loaded from the checkout."""
        self._describe = _load_module(
            "_domino_episode_instructions",
            root / "description" / "utils" / "generate_episode_instructions.py",
        ).generate_episode_descriptions
        self._tracker_cls = _load_module(
            "_domino_eval_metrics", root / "script" / "eval_metrics.py").EvalMetricsTracker

    def _episode(self, seed: int | None) -> tuple[int, int, str]:
        index, seed, instruction = super()._episode(seed)
        if not any(s == seed for s, _ in self.episodes):
            raise ValueError(f"seed {seed} is not in the episode manifest {self.manifest_path}")
        return index, seed, instruction

    def _start_episode(self, index: int, instruction: str) -> str:
        env, entry = self._env, self._entries[index]
        self._seed = int(entry["seed"])
        self.fail_reason, self._scores, self._lifted = None, None, False
        if entry["dynamic_motion_info"] is not None:
            env._saved_dynamic_motion_info = deepcopy(entry["dynamic_motion_info"])
        texts = self._describe(self.task_name, [entry["episode_info"]["info"]], 100)
        instruction = str(np.random.choice(texts[0][self.instruction_kind]))
        env.set_instruction(instruction=instruction)
        dynamic = bool(self._args and self._args.get("use_dynamic", False))
        if dynamic and not env.init_dynamic_motion_for_eval():
            raise RuntimeError(
                f"{self.task_name} seed {self._seed}: the dynamic motion did not start; the "
                f"manifest entries are validated when screened, so this checkout differs "
                f"from the one that made {self.manifest_path}")
        config = getattr(env, "get_dynamic_motion_config", lambda: None)() or {}
        self._lift = None
        if "check_z_threshold" in config:
            actor = config.get("check_z_actor", config["target_actor"])
            self._lift = (actor, float(actor.get_pose().p[2]), float(config["check_z_threshold"]))
        self._stop_on_contact = bool(config.get("stop_on_contact", True))
        self._tracker = self._tracker_cls(env, self._args)
        self._tracker.on_episode_start()
        env._metrics_tracker = self._tracker
        return instruction

    def _end_episode(self) -> None:
        self._scores = self.episode_scores()
        if self._env is not None:
            self._env._metrics_tracker = None
        self._tracker = None

    def _close_episode(self) -> None:
        live = self._live
        super()._close_episode()
        if live:
            self._env.release_episode_resources()

    def disconnect(self) -> None:
        env, live = self._env, self._live
        super().disconnect()
        if env is not None and live:
            env.release_episode_resources()

    # --------------------------------------------------------------- command

    def _after_action(self) -> bool:
        env = self._env
        if self._lift is not None and not self._lifted:
            actor, start_z, threshold = self._lift
            self._lifted = float(actor.get_pose().p[2]) - start_z > threshold
        if env.eval_success:
            if self._lift is not None and not self._lifted:
                self.success, self.fail_reason = False, "object_not_lifted"
            return True
        if self._args and self._args.get("use_dynamic", False):
            if self._stop_on_contact and env.check_gripper_contact_dynamic_object():
                env.stop_dynamic_object_motion()
            if (not getattr(env, "_dynamic_object_stopped", False)
                    and not env.check_dynamic_object_boundary()):
                env.eval_fail = True
                self.fail_reason = "out_of_bounds"
                if self._tracker is not None:
                    self._tracker.record_out_of_bounds()
                return True
        if env.eval_fail:
            self.fail_reason = "eval_fail"
            return True
        return False

    # --------------------------------------------------------------- scores

    def episode_scores(self) -> dict[str, float]:
        """DOMINO's ``manipulation_score`` and ``route_completion`` (0-100) for this episode.

        Measured from the tracker while the episode is set up; kept when the episode is
        closed (``reset`` of the next one, or ``disconnect``). An episode that never
        started scores 0.
        """
        if self._tracker is not None:
            m = self._tracker.get_episode_metrics(self.success, self.fail_reason, seed=self._seed)
            return {"manipulation_score": float(m.manipulation_score),
                    "route_completion": float(m.route_completion)}
        return dict(self._scores or {"manipulation_score": 0.0, "route_completion": 0.0})
