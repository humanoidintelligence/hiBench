"""``robocasa``: the 24 RoboCasa GR-1 tabletop tasks (Fourier GR-1, arms + waist + hands).

Protocol, following NVIDIA's GR00T RoboCasa eval, which the published GR00T
numbers come from (Isaac-GR00T ``examples/RoboCasa/README.md``: ``--max_episode_steps
720 --n_episodes 50``; loop in ``gr00t/eval/simulation.py``), and the old hiRobot
``scripts/eval_robocasa.py`` (commit ``d6e1edd^``) that ran it through hiRobot:

* tasks: the 24 ``gr1_unified/*_GR1ArmsAndWaistFourierHands_Env`` tasks
  (:mod:`.tasks`), 6 ``pnp_close`` and 18 ``posttrain``;
* trials: 50 per task; trial ``k`` uses env seed ``k`` (``seed_mode=trial``, see
  the driver);
* step budget: 720 env steps at 20 Hz (36 s); the env's own horizon (1000)
  is not used;
* an episode ends as soon as the env reports success (``reward > 0``).

GR00T's eval runs 16-step action chunks and executes 8 of them per query
(``n_action_steps``); that is the policy's business here, not the benchmark's.

Options (``hibench run robocasa -o key=value``):

* ``task_names``: comma-separated task names to keep (default: all 24);
  ``--tasks`` selects by id as usual;
* ``trials``: episodes per task (50);
* ``max_steps``: step budget (720);
* ``seed_mode``: ``trial`` (default; the trial seed alone fixes the scene) or
  ``groot`` (the GR00T eval's seeding: one seed at env build, the scene then
  depends on run order; only for comparing with published GR00T numbers, and
  a resumed or split run does not reproduce it).
"""

from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

from hirobot import Robot

from hibench.benchmark import Benchmark
from hibench.benchmarks.robocasa.driver import SEED_MODES
from hibench.benchmarks.robocasa.tasks import TASKS, env_id
from hibench.registry import register_benchmark
from hibench.types import Task

#: Episodes per task in the reference eval.
TRIALS = 50

#: Env steps per episode in the reference eval (``--max_episode_steps 720``).
MAX_STEPS = 720

#: The robot config the driver is built from.
CONFIG = Path(__file__).with_name("robocasa_gr1.yaml")


@register_benchmark("robocasa")
class RoboCasaBenchmark(Benchmark):
    """RoboCasa GR-1 tabletop; options ``task_names``, ``trials``, ``max_steps``, ``seed_mode``."""

    version = 1
    report_groups = ("category",)

    def __init__(self, **options: Any) -> None:
        super().__init__(**options)
        # Recorded in the run spec even when left at its default, so a groot-seeded
        # run never pools with a trial-seeded one.
        self.options.setdefault("seed_mode", "trial")
        self.seed_mode = str(self.options["seed_mode"])
        if self.seed_mode not in SEED_MODES:
            raise ValueError(f"seed_mode must be one of {SEED_MODES}, got {self.seed_mode!r}")
        names = [n for n, _, _ in TASKS]
        wanted = self.options.get("task_names")
        if wanted:
            keep = [w.strip() for w in str(wanted).split(",") if w.strip()]
            unknown = sorted(set(keep) - set(names))
            if unknown:
                raise ValueError(f"unknown RoboCasa task(s) {unknown}; see 'hibench tasks robocasa'")
            self._keep = set(keep)
        else:
            self._keep = set(names)

    def tasks(self) -> list[Task]:
        trials = int(self.options.get("trials", TRIALS))
        max_steps = int(self.options.get("max_steps", MAX_STEPS))
        return [
            Task(i, name, instruction, max_steps=max_steps, trials=trials,
                 tags={"category": category, "scale": "L2", "interface": "position"})
            for i, (name, category, instruction) in enumerate(TASKS)
            if name in self._keep
        ]

    def episode_seed(self, task: Task, trial: int) -> int:
        """The trial index (ignored by the driver in ``seed_mode=groot``)."""
        return trial

    def metrics(self) -> dict[str, bool]:
        return {"sim_fault": False}

    def episode_metrics(self, robot: Robot, task: Task, ended: str) -> dict[str, float]:
        """``sim_fault``: 1 when the simulator raised and ended the episode (a failure)."""
        return {"sim_fault": float(getattr(robot, "sim_fault", None) is not None)}

    def make_robot(self, task: Task) -> Robot:
        import hirobot
        import yaml

        config = yaml.safe_load(CONFIG.read_text())
        driver = {"env_name": env_id(task.name), "seed_mode": self.seed_mode}
        return hirobot.make_robot(copy.deepcopy(config), overrides={"body": {"driver": driver}})
