"""``humanoiddojo``: HumanoidDojo Main's 40 G1 whole-body tasks, MuJoCo physics, Isaac-rendered.

Protocol, following HumanoidDojo at upstream ``93aa863`` (paper protocol, README
"Benchmark protocol"; the XR1-741 runtime's ``collect_trial.collect``):

* tasks: the 40 Main tasks in four scenes (Apartment, Office, Retail,
  Industry), each with its public ID, its runtime ID and prompt (:mod:`.tasks`);
* trials: 20 per task, trial ``k`` on state ``k`` of the task's fixed
  initial-state bank (the reset seed is ``k``);
* start: 2 s of SONIC standing (100 control steps) before the first
  observation, then the outcome monitor starts; the stance is not scored;
* step budget: 9000 control steps at 50 Hz (180 s), upstream's deadline;
* success: upstream's terminal outcome rules (``outcome_rules_v1``) say
  ``SUCCESS``; the deadline without one is ``FAILURE``. ``INVALID`` (an
  invalid start, binding or system error) and ``REVIEW`` (stopped before the
  deadline, or a rule left unresolved) also count as not successful and are
  in the metrics ``invalid`` / ``review``;
* metric ``ps``: the phase score (PS, 0-100), the summed budgets of the
  task's phases the phase observer saw completed, reported next to success.

Options (``hibench run humanoiddojo -o key=value``):

* ``trials``: bank states per task (default 20);
* ``max_steps``: one control-step budget for every task (default 9000);
* ``init``: ``bank`` (default) or ``fresh`` (a new spatial randomization per
  episode, seeded by the trial; upstream's ``evaluate.py run`` default, not the
  paper protocol);
* ``renderer``: ``isaac`` (default) or ``none`` (no images; physics checks only);
* ``root``: the HumanoidDojo checkout (default ``$HUMANOIDDOJO_ROOT``);
* ``config``: upstream's ``evaluation-config.json`` (default
  ``$HUMANOIDDOJO_EVAL_CONFIG``, else ``<root>/runs/evaluation-config.json``);
* ``output``: where per-episode evidence goes (default a temporary directory).
"""

from __future__ import annotations

from typing import Any

from hibench.benchmark import Benchmark
from hibench.benchmarks.humanoiddojo.driver import (
    BANK_SIZE,
    INIT_MODES,
    MAX_CONTROL_STEPS,
    RENDERERS,
)
from hibench.benchmarks.humanoiddojo.tasks import TASKS
from hibench.registry import register_benchmark
from hibench.types import Task


@register_benchmark("humanoiddojo")
class HumanoidDojoBenchmark(Benchmark):
    """HumanoidDojo Main: Unitree G1 with Dex3 hands under SONIC, 40 tasks in four scenes.

    Options ``trials``, ``max_steps``, ``init``, ``renderer``, ``root``,
    ``config``, ``output``.
    """

    name = "humanoiddojo"
    version = 1
    report_groups = ("scene",)

    def __init__(self, **options: Any) -> None:
        super().__init__(**options)
        self.trials = int(options.get("trials", BANK_SIZE))
        if not 1 <= self.trials <= BANK_SIZE:
            raise ValueError(f"trials must be 1-{BANK_SIZE} (the initial-state bank), "
                             f"got {self.trials}")
        self.step_budget = int(options.get("max_steps", MAX_CONTROL_STEPS))
        if self.step_budget < 1:
            raise ValueError(f"max_steps must be positive, got {self.step_budget}")
        self.init = str(options.get("init", "bank"))
        if self.init not in INIT_MODES:
            raise ValueError(f"init must be one of {INIT_MODES}, got {self.init!r}")
        self.renderer = str(options.get("renderer", "isaac"))
        if self.renderer not in RENDERERS:
            raise ValueError(f"renderer must be one of {RENDERERS}, got {self.renderer!r}")
        self.root = options.get("root")
        self.config = options.get("config")
        self.output = options.get("output")

    def tasks(self) -> list[Task]:
        return [
            Task(task_id=i, name=public, instruction=prompt, max_steps=self.step_budget,
                 trials=self.trials,
                 tags={"scene": scene, "runtime_id": runtime, "phases": len(budgets),
                       "scale": "L4", "interface": "motion_latent"})
            for i, (public, runtime, scene, prompt, budgets) in enumerate(TASKS)
        ]

    def make_robot(self, task: Task) -> Any:
        from hibench.benchmarks.humanoiddojo.driver import HumanoidDojoRobot

        return HumanoidDojoRobot(task=task.name, runtime_task=task.tags["runtime_id"],
                                 prompt=task.instruction, init=self.init,
                                 renderer=self.renderer, config=self.config, root=self.root,
                                 output=self.output, max_control_steps=self.step_budget)

    def judge(self, robot: Any, task: Task, ended: str) -> bool:
        """Close the episode (``deadline`` if the budget ran out) and take upstream's verdict."""
        robot.finish_episode(budget_spent=ended == "max_steps")
        return robot.outcome_status == "SUCCESS"

    def metrics(self) -> dict[str, bool]:
        return {"ps": True, "invalid": False, "review": False}

    def episode_metrics(self, robot: Any, task: Task, ended: str) -> dict[str, float]:
        status = robot.outcome_status
        values = {"invalid": float(status == "INVALID" or robot.sim_fault is not None),
                  "review": float(status == "REVIEW")}
        score = robot.phase_score
        if score is not None:
            values["ps"] = score
        return values
