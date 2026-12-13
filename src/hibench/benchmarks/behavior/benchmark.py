"""``behavior``: the BEHAVIOR Challenge 2026's 100 household activities (B100) on R1Pro.

BEHAVIOR-1K (``StanfordVL/BEHAVIOR-1K`` at ``fe66cc745``, tag v3.9.4; OmniGibson on
Isaac Sim) runs each activity in a full house scene with a Galaxea R1Pro: holonomic
base, 4-joint torso, two 7-DoF arms with parallel grippers. Activities are long
(63-869 s of mean human demonstration) and judged by their BDDL goal.

Protocol, following the challenge's own evaluator (``omnigibson/eval/eval.py``,
``docs/challenge/evaluation.md``):

* tasks: the 100 B100 activities, in ``eval_utils.TASK_NAMES_TO_INDICES`` order;
* instances: the ``public_test`` split, instance indices 0-9 (ids 301-310), the
  challenge's self-evaluation set; ``-o instances=`` picks others (0-19), and
  ``-o mode=hidden_test`` the hidden ones (ids 321-340);
* trials: one rollout per instance (``--num-rollouts 1``); trial ``k`` runs instance
  ``instances[k]``, so ``trials`` is the number of instances;
* step budget: upstream's, 1.5x the task's mean human-demo length in 30 Hz steps
  (``EVAL_TIMEOUT_MULTIPLIER``), from the dataset's ``task.jsonl``; the env truncates
  the episode itself. ``-o max_steps=`` overrides it as ``eval.py --max-steps`` does;
* observations: ``RGBDFullResWrapper``, the official RGB-D track (head 720x720, wrists
  480x480); ``-o wrapper=default`` for 224x224 RGB;
* seeding: Python / NumPy / Torch re-seeded with the eval seed 0 before every
  instance, so a rollout does not depend on the ones before it (``eval.py`` seeds
  once per process);
* metrics: success (the BDDL goal, ``task.success``) is the primary score; ``q_score``
  (partial success: the best fraction of goal predicates newly satisfied),
  ``normalized_time`` (human steps / steps taken) and ``normalized_distance`` (human
  base distance / base distance) are upstream's ``TaskMetric`` and ``AgentMetric``.

Not reproduced: the challenge charges wall-clock policy time against a budget of
``max_steps`` seconds and fails a rollout that exceeds it; hiBench counts simulator
steps only, so a slow policy is not failed here. The hidden-test instances need the
organisers' ``hidden_test`` task instances, which are not public.

Options (``hibench run behavior -o key=value``):

* ``instances``: comma-separated instance indices (default ``0-9``, ranges allowed);
* ``mode``: ``public_test`` (default), ``hidden_test`` or ``train``;
* ``max_steps``: one step budget for every task (default: upstream's per task);
* ``wrapper``: ``rgbd`` (default) or ``default``;
* ``gripper``: ``openness`` (default) or ``raw``;
* ``task_names``: comma-separated subset of activity names (default: all 100).
"""

from __future__ import annotations

from typing import Any

from hirobot import ControlMode

from hibench.benchmark import Benchmark
from hibench.benchmarks._gripper import gripper_mode
from hibench.benchmarks.behavior.driver import WRAPPERS, BehaviorRobot
from hibench.benchmarks.behavior.tasks import (
    MODES,
    NUM_HIDDEN_TEST_INSTANCES,
    NUM_PUBLIC_TEST_INSTANCES,
    TASK_INDEX,
    TASKS,
    instance_id,
)
from hibench.registry import register_benchmark
from hibench.types import Task

#: Public-test instance indices the challenge's self-evaluation reports.
DEFAULT_INSTANCES = tuple(range(10))

#: R1Pro's interface: base velocity plus absolute torso / arm joint positions.
INTERFACE = f"{ControlMode.BASE_VELOCITY.value}+{ControlMode.POSITION.value}"

#: House-scale, long-horizon mobile manipulation: L5.
SCALE = "L5"


def parse_instances(value: Any) -> tuple[int, ...]:
    """``"0-9"`` / ``"0,3,5-7"`` / an int as a sorted tuple of unique indices."""
    out: set[int] = set()
    for part in str(value).split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            lo, hi = (int(x) for x in part.split("-", 1))
            if hi < lo:
                raise ValueError(f"empty instance range {part!r}")
            out.update(range(lo, hi + 1))
        else:
            out.add(int(part))
    if not out:
        raise ValueError(f"no instance indices in {value!r}")
    return tuple(sorted(out))


def _task_names_option(value: Any) -> list[str]:
    names = [n.strip() for n in str(value).split(",") if n.strip()]
    unknown = [n for n in names if n not in TASK_INDEX]
    if unknown:
        raise ValueError(f"unknown BEHAVIOR task(s) {unknown}; known: {sorted(TASK_INDEX)}")
    return names


@register_benchmark("behavior")
class BehaviorBenchmark(Benchmark):
    """BEHAVIOR Challenge 2026 B100; options ``instances``, ``mode``, ``max_steps``,
    ``wrapper``, ``gripper``, ``task_names``."""

    version = 1

    def __init__(self, **options: Any) -> None:
        super().__init__(**options)
        self.mode = str(self.options.get("mode", "public_test"))
        if self.mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}, got {self.mode!r}")
        raw = self.options.get("instances")
        self.instances = parse_instances(raw) if raw is not None else DEFAULT_INSTANCES
        for i in self.instances:
            instance_id(self.mode, i)  # range check
        steps = self.options.get("max_steps")
        self.max_steps_override = int(steps) if steps is not None else None
        if self.max_steps_override is not None and self.max_steps_override < 1:
            raise ValueError(f"max_steps must be at least 1, got {self.max_steps_override}")
        self.wrapper = str(self.options.get("wrapper", "rgbd"))
        if self.wrapper not in WRAPPERS:
            raise ValueError(f"wrapper must be one of {sorted(WRAPPERS)}, got {self.wrapper!r}")
        self.gripper = gripper_mode(self.options.get("gripper", "openness"))
        names = self.options.get("task_names")
        self.task_names = _task_names_option(names) if names is not None else None

    def tasks(self) -> list[Task]:
        wanted = set(self.task_names) if self.task_names is not None else None
        out = []
        for i, t in enumerate(TASKS):
            if wanted is not None and t.name not in wanted:
                continue
            out.append(Task(
                task_id=i, name=t.name, instruction=t.instruction,
                # 0 = no hiBench cut-off: the env truncates at upstream's budget itself.
                max_steps=self.max_steps_override or 0,
                trials=len(self.instances),
                tags={"scene": t.scene_model, "scale": SCALE, "interface": INTERFACE},
            ))
        return out

    def make_robot(self, task: Task) -> BehaviorRobot:
        return BehaviorRobot(task.name, mode=self.mode, wrapper=self.wrapper,
                             gripper=self.gripper, instruction=task.instruction,
                             max_steps=self.max_steps_override)

    def episode_seed(self, task: Task, trial: int) -> int:
        """Trial ``k`` runs instance ``instances[k]``; the seed is its instance id."""
        return instance_id(self.mode, self.instances[trial])

    def metrics(self) -> dict[str, bool]:
        return {"q_score": True, "normalized_time": True, "normalized_distance": True}

    def episode_metrics(self, robot: Any, task: Task, ended: str) -> dict[str, float]:
        m = robot.episode_metrics()
        if not m:
            return {}
        out = {"q_score": float(m.get("q_score", {}).get("final", 0.0))}
        if "time" in m and "normalized_time" in m["time"]:
            out["normalized_time"] = float(m["time"]["normalized_time"])
        if "normalized_agent_distance" in m:
            out["normalized_distance"] = float(m["normalized_agent_distance"]["base"])
        return out


__all__ = ["DEFAULT_INSTANCES", "INTERFACE", "NUM_HIDDEN_TEST_INSTANCES",
           "NUM_PUBLIC_TEST_INSTANCES", "SCALE", "BehaviorBenchmark", "parse_instances"]
