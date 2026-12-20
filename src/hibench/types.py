"""Typed records for a benchmark run: tasks in, per-episode and per-suite results out."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import asdict, dataclass, field
from typing import Any

from hibench.stats import stratified_interval, wilson_interval

#: Layout of :attr:`SuiteResult.meta` and the result files; bump on a breaking change.
SCHEMA_VERSION = 1


@dataclass
class Task:
    """One task of a benchmark suite.

    Attributes:
        task_id: Index of the task within its suite; stable across runs.
        name: Short identifier (e.g. ``"PnPCupToDrawerClose"``).
        instruction: Natural-language instruction the policy is given.
        max_steps: Actions the policy may send before the episode is cut off;
            ``0`` for no step limit.
        max_wall_s: Wall-clock budget in seconds; ``0`` for none. Real-robot
            suites limit time rather than steps.
        trials: Episodes the protocol runs for this task.
        tags: Free-form labels for reporting, e.g. ``{"scale": "L2"}``. Every
            built-in suite sets ``scale`` (``L1`` in-hand, ``L2`` within reach,
            ``L3`` whole-body locomotion, ``L4`` local loco-manipulation, ``L5``
            scene level) and ``interface``: the :class:`hirobot.ControlMode` value
            of the reference policy's actions, parts joined by ``+``, or
            ``skill`` for skill calls.
    """

    task_id: int
    name: str
    instruction: str = ""
    max_steps: int = 0
    max_wall_s: float = 0.0
    trials: int = 1
    tags: dict[str, str] = field(default_factory=dict)


@dataclass
class Episode:
    """What a policy is told about the episode it is asked to solve.

    The budgets are enforced by the evaluator around the robot; they are passed
    here so a policy can plan with them, not so it polices itself.
    """

    benchmark: str
    task: Task
    trial: int
    seed: int | None
    max_steps: int | None
    max_wall_s: float | None

    @property
    def instruction(self) -> str:
        return self.task.instruction


@dataclass
class SelfReport:
    """What a policy claims about an episode (e.g. an agent's ``finish``).

    Recorded next to the evaluator's verdict and never used for scoring.
    ``metrics`` is what the policy measured about itself (for example an
    agent's LLM calls, tokens, latency or cost), as JSON values with string
    keys; it goes into the episode's ``self_metrics``.
    """

    success: bool | None = None
    summary: str = ""
    metrics: dict[str, Any] = field(default_factory=dict)


@dataclass
class EpisodeRecord:
    """Outcome of one episode, as judged by the evaluator.

    ``ended`` says what ended it: ``success``, ``done`` (the environment's own
    terminal state), ``max_steps``, ``max_wall_s``, ``policy_returned`` (the
    policy gave up before any limit) or ``error`` (the policy raised; the
    message is in ``error``). Together they say why an episode failed.

    ``steps`` and ``sim_s`` (simulated seconds from reset to the end, ``None``
    on a robot that is not ``simulated``) measure task efficiency and compare
    across machines. ``wall_s`` is system overhead (inference, rendering,
    scheduling) and compares only on the same hardware. ``metrics`` holds the
    benchmark's own per-episode measurements (:meth:`Benchmark.metrics`);
    ``self_success``, ``self_summary`` and ``self_metrics`` are the policy's
    :class:`SelfReport`, recorded and never scored. ``action_modes`` lists the
    ``ControlMode`` values of the actions the evaluator forwarded (``idle_step``
    and skill calls not included), so a run that used an interface other than
    the benchmark's own (``cartesian`` on LIBERO) says so in its result.
    ``max_steps`` is the step budget this episode ran under (the suite's, times the
    track's factor, or the ``--max-steps`` override); ``None`` for no step limit, and
    for records written before the field existed.
    """

    task_id: int
    trial: int
    seed: int | None
    steps: int
    success: bool
    reward: float = 0.0
    wall_s: float = 0.0
    ended: str = ""
    error: str = ""
    self_success: bool | None = None
    self_summary: str = ""
    self_metrics: dict[str, Any] = field(default_factory=dict)
    sim_s: float | None = None
    metrics: dict[str, float] = field(default_factory=dict)
    action_modes: list[str] = field(default_factory=list)
    max_steps: int | None = None


def mean_metrics(records: Sequence[EpisodeRecord]) -> dict[str, float]:
    """Per metric, the mean over the episodes that report it."""
    values: dict[str, list[float]] = {}
    for r in records:
        for k, v in r.metrics.items():
            values.setdefault(k, []).append(v)
    return {k: sum(v) / len(v) for k, v in sorted(values.items())}


@dataclass
class TaskResult:
    """Aggregate over the episodes of one task.

    ``records`` are the task's episodes; ``metrics`` is recomputed from them
    on every read, never kept as running sums, so merged and reloaded results
    agree with a fresh one.
    """

    task_id: int
    name: str
    instruction: str
    episodes: int
    successes: int
    records: list[EpisodeRecord] = field(default_factory=list, repr=False)

    @property
    def success_rate(self) -> float:
        return self.successes / self.episodes if self.episodes else 0.0

    @property
    def metrics(self) -> dict[str, float]:
        return mean_metrics(self.records)

    @property
    def effort(self) -> dict[str, float | None]:
        """``steps_mean``, ``steps_max`` and ``wall_s_mean`` over the task's episodes.

        ``None`` for a task with no episodes. Recomputed from the records like
        :attr:`metrics`. These are steps used, not the budget (``max_steps``). An agent's
        own counts (actions, LLM calls) are in each episode's ``self_metrics``, as the
        policy reported them.
        """
        if not self.records:
            return {"steps_mean": None, "steps_max": None, "wall_s_mean": None}
        steps = [r.steps for r in self.records]
        return {"steps_mean": sum(steps) / len(steps), "steps_max": max(steps),
                "wall_s_mean": round(sum(r.wall_s for r in self.records) / len(steps), 3)}

    @property
    def max_steps(self) -> int | None:
        """The step budget the task's episodes ran under; ``None`` when they record none
        (no limit, or written before records carried it) or do not agree."""
        budgets = {r.max_steps for r in self.records}
        return budgets.pop() if len(budgets) == 1 else None

    @property
    def success_ci95(self) -> tuple[float, float]:
        """95% Wilson interval of :attr:`success_rate`."""
        return wilson_interval(self.successes, self.episodes)

    def to_dict(self) -> dict[str, Any]:
        return {
            "task_id": self.task_id,
            "name": self.name,
            "instruction": self.instruction,
            "episodes": self.episodes,
            "successes": self.successes,
            "success_rate": self.success_rate,
            "success_ci95": list(self.success_ci95),
            "metrics": self.metrics,
            "max_steps": self.max_steps,
            **self.effort,
        }


@dataclass
class SuiteResult:
    """Result of running a policy on (part of) a benchmark suite.

    ``meta`` says how the result was produced (see
    :func:`~hibench.runner.run_meta`): ``schema_version``; ``spec``, which
    identifies the run (benchmark and its ``version``, options, policy and its
    options, the trials / ``max_steps`` overrides); the ``task_ids`` covered;
    ``versions`` of the software; ``host``; ``started`` / ``finished``.
    Results from parallel workers that each ran a slice of the tasks combine
    with :meth:`merge`, which requires equal specs.
    """

    benchmark: str
    tasks: list[TaskResult] = field(default_factory=list)
    episodes: list[EpisodeRecord] = field(default_factory=list)
    meta: dict[str, Any] = field(default_factory=dict)

    @property
    def track(self) -> str:
        """The run's evaluation track (``meta["spec"]["track"]``); ``standard`` when absent."""
        return str(self.meta.get("spec", {}).get("track", "standard"))

    @property
    def num_episodes(self) -> int:
        return len(self.episodes)

    @property
    def successes(self) -> int:
        return sum(e.success for e in self.episodes)

    @property
    def success_rate(self) -> float:
        return self.successes / self.num_episodes if self.episodes else 0.0

    @property
    def metrics(self) -> dict[str, float]:
        """Per metric, the mean over all episodes (micro), recomputed from the episodes."""
        return mean_metrics(self.episodes)

    @property
    def action_modes(self) -> list[str]:
        """Every ``ControlMode`` value the run's episodes used, sorted.

        Recomputed from the episodes, so a merged or reloaded result agrees. A
        result written before modes were recorded gives ``[]``.
        """
        return sorted({m for e in self.episodes for m in e.action_modes})

    @property
    def complete(self) -> bool:
        """Every task of the suite ran all its trials; ``False`` for a slice of the suite.

        A partial run's :attr:`success_rate` describes only the episodes it
        has, not the suite; :meth:`summary` reports ``None`` averages for it.
        """
        return "suite_task_ids" in self.meta and self._covers(self.meta["suite_task_ids"])

    def _covers(self, task_ids: Sequence[int]) -> bool:
        return set(task_ids) <= self._done_tasks()

    def _done_tasks(self) -> set[int]:
        """Tasks with all their trials recorded."""
        return {t.task_id for t in self.tasks if len(t.records) >= t.episodes}

    def _summarize(self, task_ids: Sequence[int], complete: bool) -> dict[str, Any]:
        """Micro (over episodes) and macro (mean over tasks) success of ``task_ids``.

        An incomplete set reports ``None`` for both averages rather than an
        average over the part that ran (OpenCompass's rule): a partial group
        mean looks like a group score and is not one.

        ``micro_ci95`` is the Wilson interval of the pooled episodes;
        ``macro_ci95`` is :func:`~hibench.stats.stratified_interval` over the
        tasks, the one to quote next to a per-task-averaged paper number.
        """
        wanted = set(task_ids)
        tasks = [t for t in self.tasks if t.task_id in wanted]
        records = [r for t in tasks for r in t.records]
        out: dict[str, Any] = {
            "complete": complete,
            "tasks": len(tasks),
            "tasks_complete": len(wanted & self._done_tasks()),
            "tasks_expected": len(wanted),
            "episodes": len(records),
            "micro_success_rate": None,
            "micro_ci95": None,
            "macro_success_rate": None,
            "macro_ci95": None,
        }
        if complete and records:
            wins = sum(r.success for r in records)
            out["micro_success_rate"] = wins / len(records)
            out["micro_ci95"] = list(wilson_interval(wins, len(records)))
            out["macro_success_rate"] = sum(t.success_rate for t in tasks) / len(tasks)
            out["macro_ci95"] = list(stratified_interval([(t.successes, t.episodes)
                                                          for t in tasks]))
        return out

    def summary(self) -> dict[str, Any]:
        """The whole suite's micro and macro success, ``None`` unless :attr:`complete`."""
        ids = self.meta.get("suite_task_ids", [t.task_id for t in self.tasks])
        return self._summarize(ids, self.complete)

    def groups(self) -> dict[str, dict[str, dict[str, Any]]]:
        """Per report-group key and tag value, the :meth:`summary` of that group's tasks.

        Membership comes from ``meta["groups"]`` (the benchmark's full task
        list), so a group whose tasks did not all run is ``complete: False``
        with ``None`` averages.
        """
        return {
            key: {value: self._summarize(ids, self._covers(ids)) for value, ids in members.items()}
            for key, members in self.meta.get("groups", {}).items()
        }

    def to_dict(self) -> dict[str, Any]:
        return {
            "benchmark": self.benchmark,
            "track": self.track,
            "episodes": self.num_episodes,
            "successes": self.successes,
            "success_rate": self.success_rate,
            "metrics": self.metrics,
            "action_modes": self.action_modes,
            "summary": self.summary(),
            "groups": self.groups(),
            "meta": dict(self.meta),
            "per_task": [t.to_dict() for t in self.tasks],
            "per_episode": [asdict(e) for e in self.episodes],
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> SuiteResult:
        tasks = [
            TaskResult(
                task_id=t["task_id"],
                name=t["name"],
                instruction=t.get("instruction", ""),
                episodes=t["episodes"],
                successes=t["successes"],
            )
            for t in data.get("per_task", [])
        ]
        episodes = [EpisodeRecord(**e) for e in data.get("per_episode", [])]
        _attach(tasks, episodes)
        return cls(data["benchmark"], tasks, episodes, dict(data.get("meta", {})))

    @classmethod
    def merge(cls, parts: Sequence[SuiteResult]) -> SuiteResult:
        """Pool results of workers that ran disjoint slices of one run.

        The parts must share one ``meta["spec"]``: pooling scores of different
        checkpoints, options or protocol versions would give a number that
        belongs to no run. ``task_ids``, hosts and times may differ; the merged
        meta keeps the spec, the union of task ids and the number of workers.

        Raises:
            ValueError: If ``parts`` is empty, a part has no spec (a result
                written before run specs were recorded), the specs differ, or
                two parts report the same ``(task_id, trial)`` episode.
        """
        if not parts:
            raise ValueError("nothing to merge")
        names = {p.benchmark for p in parts}
        if len(names) > 1:
            raise ValueError(f"cannot merge results of different benchmarks: {sorted(names)}")
        missing = [i for i, p in enumerate(parts) if "spec" not in p.meta]
        if missing:
            raise ValueError(f"parts {missing} record no run spec (older result files); cannot "
                             "tell whether they come from the same run, so they are not merged")
        spec = parts[0].meta["spec"]
        for i, p in enumerate(parts[1:], 1):
            diff = spec_diff(spec, p.meta["spec"])
            if diff:
                raise ValueError(f"part {i} is from a different run: spec differs in {diff}")
        episodes = sorted((e for p in parts for e in p.episodes), key=lambda e: (e.task_id, e.trial))
        keys = [(e.task_id, e.trial) for e in episodes]
        if len(set(keys)) != len(keys):
            raise ValueError("parts overlap: the same (task_id, trial) appears more than once")
        # Workers may split one task's trials, so sum per task instead of concatenating.
        tasks: dict[int, TaskResult] = {}
        for t in (t for p in parts for t in p.tasks):
            if t.task_id in tasks:
                tasks[t.task_id].episodes += t.episodes
                tasks[t.task_id].successes += t.successes
            else:
                tasks[t.task_id] = TaskResult(t.task_id, t.name, t.instruction,
                                              t.episodes, t.successes)
        meta = {k: v for k, v in parts[0].meta.items()
                if k not in ("host", "started", "finished", "policy_location", "policy_source")}
        locations = [p.meta["policy_location"] for p in parts if p.meta.get("policy_location")]
        if locations:
            meta["policy_locations"] = [d for i, d in enumerate(locations) if d not in locations[:i]]
        sources = [p.meta["policy_source"] for p in parts if p.meta.get("policy_source")]
        if sources:
            meta["policy_sources"] = [d for i, d in enumerate(sources) if d not in sources[:i]]
        meta["task_ids"] = sorted({i for p in parts for i in p.meta.get("task_ids", [])})
        meta["hosts"] = sorted({p.meta["host"] for p in parts if "host" in p.meta})
        started = [p.meta["started"] for p in parts if "started" in p.meta]
        finished = [p.meta["finished"] for p in parts if "finished" in p.meta]
        if started:
            meta["started"] = min(started)  # ISO-8601 UTC strings sort by time
        if finished:
            meta["finished"] = max(finished)
        meta["workers"] = len(parts)
        merged = [tasks[k] for k in sorted(tasks)]
        _attach(merged, episodes)
        return cls(parts[0].benchmark, merged, episodes, meta)


def _attach(tasks: Sequence[TaskResult], episodes: Sequence[EpisodeRecord]) -> None:
    """Point each task at its episodes, so its aggregates are computed from them."""
    by_task: dict[int, list[EpisodeRecord]] = {}
    for e in episodes:
        by_task.setdefault(e.task_id, []).append(e)
    for t in tasks:
        t.records = by_task.get(t.task_id, [])


def spec_diff(a: dict[str, Any], b: dict[str, Any]) -> list[str]:
    """Keys whose values differ between two run specs (missing counts as different)."""
    return sorted(k for k in a.keys() | b.keys() if a.get(k, ...) != b.get(k, ...))
