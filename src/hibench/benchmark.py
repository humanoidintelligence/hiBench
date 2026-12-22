"""The benchmark contract: a protocol (tasks, trials, seeds, budgets) plus the world to run it in."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

from hirobot import Robot

from hibench.types import Task


class Benchmark(ABC):
    """A benchmark suite behind one contract.

    A benchmark owns the evaluation protocol (which tasks exist, how many
    trials each gets, which seed each trial uses, the step and time budgets)
    and, for simulation suites, the world: :meth:`make_robot` builds the
    environment as a hiRobot :class:`~hirobot.Robot` driver
    (``simulated = True``) that reports ``success`` / ``done`` / ``reward``.
    The runner wraps that driver in an :class:`~hibench.evaluator.Evaluator` and
    hands it to the policy under evaluation, so the policy sees an ordinary
    robot and a policy written for real hardware runs on the benchmark
    unchanged.

    Real-robot suites set :attr:`provides_robot` to ``False``: the policy brings
    its own robot (:meth:`~hibench.policy.Policy.robot`) and the evaluator wraps
    that one. Success then comes from :meth:`judge`, e.g. an operator's answer.

    Subclasses keep simulator imports inside :meth:`make_robot` (or the driver's
    ``connect``), so listing benchmarks needs no simulator installed.

    Args:
        options: Benchmark-specific settings (suite name, trials, ...), from
            ``hibench run -o key=value`` or the caller.
    """

    #: Registry name, set by :func:`~hibench.registry.register_benchmark`.
    name: str = ""

    #: Whether :meth:`make_robot` builds the world. ``False`` for real-robot suites.
    provides_robot: bool = True

    #: End an episode the moment the environment reports success.
    stop_on_success: bool = True

    #: Protocol version, recorded in every result. Bump it on any change that makes
    #: old scores incomparable (gripper convention, settle steps, the seed rule,
    #: budgets); :meth:`~hibench.types.SuiteResult.merge` refuses to pool parts
    #: run under different versions.
    version: int = 1

    #: ``Task.tags`` keys the summary groups tasks by, e.g. ``("suite",)`` for
    #: LIBERO's four sub-suites. A group is averaged only when all its tasks ran.
    report_groups: tuple[str, ...] = ()

    def __init__(self, **options: Any) -> None:
        self.options: dict[str, Any] = dict(options)

    @abstractmethod
    def tasks(self) -> list[Task]:
        """All tasks of the suite, ordered by ``task_id``."""

    def make_robot(self, task: Task) -> Robot:
        """Build an unconnected environment driver set up for ``task``.

        One robot serves every trial of the task: the evaluator defers the
        policy's ``disconnect`` to the end of the task, so a simulator scene is
        built once per task, not once per episode.
        """
        raise NotImplementedError(f"{self.name or type(self).__name__} provides no robot")

    def episode_seed(self, task: Task, trial: int) -> int | None:
        """Seed the evaluator passes to ``robot.reset`` for ``trial`` of ``task``.

        Defaults to the trial index, so trial ``k`` sees the same scene in
        every run. Override to follow a published protocol's seeding.
        """
        return trial

    def max_steps(self, task: Task) -> int | None:
        """Actions before an episode is cut off; ``None`` for no limit."""
        return task.max_steps or None

    def max_wall_s(self, task: Task) -> float | None:
        """Wall-clock seconds before an episode is cut off; ``None`` for no limit."""
        return task.max_wall_s or None

    def judge(self, robot: Robot, task: Task, ended: str) -> bool:
        """Final verdict of an episode, after the policy returned.

        Defaults to the success the evaluator latched from the environment
        (``robot.success``). Real-robot suites override it, e.g. to ask an
        operator; ``ended`` says why the episode stopped. ``robot`` is the
        evaluator's :func:`~hibench.evaluator.scoring_view`, which also reads
        the scoring data hidden from the policy.
        """
        return bool(robot.success)

    def metrics(self) -> dict[str, bool]:
        """The per-episode metrics the suite reports, as ``name -> higher_is_better``.

        For what success alone misses: balance or safety violations, path
        length, recoveries. The default reports none.
        """
        return {}

    def episode_metrics(self, robot: Robot, task: Task, ended: str) -> dict[str, float]:
        """Measure one episode, after :meth:`judge`; keys must be declared in :meth:`metrics`.

        ``robot`` is :func:`~hibench.evaluator.scoring_view` of the evaluator:
        the evaluator's view plus the scoring data hidden from the policy
        (``reward``, ``SCORING_ATTRS``); ``ended`` says why the episode stopped. Not called for an episode whose policy
        raised. The default measures nothing.
        """
        return {}

    def task_assets(self, task: Task) -> bool | None:
        """Whether ``task``'s assets are on disk here; ``None`` when the suite does not say.

        A cheap file check, no simulator import (``hibench describe`` reports it as
        ``tasks[].assets`` so a launcher can grey out tasks that cannot run). The default
        does not check.
        """
        return None

    def task(self, task_id: int) -> Task:
        """Look up one task by id.

        Raises:
            KeyError: If the suite has no task ``task_id``.
        """
        for t in self.tasks():
            if t.task_id == task_id:
                return t
        raise KeyError(f"{self.name or type(self).__name__} has no task {task_id}")
