"""hiBench: benchmark evaluation for the hi embodied stack.

A :class:`Benchmark` owns a suite's protocol (tasks, trials, seeds, budgets)
and, in simulation, the world: a hiRobot :class:`~hirobot.Robot` driver per
task. :func:`run_benchmark` wraps that robot in an :class:`Evaluator`, which
enforces the protocol and keeps score, and hands it to a :class:`Policy`, the
robot system under evaluation (e.g. a hiVLA model or a hiAgent agent, loaded
from its repo's glue script by path). hiBench depends only on hiRobot's
``Robot`` contract and never imports a policy.
"""

from hibench import benchmarks as _builtin  # noqa: F401  (registers built-in benchmarks)
from hibench.benchmark import Benchmark
from hibench.episodes import EpisodeLog, check_resumable, read_episodes
from hibench.evaluator import EpisodeOver, Evaluator, ProtocolError
from hibench.policy import IdlePolicy, Policy
from hibench.registry import (
    available_benchmarks,
    available_policies,
    get_benchmark,
    get_policy,
    make_benchmark,
    make_policy,
    register_benchmark,
    register_policy,
)
from hibench.runner import parse_task_ids, run_benchmark, run_meta, run_spec
from hibench.types import Episode, EpisodeRecord, SelfReport, SuiteResult, Task, TaskResult

# Here, not as a decorator in policy.py: registry imports policy.
register_policy("idle")(IdlePolicy)

__version__ = "0.0.4"

__all__ = [
    "Benchmark",
    "Episode",
    "EpisodeLog",
    "EpisodeOver",
    "EpisodeRecord",
    "Evaluator",
    "IdlePolicy",
    "Policy",
    "ProtocolError",
    "SelfReport",
    "SuiteResult",
    "Task",
    "TaskResult",
    "__version__",
    "available_benchmarks",
    "available_policies",
    "check_resumable",
    "get_benchmark",
    "get_policy",
    "make_benchmark",
    "make_policy",
    "parse_task_ids",
    "read_episodes",
    "register_benchmark",
    "register_policy",
    "run_benchmark",
    "run_meta",
    "run_spec",
]
