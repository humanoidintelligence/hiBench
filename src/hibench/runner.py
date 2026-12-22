"""Run a policy over a benchmark's tasks and collect a :class:`SuiteResult`."""

from __future__ import annotations

import json
import logging
import math
import os
import platform
import socket
import subprocess
from collections.abc import Sequence
from datetime import datetime, timezone
from typing import Any, Callable

from hibench.benchmark import Benchmark
from hibench.evaluator import EpisodeOver, Evaluator, scoring_view
from hibench.policy import Policy
from hibench.types import (
    SCHEMA_VERSION,
    Episode,
    EpisodeRecord,
    SelfReport,
    SuiteResult,
    Task,
    TaskResult,
)

logger = logging.getLogger(__name__)

#: Called after every episode with ``(task, record)``, e.g. to print progress.
EpisodeCallback = Callable[[Task, EpisodeRecord], None]

#: Called with ``(evaluator, task)`` once a task's evaluator is built, before its first
#: episode, e.g. to watch it (``hibench run --monitor`` binds a live monitor here).
EvaluatorCallback = Callable[[Evaluator, Task], None]

#: Called with ``(task, episode)`` just before the policy runs an episode.
EpisodeStartCallback = Callable[[Task, Episode], None]

#: Step-budget multiple of an agent run (``--track agent``). An agent drives the robot
#: through skills that each take many control steps (one hiUI move is 10-20 LIBERO steps)
#: and spends steps looking and correcting, where a VLA sends one small delta per step.
AGENT_STEP_FACTOR = 3

#: Evaluation track -> its step-budget multiple of the suite's own ``max_steps``. Tasks,
#: seeds, scenes and the success check are the same on every track; only the budget
#: differs, and the track is in the run spec so runs of different tracks never pool.
TRACKS: dict[str, int] = {"standard": 1, "agent": AGENT_STEP_FACTOR}


def check_track(track: str) -> int:
    """The step factor of ``track``; :class:`ValueError` for an unknown one."""
    if track not in TRACKS:
        raise ValueError(f"unknown track {track!r}; one of {sorted(TRACKS)}")
    return TRACKS[track]


def step_budget(benchmark: Benchmark, task: Task, *, track: str = "standard",
                max_steps: int | None = None) -> int | None:
    """An episode's step budget: ``max_steps`` if given, else the suite's times the track's factor.

    The agent track's budget is ``ceil(AGENT_STEP_FACTOR * the suite's max_steps)``. A task
    with no step limit has none on any track.
    """
    factor = check_track(track)
    if max_steps is not None:
        return max_steps
    base = benchmark.max_steps(task)
    return None if base is None else math.ceil(factor * base)


def parse_task_ids(spec: str) -> list[int] | None:
    """``"0,3,5-9"`` -> ``[0, 3, 5, 6, 7, 8, 9]``; empty means every task (``None``)."""
    spec = spec.strip()
    if not spec:
        return None
    out: list[int] = []
    for part in spec.split(","):
        lo, _, hi = part.strip().partition("-")
        out.extend(range(int(lo), int(hi or lo) + 1))
    return out


def run_spec(
    benchmark: Benchmark,
    policy: Policy,
    *,
    trials: int | None = None,
    max_steps: int | None = None,
    track: str = "standard",
) -> dict[str, Any]:
    """What makes two runs the same run: the protocol, the policy and the overrides.

    Parts of one run (workers, a resumed run) must have equal specs to be
    pooled. The policy's options are all that tells two models apart, so a
    policy must take whatever identifies its model (a checkpoint path or hash)
    as an option. Options that only say where the policy runs
    (:attr:`Policy.location_options`, e.g. ``endpoint``) are left out, and so is
    the file or module a policy was loaded from (:attr:`Policy.source`): the
    policy is identified by its :attr:`~Policy.name`, or its class name. Values
    pass through JSON so that a spec read back from a file compares equal to a
    freshly built one.

    A run on a track other than ``standard`` adds ``track`` and ``step_factor``, so it
    never pools with a standard run. A standard run's spec has neither key, so it is
    the same as before tracks existed and still pools with older standard results.
    """
    factor = check_track(track)
    spec = {
        "benchmark": benchmark.name,
        "benchmark_version": benchmark.version,
        "options": benchmark.options,
        "policy": policy.name or type(policy).__name__,
        "policy_options": policy.identity_options,
        "trials": trials,
        "max_steps": max_steps,
        **({"track": track, "step_factor": factor} if track != "standard" else {}),
    }
    return json.loads(json.dumps(spec, default=str))


def run_meta(
    benchmark: Benchmark,
    policy: Policy,
    *,
    task_ids: Sequence[int] | None = None,
    trials: int | None = None,
    max_steps: int | None = None,
    first_trial: int = 0,
    track: str = "standard",
) -> dict[str, Any]:
    """A result's ``meta``: the :func:`run_spec` plus what ran where, when and with what.

    ``task_ids`` (the slice this run covers), ``first_trial`` (when not 0, the index of the
    first trial each task runs), ``policy_location`` (the policy's
    :attr:`~Policy.location_options`), ``policy_source`` (the file or module a
    policy named by path came from), ``versions``, ``host`` and the times stay
    outside ``spec``: they may differ between parts of one run.
    ``finished`` is added by :func:`run_benchmark` when the run ends.

    ``suite_task_ids`` and ``groups`` (per :attr:`Benchmark.report_groups` key,
    which task ids each tag value holds) come from the benchmark's full task
    list, so a summary can tell a slice or an unfinished run from a whole one.
    """
    every = benchmark.tasks()
    if task_ids is None:
        task_ids = [t.task_id for t in every]
    groups: dict[str, dict[str, list[int]]] = {}
    for key in benchmark.report_groups:
        members = groups.setdefault(key, {})
        for t in every:
            if key in t.tags:
                members.setdefault(str(t.tags[key]), []).append(t.task_id)
    return {
        "schema_version": SCHEMA_VERSION,
        "spec": run_spec(benchmark, policy, trials=trials, max_steps=max_steps, track=track),
        "task_ids": list(task_ids),
        **({"first_trial": first_trial} if first_trial else {}),
        "policy_location": json.loads(json.dumps(policy.location, default=str)),
        **({"policy_source": policy.source} if policy.source else {}),
        "suite_task_ids": [t.task_id for t in every],
        "groups": groups,
        "versions": _versions(),
        "host": socket.gethostname(),
        "started": _now(),
    }


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _versions() -> dict[str, Any]:
    import hirobot

    import hibench

    return {
        "hibench": hibench.__version__,
        "hirobot": getattr(hirobot, "__version__", None),
        "python": platform.python_version(),
        "git": _git_hash(os.path.dirname(os.path.abspath(hibench.__file__))),
    }


def _git_hash(package_dir: str) -> str | None:
    """Commit of the hibench checkout (``-dirty`` with local edits); ``None`` if there is none."""

    def git(*args: str) -> str:
        out = subprocess.run(["git", "-C", package_dir, *args], check=False,
                             capture_output=True, text=True, timeout=5)
        return out.stdout.strip() if out.returncode == 0 else ""

    try:
        top = git("rev-parse", "--show-toplevel")
        # Only a checkout of hibench itself, not an unrelated repo the package sits in.
        if not top or os.path.realpath(os.path.join(top, "src", "hibench")) != \
                os.path.realpath(package_dir):
            return None
        head = git("rev-parse", "HEAD")
        dirty = git("status", "--porcelain", "--untracked-files=no")
        return (head + "-dirty" if dirty else head) or None
    except (OSError, subprocess.SubprocessError):
        return None


def run_benchmark(
    benchmark: Benchmark,
    policy: Policy,
    *,
    task_ids: Sequence[int] | None = None,
    trials: int | None = None,
    max_steps: int | None = None,
    continue_on_error: bool = False,
    on_episode: EpisodeCallback | None = None,
    meta: dict[str, Any] | None = None,
    done: Sequence[EpisodeRecord] = (),
    on_evaluator: EvaluatorCallback | None = None,
    on_episode_start: EpisodeStartCallback | None = None,
    first_trial: int = 0,
    track: str = "standard",
) -> SuiteResult:
    """Evaluate ``policy`` on ``benchmark``.

    Per task, the world comes from :meth:`Benchmark.make_robot` (or, for a suite
    that provides none, the policy's own :meth:`Policy.robot`) and is wrapped in
    one :class:`~hibench.evaluator.Evaluator` for all of the task's trials. Each
    trial arms the evaluator with the protocol's seed and budgets, lets the
    policy run the episode, and records the evaluator's verdict.

    Args:
        benchmark: The suite to run.
        policy: The robot system under evaluation.
        task_ids: Tasks to run; ``None`` runs all. Parallel workers each pass a
            slice and the results combine with :meth:`SuiteResult.merge`.
        trials: Episodes per task; ``None`` uses each task's protocol count.
        max_steps: Step budget override on any track; ``None`` uses the benchmark's
            times the track's factor.
        continue_on_error: Record an episode whose policy raised as a failure
            (``ended = "error"``) and go on. Off by default, so a dead model
            server stops the run instead of scoring zeros.
        on_episode: Called after each episode with ``(task, record)``, e.g. an
            :class:`~hibench.episodes.EpisodeLog`; not called for ``done``.
        meta: Extra entries for the result's ``meta``, next to :func:`run_meta`'s.
        done: Episodes already run (a resumed run's log, checked against this
            run's spec by the caller). Their ``(task_id, trial)`` pairs are
            skipped and the records kept in the result; a task with every
            trial done is not built at all. Records outside the selected
            tasks and trials are ignored.
        on_evaluator: Called with ``(evaluator, task)`` once per task that runs,
            after its evaluator is built and before its first episode.
        on_episode_start: Called with ``(task, episode)`` before each episode
            the policy runs; not called for ``done``.
        first_trial: Index of the first trial of each task: the task runs trials
            ``first_trial`` to ``first_trial + trials - 1``, each with that trial's
            protocol seed. ``hibench run --tasks 3 --trials 1 --first-trial 7`` is
            trial 7 of task 3 alone, the same scene trial 7 gets in a full run.
        track: Evaluation track (:data:`TRACKS`). ``"agent"`` gives each episode
            :data:`AGENT_STEP_FACTOR` times the suite's step budget and records the
            track in the run spec; everything else is the standard protocol.
    """
    check_track(track)
    if first_trial < 0:
        raise ValueError(f"first_trial must be 0 or more, got {first_trial}")
    selected = benchmark.tasks()
    if task_ids is not None:
        selected = [benchmark.task(i) for i in task_ids]
    run = run_meta(benchmark, policy, task_ids=[t.task_id for t in selected],
                   trials=trials, max_steps=max_steps, first_trial=first_trial,
                   track=track)
    result = SuiteResult(benchmark.name, meta={**run, **(meta or {})})
    prior: dict[int, dict[int, EpisodeRecord]] = {}
    for rec in done:
        prior.setdefault(rec.task_id, {})[rec.trial] = rec
    if done:
        result.meta["resumed_episodes"] = len(done)
    policy.setup()
    try:
        for task in selected:
            result.tasks.append(_run_task(benchmark, policy, task, trials, max_steps,
                                          continue_on_error, on_episode, result,
                                          prior.get(task.task_id, {}), on_evaluator,
                                          on_episode_start, first_trial, track))
    finally:
        policy.teardown()
    result.meta["finished"] = _now()
    return result


def _run_task(
    benchmark: Benchmark,
    policy: Policy,
    task: Task,
    trials: int | None,
    max_steps: int | None,
    continue_on_error: bool,
    on_episode: EpisodeCallback | None,
    result: SuiteResult,
    prior: dict[int, EpisodeRecord],
    on_evaluator: EvaluatorCallback | None = None,
    on_episode_start: EpisodeStartCallback | None = None,
    first_trial: int = 0,
    track: str = "standard",
) -> TaskResult:
    n_trials = trials if trials is not None else task.trials
    indices = range(first_trial, first_trial + n_trials)
    kept = [prior[i] for i in indices if i in prior]
    todo = [i for i in indices if i not in prior]
    result.episodes.extend(kept)
    records = list(kept)
    if not todo:  # all done in an earlier run: do not build the scene
        return _task_result(task, n_trials, records)
    declared = benchmark.metrics()
    budget = step_budget(benchmark, task, track=track, max_steps=max_steps)
    owned = benchmark.provides_robot
    body = benchmark.make_robot(task) if owned else policy.robot()
    evaluator = Evaluator(body, stop_on_success=benchmark.stop_on_success, owns_body=owned)
    try:
        if on_evaluator is not None:
            on_evaluator(evaluator, task)
        for trial in todo:
            episode = Episode(
                benchmark=benchmark.name,
                task=task,
                trial=trial,
                seed=benchmark.episode_seed(task, trial),
                max_steps=budget,
                max_wall_s=benchmark.max_wall_s(task),
            )
            # The last trial that runs, not the protocol's last: with the final
            # trials already done, the policy's disconnect must still be real.
            evaluator.begin(episode, last=trial == todo[-1])
            if on_episode_start is not None:
                on_episode_start(task, episode)
            report, error = None, ""
            try:
                report = policy.rollout(evaluator, episode)
            except EpisodeOver:
                pass  # the policy hit the end of the episode; the evaluator knows why
            except Exception as exc:
                if not continue_on_error:
                    raise
                logger.exception("task %d trial %d: policy raised", task.task_id, trial)
                error = f"{type(exc).__name__}: {exc}"
            ended = "error" if error else evaluator.finish()
            judged = scoring_view(evaluator)  # the policy's view hides scoring data
            success = False if error else benchmark.judge(judged, task, ended)
            metrics = {} if error else _episode_metrics(benchmark, judged, task, ended,
                                                        declared)
            record = EpisodeRecord(
                task_id=task.task_id,
                trial=trial,
                seed=episode.seed,
                steps=evaluator.steps,
                success=success,
                reward=float(judged.reward or 0.0),
                wall_s=round(evaluator.wall_s, 3),
                sim_s=_sim_s(evaluator),
                action_modes=list(evaluator.action_modes_used),
                ended=ended,
                error=error,
                self_success=report.success if report else None,
                self_summary=report.summary if report else "",
                self_metrics=_self_metrics(report, task, trial),
                metrics=metrics,
                max_steps=budget,
            )
            records.append(record)
            result.episodes.append(record)
            if on_episode is not None:
                on_episode(task, record)
    finally:
        evaluator.close()
    return _task_result(task, n_trials, records)


def _task_result(task: Task, n_trials: int, records: list[EpisodeRecord]) -> TaskResult:
    return TaskResult(task.task_id, task.name, task.instruction, n_trials,
                      sum(r.success for r in records), records)


def _self_metrics(report: SelfReport | None, task: Task, trial: int) -> dict[str, Any]:
    """The report's ``metrics`` as plain JSON, so the result files always write.

    A value JSON cannot hold (an object, NaN) is kept as its ``str()`` with a
    warning rather than failing an episode that already ran.
    """
    metrics = getattr(report, "metrics", None) or {}
    if not isinstance(metrics, dict):
        logger.warning("task %d trial %d: SelfReport.metrics is a %s, not a dict; dropped",
                       task.task_id, trial, type(metrics).__name__)
        return {}
    try:
        return json.loads(json.dumps(metrics, allow_nan=False))
    except (TypeError, ValueError) as exc:
        logger.warning("task %d trial %d: SelfReport.metrics is not plain JSON (%s); "
                       "unsupported values kept as strings", task.task_id, trial, exc)
        return json.loads(json.dumps(_jsonable(metrics)))


def _jsonable(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
    if value is None or isinstance(value, (bool, int, str)):
        return value
    if isinstance(value, float) and math.isfinite(value):
        return value
    return str(value)


def _sim_s(evaluator: Evaluator) -> float | None:
    """Simulated seconds from reset to now; ``None`` off a simulator or without a reset."""
    if not evaluator.simulated or evaluator.reset_now is None:
        return None
    return round(evaluator.now() - evaluator.reset_now, 6)


def _episode_metrics(benchmark: Benchmark, evaluator: Any, task: Task, ended: str,
                     declared: dict[str, bool]) -> dict[str, float]:
    values = benchmark.episode_metrics(evaluator, task, ended)
    unknown = sorted(set(values) - set(declared))
    if unknown:
        raise ValueError(f"{benchmark.name or type(benchmark).__name__}.episode_metrics "
                         f"returned undeclared metrics {unknown}; declare them in metrics()")
    return {k: float(v) for k, v in values.items()}
