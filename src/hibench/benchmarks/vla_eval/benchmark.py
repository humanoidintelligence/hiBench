"""``vla_eval``: run a vla-evaluation-harness benchmark under hiBench's protocol.

Options (``-o key=value``):

* ``suite``: a :data:`~.profiles.PROFILES` name (default ``simpler_widowx``).
* ``split``: for the LIBERO family, the vla-eval ``suite`` param
  (``libero_10``, ``libero_spatial_swap``, ...); the profile's default otherwise.
  CALVIN has one split, ``abc_d`` (train on scenes A, B, C, test on D); the
  run spec records it.
* ``trials``, ``max_steps``: override the reference eval's.
* ``gripper``: ``openness`` (default, hiRobot's ``[0, 1]``) or ``raw``.
* ``render``: vla-eval render backend, ``gpu`` (default) or ``cpu``.
* ``params``: a JSON object merged into the vla-eval benchmark's constructor
  params, e.g. ``-o 'params={"success_mode": "early_stop"}'``. The keys a
  model server would send as ``observation_params`` (SimplerEnv's
  ``success_mode``, ``max_episode_steps``, ``gripper_mode``, ``send_state``)
  go here: in hiBench the run config, not the policy, fixes the protocol.

Trial ``k`` is vla-eval's ``episode_idx = k``. The verdict is vla-eval's
``get_step_result()["success"]`` on the step that ends the episode; a budget
cut before that step fails. For the LIBERO family the env is reseeded with
the profile's ``seed`` (7) before every reset, so an episode does not depend on
the ones run before it; vla-eval seeds once per task, when it builds the env.
Protocol defaults and their sources are in :mod:`~.profiles`.

Chained benchmarks (CALVIN): one task per chain, named as vla-eval names them
(``seq_0000`` ..), so listing them needs no simulator. One chain is one episode;
the instruction changes to the next subtask's when one is completed, and that
first observation carries ``extra["episode_restart"] = True``. Success is the
whole chain. Each episode also reports ``completed_subtasks`` (0-5; its mean is
CALVIN's average length), ``avg_len`` (the same value under CALVIN's name), and
``success_at_k`` (``completed_subtasks >= k``; its mean is CALVIN's success
rate at chain position ``k``).
"""

from __future__ import annotations

import os
from typing import Any

from hirobot import Robot

from hibench.benchmark import Benchmark
from hibench.benchmarks._gripper import gripper_mode
from hibench.benchmarks.vla_eval.driver import VlaEvalRobot, build_benchmark
from hibench.benchmarks.vla_eval.profiles import PROFILES, Profile
from hibench.registry import register_benchmark
from hibench.types import Task


@register_benchmark("vla_eval")
class VlaEvalBenchmark(Benchmark):
    """A vla-evaluation-harness benchmark; options ``suite``, ``split``, ``params``, ``gripper``."""

    report_groups = ("suite",)

    def __init__(self, **options: Any) -> None:
        super().__init__(**options)
        name = str(self.options.get("suite", "simpler_widowx"))
        if name not in PROFILES:
            raise ValueError(f"unknown vla_eval suite {name!r}; one of {sorted(PROFILES)}")
        self.profile: Profile = PROFILES[name]
        self.split = str(self.options.get("split", self.profile.default_split))
        if self.split != self.profile.default_split and not self.profile.split_param:
            if not self.profile.default_split:
                raise ValueError(f"vla_eval suite {name!r} has no splits")
            raise ValueError(f"vla_eval suite {name!r} has only split "
                             f"{self.profile.default_split!r}, got {self.split!r}")
        if self.split and not self.profile.split_param:
            # A split no constructor param selects (CALVIN's abc_d) is named in the spec.
            self.options["split"] = self.split
        self.gripper = gripper_mode(self.options.get("gripper", "openness"))
        self.render = str(self.options.get("render", "gpu"))
        extra = self.options.get("params") or {}
        if not isinstance(extra, dict):
            raise TypeError(f"params must be a JSON object, got {extra!r}")
        self.params: dict[str, Any] = {**self.profile.params, **extra}
        if self.profile.split_param:
            self.params[self.profile.split_param] = self.split
        self._tasks: list[Task] | None = None

    def _task_list(self) -> list[tuple[str, str, dict[str, Any]]]:
        """``(name, instruction, params)`` per task; asks vla-eval when the list is not static."""
        if self.profile.tasks:
            return list(self.profile.tasks)
        if self.profile.chain:
            n = int(self.params["num_sequences"])
            return [(f"seq_{i:04d}", f"chain {i} of {self.profile.chain} subtasks", {})
                    for i in range(n)]
        bench = build_benchmark(self.profile, self.params, self.render)
        try:
            return [(str(t["name"]), str(t.get("name", "")), {}) for t in bench.get_tasks()]
        finally:
            bench.cleanup()

    def tasks(self) -> list[Task]:
        if self._tasks is None:
            trials = int(self.options.get("trials", self.profile.trials))
            max_steps = int(self.options.get("max_steps", self.profile.budget(self.split)))
            suite = self.split if self.profile.split_param else self.profile.name
            self._tasks = [
                Task(i, name, instruction, max_steps=max_steps, trials=trials,
                     tags={"suite": suite, "source": "vla-eval", "scale": "L2",
                           "interface": "cartesian_delta"})
                for i, (name, instruction, _) in enumerate(self._task_list())
            ]
        return self._tasks

    def episode_seed(self, task: Task, trial: int) -> int:
        """vla-eval's ``episode_idx``: the trial index."""
        return trial

    def make_robot(self, task: Task) -> VlaEvalRobot:
        if self.profile.tasks:
            params = {**self.params, **self.profile.tasks[task.task_id][2]}
            name = None
        else:
            params, name = self.params, task.name
        from_env = {k: os.environ[v] for k, v in self.profile.env_params.items()
                    if k not in params and v in os.environ}
        params = {**from_env, **params}
        return VlaEvalRobot(self.profile, params, task=name, gripper=self.gripper,
                            render=self.render)

    def metrics(self) -> dict[str, bool]:
        """Chained benchmarks: completed subtasks per chain and success per chain position."""
        n = self.profile.chain
        if not n:
            return {}
        return {"completed_subtasks": True, "avg_len": True,
                **{f"success_at_{k}": True for k in range(1, n + 1)}}

    def episode_metrics(self, robot: Robot, task: Task, ended: str) -> dict[str, float]:
        n = self.profile.chain
        if not n:
            return {}
        done = int(robot.completed_subtasks)
        return {"completed_subtasks": float(done), "avg_len": float(done),
                **{f"success_at_{k}": float(done >= k) for k in range(1, n + 1)}}
