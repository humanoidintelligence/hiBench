"""``reach``: a dependency-free toy benchmark that exercises the contract end to end.

Each task asks a small kinematic arm to bring its joints to a fixed goal
vector. ``reset(seed)`` draws the start pose from ``seed``, and an episode
succeeds once every joint is within ``tolerance`` of the goal. It needs no
simulator or GPU, so tests and new runners can be checked against it the way
hiRobot's ``sim`` driver is used. Scores on it mean nothing.
"""

from __future__ import annotations

import numpy as np
from hirobot import Action, ControlMode, Embodiment, EmbodimentKind, Joint, Observation, Robot

from hibench.benchmark import Benchmark
from hibench.registry import register_benchmark
from hibench.types import Task

_GOALS = [
    ("reach_zero", [0.0, 0.0, 0.0]),
    ("reach_up", [0.0, 0.8, -0.4]),
    ("reach_left", [0.9, 0.3, 0.0]),
]


class ReachRobot(Robot):
    """Joint-position integrator that judges whether it reached ``goal``."""

    simulated = True
    action_modes = (ControlMode.POSITION,)

    def __init__(self, goal: np.ndarray, instruction: str, tolerance: float = 0.05,
                 max_delta: float = 0.2) -> None:
        self.goal = np.asarray(goal, dtype=float)
        self.instruction = instruction
        self.tolerance = tolerance
        self.max_delta = max_delta
        self._embodiment = Embodiment(
            name="reach-arm",
            kind=EmbodimentKind.ARM,
            floating_base=False,
            control_hz=10,
            joints=[Joint(name=f"joint{i}") for i in range(len(self.goal))],
        )
        self._q = np.zeros(len(self.goal))
        self._t = 0.0

    @property
    def embodiment(self) -> Embodiment:
        return self._embodiment

    def connect(self) -> None:
        pass

    def reset(self, seed: int | None = None) -> None:
        rng = np.random.default_rng(seed)
        self._q = rng.uniform(-1.0, 1.0, size=len(self.goal))
        self._t = 0.0
        self._judge()

    def now(self) -> float:
        """Simulated time: one control period per action since the reset."""
        return self._t

    def get_observation(self) -> Observation:
        return Observation(
            joint_pos=self._q.copy(),
            instruction=self.instruction,
            extra={"goal": self.goal.copy()},
        )

    def _send_action(self, action: Action) -> None:
        self._t += 1.0 / self._embodiment.control_hz
        if action.joint_target is None:
            return
        step = np.clip(np.asarray(action.joint_target) - self._q, -self.max_delta, self.max_delta)
        self._q = self._q + step
        self._judge()

    def _judge(self) -> None:
        err = float(np.max(np.abs(self._q - self.goal)))
        self.success = err <= self.tolerance
        self.done = self.success
        self.reward = -err

    def set_gains(self, kp, kd) -> None:
        pass

    def disconnect(self) -> None:
        pass


@register_benchmark("reach")
class ReachBenchmark(Benchmark):
    """Three joint-space reaching tasks; options ``trials`` (5), ``max_steps`` (30)."""

    def tasks(self) -> list[Task]:
        trials = int(self.options.get("trials", 5))
        max_steps = int(self.options.get("max_steps", 30))
        return [
            Task(i, name, f"move the joints to {goal}", max_steps=max_steps, trials=trials,
                 tags={"scale": "L2", "interface": "position"})
            for i, (name, goal) in enumerate(_GOALS)
        ]

    def make_robot(self, task: Task) -> ReachRobot:
        return ReachRobot(_GOALS[task.task_id][1], task.instruction,
                          tolerance=float(self.options.get("tolerance", 0.05)))
