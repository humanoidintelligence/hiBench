"""Built-in policies, for checking a suite's wiring without a model.

Real systems under evaluation (a hiVLA model, a hiAgent agent) register through
the ``hibench.policies`` entry-point group; ``import hibench`` does not load
them.
"""

from __future__ import annotations

from hirobot import Action, ControlMode, Observation, Robot

from hibench.policy import Policy
from hibench.registry import register_policy
from hibench.types import Episode


@register_policy("idle")
class IdlePolicy(Policy):
    """Holds the start pose every step. Never solves anything.

    For checking a suite's wiring (seeds, budgets, scene setup) without a
    model: every episode should end at ``max_steps`` or ``max_wall_s``. A robot
    that takes ``POSITION`` actions gets its current joint positions; any other
    (a Cartesian-delta arm such as LIBERO's) gets ``idle_step()``, which the
    evaluator counts as a step too.
    """

    def act(self, observation: Observation, episode: Episode) -> Action:
        return Action(mode=ControlMode.POSITION, joint_target=observation.joint_pos)

    def step(self, robot: Robot, episode: Episode) -> None:
        if ControlMode.POSITION in tuple(robot.action_modes):
            super().step(robot, episode)
        else:
            robot.idle_step()
