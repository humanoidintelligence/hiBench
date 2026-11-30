"""The policy contract: the robot system under evaluation, seen from the benchmark.

A policy here is the whole system that decides what the robot does during an
episode: a VLA model served by hiVLA, an LLM agent run by hiAgent, a scripted
controller. ``import hibench`` loads none of them. Policies in other packages
register through the ``hibench.policies`` entry-point group::

    [project.entry-points."hibench.policies"]
    mypolicy = "mypkg.bench:MyPolicy"

For each episode the runner hands the policy an :class:`~hibench.evaluator.Evaluator`
(a hiRobot ``Robot``) and an :class:`~hibench.types.Episode`. The policy drives
the robot as it would any robot: connect, reset, observe, act, until the
evaluator reports ``done``. Every driver call should happen on the thread that
calls :meth:`Policy.rollout`, or on one thread the policy owns for the whole task,
because simulators such as robosuite bind their GL context to the thread that
created the scene.
"""

from __future__ import annotations

from typing import Any, Callable

from hirobot import Action, Observation, Robot

from hibench.evaluator import EpisodeOver
from hibench.types import Episode, SelfReport

ActFn = Callable[[Observation, Episode], Action]


class Policy:
    """The robot system under evaluation: whatever decides what the robot does in an episode.

    The default :meth:`rollout` connects, resets, then sends ``act(observation,
    episode)`` until the evaluator says ``done``. Override :meth:`act`, or pass
    ``act`` directly. The loop is unpaced, which suits simulators; a policy for a
    real robot paces itself. Systems that do not emit one action per
    observation (an agent, a real-robot stack) override :meth:`rollout` instead.

    Args:
        act: ``act(observation, episode) -> Action``, used when :meth:`act` is
            not overridden.
        options: Policy-specific settings (config path, checkpoint, ...), from
            ``hibench run -p key=value`` or the caller.
    """

    #: Registry name, set by :func:`~hibench.registry.register_policy`.
    name: str = ""

    def __init__(self, act: ActFn | None = None, **options: Any) -> None:
        self.options: dict[str, Any] = dict(options)
        self._act = act

    def setup(self) -> None:
        """Called once before the first episode (connect to model servers, ...)."""

    def act(self, observation: Observation, episode: Episode) -> Action:
        """The action for ``observation``; called once per step by the default :meth:`rollout`.

        Raises:
            NotImplementedError: Neither ``act=`` was passed nor this method
                overridden (and :meth:`rollout` was not overridden either).
        """
        if self._act is None:
            raise NotImplementedError(
                f"policy {self.name or type(self).__name__} has no act: pass act=, "
                "override Policy.act, or override Policy.rollout")
        return self._act(observation, episode)

    def step(self, robot: Robot, episode: Episode) -> None:
        """One control step of the default :meth:`rollout`: observe, :meth:`act`, send."""
        robot.send_action(self.act(robot.get_observation(), episode))

    def rollout(self, robot: Robot, episode: Episode) -> SelfReport | None:
        """Run one episode on ``robot`` and return once it is over.

        Return when ``robot.done`` turns true, when the policy gives up, or when
        a command raises :class:`~hibench.evaluator.EpisodeOver`. The verdict is the
        evaluator's; a returned :class:`~hibench.types.SelfReport` is recorded next
        to it and never scored.
        """
        robot.connect()
        try:
            robot.reset(episode.seed)
            while not robot.done:
                self.step(robot, episode)
        except EpisodeOver:
            pass
        finally:
            robot.disconnect()
        return None

    def robot(self) -> Robot:
        """The policy's own robot, for suites that provide no environment (real robots).

        Raises:
            NotImplementedError: The policy has no robot of its own.
        """
        raise NotImplementedError(f"policy {self.name or type(self).__name__} has no robot")

    def teardown(self) -> None:
        """Called once after the last episode, also when the run fails."""
