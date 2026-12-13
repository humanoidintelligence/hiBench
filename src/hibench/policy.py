"""The policy contract: the robot system under evaluation, seen from the benchmark.

A policy here is the whole system that decides what the robot does during an
episode: a VLA model served by hiVLA, an LLM agent run by hiAgent, a scripted
controller. ``import hibench`` loads none of them. A policy outside hiBench is
named by where its class lives (``--policy path/to/file.py:MyPolicy`` or
``--policy pkg.module:MyPolicy``), or registers through the ``hibench.policies``
entry-point group::

    [project.entry-points."hibench.policies"]
    mypolicy = "mypkg.bench:MyPolicy"

For each episode the runner hands the policy an :class:`~hibench.evaluator.Evaluator`
(a hiRobot ``Robot``) and an :class:`~hibench.types.Episode`. The policy drives
the robot as it would any robot: connect, reset, observe, act, until the
evaluator reports ``done``. Every driver call should happen on the thread that
calls :meth:`Policy.rollout`, or on one thread the policy owns for the whole task,
because simulators such as robosuite bind their GL context to the thread that
created the scene.

The one built-in policy is :class:`IdlePolicy` (``idle``), for checking a suite's
wiring without a model.
"""

from __future__ import annotations

from typing import Any, Callable

from hirobot import Action, ControlMode, Observation, Robot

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

    #: The policy's name in the run identity (:func:`~hibench.runner.run_spec`):
    #: set by :func:`~hibench.registry.register_policy`, or by the class itself
    #: when it is loaded by path. Empty means the class name is used.
    name: str = ""

    #: Where the class was loaded from when named by path (``file.py:Class`` or
    #: ``module:Class``), else ``None``. Recorded in ``meta["policy_source"]``,
    #: outside the identity, so the same file in two checkouts is one run.
    source: str | None = None

    #: Options that say where the system runs, not which system it is: a model or
    #: agent server's address (``-p endpoint=http://127.0.0.1:8011``). They stay out
    #: of the run's identity (:func:`~hibench.runner.run_spec`), so workers that talk
    #: to different servers of one model still merge and a run resumes on a new port;
    #: they are recorded in ``meta["policy_location"]``. The model's identity must
    #: then come from another option (a checkpoint path or hash).
    location_options: tuple[str, ...] = ("endpoint",)

    def __init__(self, act: ActFn | None = None, **options: Any) -> None:
        self.options: dict[str, Any] = dict(options)
        self._act = act

    @property
    def identity_options(self) -> dict[str, Any]:
        """:attr:`options` without the :attr:`location_options`: what tells two systems apart."""
        return {k: v for k, v in self.options.items() if k not in self.location_options}

    @property
    def location(self) -> dict[str, Any]:
        """The :attr:`location_options` that were given: where this system runs."""
        return {k: v for k, v in self.options.items() if k in self.location_options}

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


class IdlePolicy(Policy):
    """The built-in ``idle`` policy: holds the start pose every step. Never solves anything.

    For checking a suite's wiring (seeds, budgets, scene setup) without a
    model: every episode should end at ``max_steps`` or ``max_wall_s``. A robot
    that takes ``POSITION`` actions gets its current joint positions; any other
    (a Cartesian-delta arm such as LIBERO's) gets ``idle_step()``, which the
    evaluator counts as a step too. Registered as ``idle`` by :mod:`hibench`.
    """

    def act(self, observation: Observation, episode: Episode) -> Action:
        return Action(mode=ControlMode.POSITION, joint_target=observation.joint_pos)

    def step(self, robot: Robot, episode: Episode) -> None:
        if ControlMode.POSITION in tuple(robot.action_modes):
            super().step(robot, episode)
        else:
            robot.idle_step()
