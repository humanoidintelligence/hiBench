"""The evaluator: the robot a policy is handed, which enforces the protocol and keeps score.

An :class:`Evaluator` wraps a benchmark's environment driver (or, on a real robot,
the policy's own robot). It is a hiRobot :class:`~hirobot.Layer`, so it is itself a
``Robot`` and a policy drives it exactly like any other robot, with no benchmark
API. As a layer it passes the wrapped robot's declarations (embodiment, action
modes, motion spaces, direct joints, cameras, microphones, speakers, ...), its
clock (``now()``, the simulator's time in simulation), observations, status and
skills up unchanged, and its ``estop()`` stops the wrapped robot first. Commands
go down through the wrapped robot's own ``send_action``, so its safety gate and
command arbiter still check them. Around that it:

* forces the protocol's seed: ``reset(seed)`` ignores the seed asked for and
  uses the episode's, and a reset after the first action is refused, so a
  policy cannot re-roll a scene;
* counts every ``send_action`` and every ``idle_step()`` that reaches the robot
  against ``max_steps`` and times the episode against ``max_wall_s``. An idle
  step advances the simulation like an action does, so it costs a step too;
  otherwise a policy could let simulated time pass without spending its budget;
* latches ``success`` the first step the environment reports it, so a later
  step cannot undo a solved task;
* reports ``done = True`` once the episode is over (success, the
  environment's ``done``, or a budget spent) and refuses further commands
  (``send_action``, ``idle_step``, ``set_gains``, running a skill) with
  :class:`EpisodeOver`; ``hold`` and stopping a skill stay allowed so a policy
  can still settle a real robot;
* for an environment it owns, defers ``disconnect`` to the end of the task, so
  a policy that connects and disconnects every episode does not rebuild a
  simulator scene each time. A robot the policy brought (a real robot) is
  connected and disconnected by the policy alone;
* hides the environment's scoring data: ``reward`` reads ``None`` (the
  ``Robot`` default for "not reported") and the driver attributes in
  :data:`SCORING_ATTRS` (partial-credit scores, subgoal flags, the episode's
  goal, ...) raise ``AttributeError``, so ``getattr(robot, "reward", None)``
  and ``hasattr`` see nothing either. ``success`` and ``done`` stay: they are
  the ``Robot`` contract. ``Benchmark.judge`` and ``episode_metrics`` read the
  hidden attributes through :func:`scoring_view`.

Policies see a plain ``hirobot.Robot``, and no scoring data. Policies that poll
``done`` (a plain observe-act loop, an agent's session) stop on their own when
the evaluator ends an episode; the verdict never depends on what the policy
claims.
"""

from __future__ import annotations

import logging
import time
from typing import Any, Callable

from hirobot import Action, Layer, Robot, RobotFaultError

from hibench.types import Episode

logger = logging.getLogger(__name__)

#: Driver attributes that carry scoring data, which the evaluator does not pass
#: to the policy (``reward`` is hidden as well). A driver that adds such an
#: attribute (a score, a progress fraction, subgoal flags, the goal the verdict
#: measures against) adds its name here; the judge still reads it through
#: :func:`scoring_view`.
SCORING_ATTRS = frozenset({
    "action_goals",          # adroit: goal flag per action
    "completed_subtasks",    # vla_eval (CALVIN): subtasks done
    "constraint_cost",       # vla_arena: safety cost
    "criteria",              # locoman: the task's success criteria
    "episode_fell",          # bigym
    "episode_metrics",       # behavior
    "episode_score",         # robodojo: partial credit, 0-100
    "episode_scores",        # domino
    "episode_success",       # adroit, vln_ce: the protocol's verdict
    "fail_reason",           # domino
    "final_goal_mean",       # adroit: DP3's episode score
    "finish_episode",        # humanoiddojo: closes the episode with a verdict
    "goal_achieved",         # adroit
    "goal_holds",            # libero_mem
    "info",                  # robocasa: the env's step info (success, ...)
    "measure_values",        # vln_ce: SPL, nDTW, ...
    "measures",              # vln_ce
    "n_goal_achieved",       # adroit
    "outcome",               # humanoiddojo: upstream's verdict
    "outcome_status",        # humanoiddojo
    "phase_score",           # humanoiddojo
    "progress",              # locoman: fraction of subtasks done
    "reason",                # humanoiddojo, locoman: why the verdict fell
    "result",                # vla_eval: get_step_result (success, ...)
    "stabilize_steps",       # simple: a metric
    "stage",                 # humanoiddojo: the phase observer's score
    "subgoals_done",         # libero_mem
    "subtasks",              # egobench: subtask flags
    "tiered_success",        # libero_mem
    "vln_episode",           # vln_ce: holds the goals and reference path
})


class EpisodeOver(RuntimeError):
    """A command arrived after the evaluator ended the episode."""

    def __init__(self, reason: str) -> None:
        super().__init__(f"episode over ({reason}); no more commands are accepted")
        self.reason = reason


class ProtocolError(RuntimeError):
    """The policy broke the protocol (e.g. reset the scene mid-episode)."""


class Evaluator(Layer):
    """Wrap ``inner`` so the episodes run on it follow the benchmark protocol.

    A :class:`hirobot.Layer` built directly (not from a config): everything it
    does not intercept is forwarded to ``inner``. It intercepts ``reset``
    (protocol seed), ``send_action`` and ``idle_step`` (refused after the end,
    each counted as a step), ``set_gains`` and the skill ``run_*`` calls
    (refused after the end), ``success`` (latched), ``done`` (the episode
    ended) and ``connect`` / ``disconnect`` (once per task for an owned
    environment). Attributes a driver adds (``instruction``, ...) are read from
    ``inner``, except scoring data: ``reward`` is ``None`` and the names in
    :data:`SCORING_ATTRS` are not there (see :func:`scoring_view`).

    Args:
        inner: The environment driver (``simulated``) or the real robot.
        stop_on_success: End the episode as soon as the environment reports
            success, as LIBERO / RoboCasa evaluation does.
        owns_body: The benchmark built ``inner``: the evaluator defers the policy's
            ``disconnect`` and disconnects it in :meth:`close`. ``False`` for a
            robot the policy brought, whose connection the policy manages.
        clock: Monotonic host time source for ``max_wall_s``; tests inject a
            fake one. It is not the robot's clock (:meth:`now`).
    """

    def __init__(
        self,
        inner: Robot,
        stop_on_success: bool = True,
        owns_body: bool = True,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        super().__init__(inner)
        self.stop_on_success = stop_on_success
        self.owns_body = owns_body
        self._clock = clock
        self.episode: Episode | None = None
        self._last = False
        self._connected = False
        self._reset_done = False
        self.steps = 0
        #: The ``ControlMode`` values of the actions forwarded this episode, in first-use order.
        self.action_modes_used: list[str] = []
        self.ended: str | None = None
        self._success = False
        self._started: float | None = None
        #: ``inner.now()`` at the episode's first reset; the runner turns it into ``sim_s``.
        self.reset_now: float | None = None
        #: Resets that reached inner, over the evaluator's life (a viewer resends the scene).
        self.resets = 0
        # Called with the evaluator after each reset and each counted step (see _notify).
        self._watchers: list[Callable[[Evaluator], None]] = []

    # ----------------------------------------------------------- run control

    def begin(self, episode: Episode, last: bool = False) -> None:
        """Arm the evaluator for ``episode``; called by the runner before the policy runs.

        ``last`` marks the task's final episode: a policy's ``disconnect`` then
        really disconnects, on the policy's own thread (simulators that bind a
        GL context to a thread need that).
        """
        self.episode = episode
        self._last = last
        self._reset_done = False
        self.steps = 0
        self.action_modes_used = []
        self.ended = None
        self._success = False
        self._started = None
        self.reset_now = None

    def finish(self) -> str:
        """Close the episode and return why it ended.

        An episode the policy returned from before any limit ended
        ``policy_returned``.
        """
        self._check_limits()
        if self.ended is None:
            self.ended = "policy_returned"
        return self.ended

    def close(self) -> None:
        """End of task: disconnect an owned body the policy left connected."""
        if self.owns_body and self._connected:
            self._connected = False
            self.inner.disconnect()

    @property
    def wall_s(self) -> float:
        """Seconds since the episode's reset (0 before it)."""
        return 0.0 if self._started is None else self._clock() - self._started

    def _end(self, reason: str) -> None:
        if self.ended is None:
            self.ended = reason

    def _check_limits(self) -> None:
        if self.ended is not None or self.episode is None or not self._reset_done:
            return
        if self._success and self.stop_on_success:
            self._end("success")
        elif self.inner.done:
            self._end("done")
        elif self.episode.max_steps is not None and self.steps >= self.episode.max_steps:
            self._end("max_steps")
        elif self.episode.max_wall_s is not None and self.wall_s >= self.episode.max_wall_s:
            self._end("max_wall_s")

    def _judge_step(self) -> None:
        self.steps += 1
        if self.inner.success:
            self._success = True
        self._check_limits()
        self._notify()

    def _notify(self) -> None:
        # The runner's watchers (``--monitor``'s scene stream), on the policy's thread.
        # Private, so a policy cannot add one; a watcher never fails the episode.
        for watch in self._watchers:
            try:
                watch(self)
            except Exception:
                logger.debug("evaluator watcher failed", exc_info=True)

    def _refuse_if_over(self) -> None:
        if self.episode is None:
            raise ProtocolError("no episode is running; the runner calls begin() first")
        self._check_limits()
        if self.ended is not None:
            raise EpisodeOver(self.ended)

    # ------------------------------------------------------- Robot contract
    # Everything not below is Layer's: declarations, devices, now(), camera_info,
    # observations, status, hold, estop and the skill listings forward to inner.

    @property
    def success(self) -> bool:  # type: ignore[override]
        return self._success

    @property
    def done(self) -> bool:  # type: ignore[override]
        self._check_limits()
        return self.ended is not None

    @property
    def reward(self) -> None:  # type: ignore[override]
        """``None``: the environment's reward is scoring data, not for the policy."""
        return None

    def __getattr__(self, name: str) -> Any:
        # Driver extras (instruction, ...) come from inner. Private names never
        # do: Layer keeps its own state in them, and InnerProxy refuses them.
        # Scoring data never does either (SCORING_ATTRS; scoring_view reads it).
        if name.startswith("_") or name == "inner":
            raise AttributeError(name)
        if name in SCORING_ATTRS:
            raise AttributeError(f"{name} is scoring data; the evaluator does not pass it on")
        return getattr(self.inner, name)

    def connect(self) -> None:
        if not self.owns_body:
            self.inner.connect()
        elif not self._connected:
            self.inner.connect()
            self._connected = True

    def reset(self, seed: int | None = None) -> None:
        """Reset to the episode's protocol seed; ``seed`` is ignored.

        Resetting again before any action is a no-op (the scene is already the
        protocol's), unless an e-stop faulted the robot since: then it resets
        again with the same seed. After an action it raises :class:`ProtocolError`.
        """
        if self.episode is None:
            raise ProtocolError("no episode is running; the runner calls begin() first")
        if self._reset_done:
            if self.steps:
                raise ProtocolError("reset after the episode started; one scene per episode")
            if self.fault is None:
                return
        if self.owns_body:
            self.connect()
        self.inner.reset(self.episode.seed)
        self.resets += 1
        if not self._reset_done:
            self._reset_done = True
            self._started = self._clock()
            self.reset_now = self.inner.now()
        self._notify()

    def _refuse_command(self, what: str) -> None:
        self._refuse_if_over()
        if not self._reset_done:
            raise ProtocolError(f"{what} before reset; reset() starts the episode")

    def send_action(self, action: Action) -> None:
        # Overridden (not ``_send_action``) because inner's own send_action runs
        # its safety gate; the evaluator only decides whether to forward.
        self._refuse_command("send_action")
        if self.fault is not None:  # this layer's fault or inner's (Layer.fault)
            raise RobotFaultError(f"{type(self).__name__} is in a fault state "
                                  f"({self.fault}); call reset() first")
        self.inner.send_action(action)
        mode = getattr(action.mode, "value", str(action.mode))
        if mode not in self.action_modes_used:
            self.action_modes_used.append(mode)
        self._judge_step()

    def idle_step(self) -> None:
        """Let one control period pass on inner; counts as a step like ``send_action``.

        An idle step advances a simulator as far as an action does, so it
        spends ``max_steps`` too: otherwise a policy could let the scene run
        for free.
        """
        self._refuse_command("idle_step")
        self.inner.idle_step()
        self._judge_step()

    def set_gains(self, kp, kd) -> None:
        self._refuse_if_over()
        super().set_gains(kp, kd)

    # Skills: list / stop / status are Layer's and forward freely (stopping
    # settles the robot, like ``hold``); every run is refused once the episode
    # has ended.

    def run_onboard_skill(self, name, args=None):
        self._refuse_if_over()
        return super().run_onboard_skill(name, args)

    def run_layer_skill(self, name, args=None):
        self._refuse_if_over()
        return super().run_layer_skill(name, args)

    def run_robot_skill(self, name, args=None):
        self._refuse_if_over()
        return super().run_robot_skill(name, args)

    def disconnect(self) -> None:
        """Owned inner: deferred to the end of the task, except in its last episode."""
        if not self.owns_body:
            self.inner.disconnect()
        elif self._last:
            self.close()


class _ScoringView:
    """The evaluator as the judge sees it: scoring data included (see :func:`scoring_view`)."""

    def __init__(self, evaluator: Evaluator) -> None:
        object.__setattr__(self, "_evaluator", evaluator)

    @property
    def reward(self) -> Any:
        return self._evaluator.inner.reward

    def __getattr__(self, name: str) -> Any:
        if name in SCORING_ATTRS:
            return getattr(self._evaluator.inner, name)
        return getattr(self._evaluator, name)

    def __setattr__(self, name: str, value: Any) -> None:
        raise AttributeError("the scoring view is read-only")

    def __repr__(self) -> str:
        return f"scoring_view({self._evaluator!r})"


def scoring_view(evaluator: Evaluator) -> Any:
    """The robot ``Benchmark.judge`` and ``episode_metrics`` are given.

    Reads like ``evaluator`` (latched ``success``, ``steps``, ``ended``, driver
    attributes), plus what the evaluator hides from the policy: ``reward`` and
    the names in :data:`SCORING_ATTRS`, read from the wrapped driver. Never
    handed to the policy.
    """
    return _ScoringView(evaluator)
