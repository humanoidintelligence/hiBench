"""The smallest useful hiBench policy: step each joint toward a fixed target.

Run it on the dependency-free ``reach`` suite, naming the class by path::

    hibench run reach --policy examples/my_policy.py:MyPolicy --trials 2
    hibench run reach --policy examples/my_policy.py:MyPolicy -p gain=0.5

A policy subclasses :class:`hibench.Policy` and implements ``act``: one
:class:`hirobot.Action` per :class:`hirobot.Observation`. The default
``rollout`` connects, resets with the episode's seed, calls ``act`` until the
evaluator says ``done`` and disconnects; the evaluator keeps the score.
``-p key=value`` options arrive in ``self.options`` as strings and are part of
the run's identity, so put whatever tells two models apart in them.

``reach`` asks the arm to bring its joints to a goal vector, named in the
episode's instruction. This policy ignores the instruction and always heads for
zero, so it only succeeds on ``reach_zero`` (task 0).
"""

from __future__ import annotations

import numpy as np
from hirobot import Action, ControlMode, Observation

from hibench import Episode, Policy


class MyPolicy(Policy):
    """Moves every joint a fraction ``gain`` of the way to zero each step."""

    # The name in the run's identity. Set it: a class loaded by path otherwise
    # gets its class name, and renaming the class would start a new run.
    name = "my_policy"

    def act(self, observation: Observation, episode: Episode) -> Action:
        gain = float(self.options.get("gain", 1.0))
        q = np.asarray(observation.joint_pos, dtype=float)
        return Action(mode=ControlMode.POSITION, joint_target=q - gain * q)
