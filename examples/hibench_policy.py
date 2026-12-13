"""Template for a method repo's ``examples/benchmark/hibench_policy.py``, asking a server.

When a method and a benchmark cannot share one environment (different numpy,
torch, simulator pins), the method runs as a server in its own environment and
hiBench runs this thin policy in the benchmark's environment. Copy the file to
``<your repo>/examples/benchmark/hibench_policy.py``, outside your core package, so the
package never imports hiBench, and name the class by path::

    # the method's environment: your server, listening on 127.0.0.1:8011
    # the benchmark's environment
    hibench run reach --policy <your checkout>/examples/benchmark/hibench_policy.py:RemotePolicy \
        -p endpoint=http://127.0.0.1:8011 -p model=my-model-v1

The wire protocol here is a placeholder: ``POST /reset`` once per episode and
``POST /act`` once per step, JSON over ``urllib`` (numpy comes with hiRobot).
Each method keeps its own protocol (hiVLA's ``VlaClient``, an agent's MCP
session) and replaces :meth:`RemotePolicy._post` and the two payloads. Send what your model
needs (camera images are left out here; ``observation.images`` holds them).

Options (``-p key=value``, strings):

* ``endpoint`` (required): where the server is. It is a location option
  (:attr:`hibench.Policy.location_options`), kept out of the run's identity,
  so workers on different ports still merge and a run resumes on a new port.
* ``model``: which model is evaluated. It is in the identity, so give each
  model or checkpoint its own value.
* ``timeout``: seconds per request (default 10).

The file imports nothing from its own directory: hiBench loads it under a
module name of its own, and its directory is not on ``sys.path``. Do not call
it ``hibench.py``, which would shadow the hiBench package.
"""

from __future__ import annotations

import json
import urllib.request
from typing import Any

import numpy as np
from hirobot import Action, ControlMode, Observation, Robot

from hibench import Episode, Policy, SelfReport


class RemotePolicy(Policy):
    """Sends each observation to a server and executes the joint target it returns."""

    # The name in the run's identity, the same from any checkout.
    name = "remote_example"
    # "timeout" says how to reach the server too, so it stays out of the identity.
    location_options = ("endpoint", "timeout")

    def setup(self) -> None:
        endpoint = self.options.get("endpoint")
        if not endpoint:
            raise ValueError("RemotePolicy needs -p endpoint=http://HOST:PORT")
        self._endpoint = str(endpoint).rstrip("/")
        self._timeout = float(self.options.get("timeout", 10))

    def rollout(self, robot: Robot, episode: Episode) -> SelfReport | None:
        # A stateful model starts each episode fresh; the reset, seed and budgets
        # stay with hiBench's evaluator, which the server never sees.
        self._post("/reset", {"task": episode.task.name, "trial": episode.trial})
        return super().rollout(robot, episode)

    def act(self, observation: Observation, episode: Episode) -> Action:
        reply = self._post("/act", {
            "instruction": observation.instruction,
            "joint_pos": [float(q) for q in observation.joint_pos],
        })
        target = np.asarray(reply["joint_target"], dtype=float)
        return Action(mode=ControlMode.POSITION, joint_target=target)

    def _post(self, path: str, payload: dict[str, Any]) -> dict[str, Any]:
        request = urllib.request.Request(
            self._endpoint + path, data=json.dumps(payload).encode(),
            headers={"Content-Type": "application/json"}, method="POST")
        with urllib.request.urlopen(request, timeout=self._timeout) as response:
            return json.loads(response.read() or b"{}")
