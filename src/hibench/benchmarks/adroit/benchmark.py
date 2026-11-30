"""``adroit``: the Adroit dexterous-hand tasks (pen, door, hammer; relocate optional).

The world is Gymnasium-Robotics' ``AdroitHand*-v1`` (gymnasium-robotics 1.4.2),
the MuJoCo port of the mj_envs / D4RL hand manipulation suite (Rajeswaran et
al., RSS 2018). Two protocols, chosen with ``-o protocol=...`` and recorded in
the options, so results of the two never merge:

``dp3`` (default), following DP3 (Ze et al., RSS 2024,
github.com/YanjieZe/3D-Diffusion-Policy), ``diffusion_policy_3d/env_runner/adroit_runner.py``
and its mj_envs fork (``third_party/rrl-dependencies/mj_envs``):

* tasks pen, door, hammer (DP3's Adroit set); 20 episodes each;
* each action is applied twice (``num_repeats=2``, ``env/adroit/adroit.py:231``;
  ``rrl_multicam.py`` ``BasicAdroitEnv.step`` stops the repeats when done);
* budget: mj_envs' TimeLimit (``hand_manipulation_suite/__init__.py``: 100 env
  steps pen, 200 door / hammer / relocate), i.e. 50 / 100 actions; DP3's
  runner ``max_steps: 300`` never binds;
* success: ``goal_achieved`` at the episode's last env step (the runner keeps the
  last ``info["goal_achieved"]``); pen checks orientation only (``pen_v0.py:92``),
  door opens past 1.4 rad (``door_v0.py:77``), hammer and relocate as Gymnasium;
* a dropped pen ends the episode (``pen_v0.py:84``);
* cameras: DP3's ``top`` for door / hammer and its ``vil_camera`` position for
  pen, 84x84 with depth (``gym_util/mjpc_diffusion_wrapper.py``).

DP3 does not seed each episode (one env, reset 20 times); here trial ``k``
resets with seed ``k`` (hiBench's rule), so scores compare with DP3's only
statistically, not episode by episode.

``d4rl``, following D4RL / DAPG (``d4rl/hand_manipulation_suite``,
``hand_dapg/dapg/examples/dapg.txt``): 25 rollouts, one env step per action,
100 (pen) / 200 steps, success when ``goal_achieved`` held on more than 20 (pen)
or 25 (others) steps (``evaluate_success``), Gymnasium's thresholds, and
Gymnasium's ``vil_camera``.

The verdict is :meth:`AdroitRobot.episode_success`, not the latched success:
``stop_on_success`` is off, as both references run every episode to the end.
``metrics``: ``goal_steps`` (env steps with the goal met, DP3's
``mean_n_goal_achieved``).

Options (``hibench run adroit -o key=value``): ``protocol`` (``dp3``),
``task_names`` (a list of names, default pen / door / hammer; ``relocate`` too),
``trials``, ``max_steps`` (actions), ``cameras`` (list, ``[]`` for none),
``resolution`` (84), ``depth`` (true).
"""

from __future__ import annotations

from hirobot import Robot

from hibench.benchmark import Benchmark
from hibench.benchmarks.adroit.driver import RESOLUTION, AdroitRobot
from hibench.benchmarks.adroit.tables import DEFAULT_TASKS, INSTRUCTIONS, PROTOCOLS, TASKS
from hibench.registry import register_benchmark
from hibench.types import Task


@register_benchmark("adroit")
class AdroitBenchmark(Benchmark):
    """The Adroit hand tasks, one Gymnasium-Robotics env per task."""

    stop_on_success = False

    def __init__(self, **options) -> None:
        options.setdefault("protocol", "dp3")
        super().__init__(**options)
        self.protocol_name = str(self.options["protocol"])
        if self.protocol_name not in PROTOCOLS:
            raise ValueError(f"protocol must be one of {sorted(PROTOCOLS)}, "
                             f"got {self.protocol_name!r}")
        self.protocol = PROTOCOLS[self.protocol_name]
        names = self.options.get("task_names", DEFAULT_TASKS)
        if isinstance(names, str):
            names = [n for n in names.split(",") if n]
        unknown = [n for n in names if n not in TASKS]
        if unknown:
            raise ValueError(f"unknown Adroit task(s) {unknown}; tasks: {list(TASKS)}")
        self.task_names = [n for n in TASKS if n in names]

    def tasks(self) -> list[Task]:
        trials = int(self.options.get("trials", self.protocol.trials))
        override = self.options.get("max_steps")
        # Task ids are positions in TASKS, so relocate keeps id 3 whatever is selected.
        return [
            Task(TASKS.index(name), name, INSTRUCTIONS[name],
                 max_steps=int(override) if override is not None
                 else self.protocol.max_steps[name],
                 trials=trials,
                 tags={"scale": "L1", "interface": "position"})
            for name in self.task_names
        ]

    def make_robot(self, task: Task) -> AdroitRobot:
        o = self.options
        return AdroitRobot(
            task=task.name,
            protocol=self.protocol_name,
            cameras=o.get("cameras"),
            resolution=int(o.get("resolution", RESOLUTION)),
            depth=bool(o.get("depth", True)),
        )

    def judge(self, robot: Robot, task: Task, ended: str) -> bool:
        """The protocol's verdict (:meth:`AdroitRobot.episode_success`)."""
        return bool(robot.episode_success())

    def metrics(self) -> dict[str, bool]:
        return {"goal_steps": True}

    def episode_metrics(self, robot: Robot, task: Task, ended: str) -> dict[str, float]:
        return {"goal_steps": float(robot.n_goal_achieved)}
