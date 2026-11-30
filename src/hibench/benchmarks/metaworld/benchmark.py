"""``metaworld``: Meta-World MT50 (Sawyer arm, 50 tabletop tasks) with language instructions.

Protocol, following starVLA's MT50 eval client
(``examples/simBenchmarks/MetaWorld/eval_files/eval_metaworld.py``, ``Args``
and ``eval_metaworld``), the setup VLA papers report Meta-World by difficulty
bucket with (Evo-1's ``MetaWorld_evaluation/mt50_evo1_client_prompt.py`` and
FabriVLA, arXiv 2607.08575, use the same seed, budget and episode count):

* tasks: the 50 MT50 tasks in Meta-World's MT50 order, tagged with the
  difficulty bucket of Seo et al. 2022 (28 easy, 11 medium, 6 hard, 5 very hard);
* trials: 10 per task; trial ``k`` gets the goal starVLA's episode ``k`` gets
  under seed 4042 (see the driver);
* 1 settle step after each reset, in the driver;
* step budget 400 (Meta-World's own truncation is at 500);
* an episode ends as soon as Meta-World reports success.

The papers' headline number is the mean of the four bucket success rates,
which ``groups()["bucket"]`` gives per bucket (``micro_success_rate`` there is
the bucket's pooled rate, as starVLA computes it).

Options (``hibench run metaworld -o key=value``):

* ``trials``: episodes per task (10);
* ``max_steps``: step budget (400);
* ``bucket``: keep only one difficulty bucket's tasks (``easy``, ``medium``,
  ``hard``, ``very_hard``); task ids stay the MT50 indices;
* ``gripper``: how the policy's ``Action.gripper`` is read. ``openness``
  (default) is hiRobot's opening in ``[0, 1]`` (0 closed, 1 open); ``raw``
  is Meta-World's own ``[-1, 1]`` (+1 closed);
* ``camera`` (``corner2``), ``camera_pos`` (e.g. ``[0.75,0.075,0.7]``, LeRobot's
  moved corner2), ``resolution`` (480), ``goal_seed`` (4042), ``settle_steps`` (1).
"""

from __future__ import annotations

from hibench.benchmark import Benchmark
from hibench.benchmarks._gripper import gripper_mode
from hibench.benchmarks.metaworld.driver import GOAL_SEED, MetaWorldRobot
from hibench.benchmarks.metaworld.tasks import BUCKETS, MT50_TASKS
from hibench.registry import register_benchmark
from hibench.types import Task

#: Episodes per task in the reference eval.
TRIALS = 10

#: Step budget per episode in the reference eval.
MAX_STEPS = 400


@register_benchmark("metaworld")
class MetaWorldBenchmark(Benchmark):
    """The Meta-World MT50 tasks, one hiRobot driver per task."""

    report_groups = ("bucket",)

    def __init__(self, **options) -> None:
        super().__init__(**options)
        self.gripper = gripper_mode(self.options.get("gripper", "openness"))
        self.bucket = self.options.get("bucket")
        if self.bucket is not None and self.bucket not in BUCKETS:
            raise ValueError(f"bucket must be one of {BUCKETS}, got {self.bucket!r}")

    def tasks(self) -> list[Task]:
        trials = int(self.options.get("trials", TRIALS))
        max_steps = int(self.options.get("max_steps", MAX_STEPS))
        return [
            Task(i, name, instruction, max_steps=max_steps, trials=trials,
                 tags={"bucket": bucket, "scale": "L2", "interface": "cartesian_delta"})
            for i, (name, instruction, bucket) in enumerate(MT50_TASKS)
            if self.bucket is None or bucket == self.bucket
        ]

    def episode_seed(self, task: Task, trial: int) -> int:
        """The trial index: the driver gives it starVLA's goal for that episode."""
        return trial

    def make_robot(self, task: Task) -> MetaWorldRobot:
        o = self.options
        return MetaWorldRobot(
            task=task.name,
            gripper=self.gripper,
            camera=str(o.get("camera", "corner2")),
            camera_pos=o.get("camera_pos"),
            resolution=int(o.get("resolution", 480)),
            goal_seed=int(o.get("goal_seed", GOAL_SEED)),
            settle_steps=int(o.get("settle_steps", 1)),
        )
