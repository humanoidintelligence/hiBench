"""``locomanilab``: LocoManiLab's 234 G1 loco-manipulation tasks (robosuite, a WBC).

Protocol, following LocoManiLab's own eval (``lab eval --task``, the table in
``src/locomanilab/benchmark/tasks.yaml`` and ``src/locomanilab/runtime/sim_client.py``
at commit ``306d62d``):

* tasks: the 234 tasks of the benchmark table (:mod:`.tasks`), 102 atomic and 132
  composite, split seen / unseen_task / unseen_scene;
* trials: the task's ``episodes`` (20 for the seen atomic/composite tasks, 10 for
  the held-out splits); trial ``k`` is episode ``k``, whose reset jitter is seeded
  with ``jitter_seed + k`` (``jitter_seed`` 0), so a scene is fixed and perturbed
  the way collection did (:mod:`.driver`);
* step budget: the task's ``max_steps`` (its own, sized for the WBC's settling
  window plus the trajectory);
* an episode ends as soon as the env's ``_check_success`` passes;
* metric ``genuine``: a success of at least the task's ``genuine_min_steps`` control
  steps, the way upstream separates genuine successes from ones that spawned in the
  goal state (short successes).

The whole-body controller is the benchmark's SONIC ``v1_1`` by default (``motion_token``
actions); ``-o wbc=heft`` (``ref_qpos``) and ``-o wbc=amo`` (``velocity_cmd``) select the
other controllers the datasets were collected through. See :mod:`.actions`.

Options (``hibench run locomanilab -o key=value``):

* ``wbc``: whole-body controller, ``sonic`` (default), ``heft`` or ``amo``;
* ``trials``: episodes per task (default: each task's own ``episodes``);
* ``max_steps``: one step budget for every task (default: each task's own);
* ``root``: the LocoManiLab checkout (default ``$LOCOMANILAB_ROOT``);
* ``inference_backend``: the WBC's onnxruntime backend (default: GPU when available).
"""

from __future__ import annotations

from typing import Any

from hibench.benchmark import Benchmark
from hibench.benchmarks.locomanilab.actions import WBCS
from hibench.benchmarks.locomanilab.tasks import TASKS
from hibench.registry import register_benchmark
from hibench.types import Task

#: WBC -> the ``interface`` tag (the action space a policy must emit, see :mod:`.actions`).
_INTERFACE = {"sonic": "motion_latent", "heft": "motion_clip",
              "amo": "base_velocity+position"}


@register_benchmark("locomanilab")
class LocoManiLabBenchmark(Benchmark):
    """LocoManiLab (Gamma Robotics): Unitree G1 loco-manipulation under a whole-body controller.

    Options ``wbc``, ``trials``, ``max_steps``, ``root``, ``inference_backend``.
    """

    name = "locomanilab"
    version = 1
    report_groups = ("type", "split")

    def __init__(self, **options: Any) -> None:
        super().__init__(**options)
        self.wbc = str(options.get("wbc", "sonic"))
        if self.wbc not in WBCS:
            raise ValueError(f"wbc must be one of {sorted(WBCS)}, got {self.wbc!r}")
        trials = options.get("trials")
        self.trials = int(trials) if trials is not None else None
        if self.trials is not None and self.trials < 1:
            raise ValueError(f"trials must be at least 1, got {self.trials}")
        self.step_override = options.get("max_steps")
        self.root = options.get("root")
        self.inference_backend = options.get("inference_backend")

    def tasks(self) -> list[Task]:
        override = self.step_override
        interface = _INTERFACE[self.wbc]
        return [
            Task(task_id=i, name=name, instruction=prompt,
                 max_steps=int(override) if override is not None else max_steps,
                 trials=self.trials if self.trials is not None else episodes,
                 tags={"env": env, "scene_id": str(scene_id), "type": task_type,
                       "split": split, "genuine_min_steps": str(genuine_min_steps),
                       "scale": "L4", "interface": interface})
            for i, (name, env, scene_id, task_type, split, episodes, max_steps,
                    genuine_min_steps, prompt) in enumerate(TASKS)
        ]

    def make_robot(self, task: Task) -> Any:
        from hibench.benchmarks.locomanilab.driver import LocoManiLabRobot

        return LocoManiLabRobot(
            env=task.tags["env"], scene_id=int(task.tags["scene_id"]),
            wbc=self.wbc, prompt=task.instruction, root=self.root,
            inference_backend=self.inference_backend)

    def metrics(self) -> dict[str, bool]:
        return {"genuine": True}

    def episode_metrics(self, robot: Any, task: Task, ended: str) -> dict[str, float]:
        threshold = int(task.tags["genuine_min_steps"])
        genuine = bool(robot.success) and robot.steps >= threshold
        return {"genuine": float(genuine)}
