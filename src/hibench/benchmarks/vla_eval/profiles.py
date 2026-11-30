"""Which vla-evaluation-harness benchmarks the bridge runs, and the protocol of each.

A :class:`Profile` names one vla-eval ``StepBenchmark`` class and fixes what
the bridge cannot read from it: the task list (when it is static), the trials
and step budget of the published eval, the gripper conversion, and the control
period. The defaults follow vla-evaluation-harness ``b04a26b``
(``configs/benchmarks/<x>/*.yaml``, ``src/vla_eval/benchmarks/<x>/benchmark.py``).

Gripper: hiBench actions carry hiRobot's opening ``g`` in ``[0, 1]`` (0 closed,
1 open). ``to_raw`` turns it into the last entry of the 7-D action the vla-eval
benchmark's ``step`` takes; that ``step`` then maps it onto the simulator:

* SimplerEnv (``simpler/benchmark.py:283-299``): the raw value is an opening in
  ``[0, 1]`` already. ``binary`` mode sends the env ``+1`` (open) when it is
  above 0.5, else ``-1``; ``sticky`` mode (Google Robot) turns it into a relative
  command held for 15 steps. So ``to_raw(g) = g``.
* LIBERO family (``libero/benchmark.py:231-236``): the raw value is LIBERO's
  ``[-1, 1]``, ``-1`` open; vla-eval sends ``-1`` when it is below 0, else ``+1``.
  So ``to_raw(g) = 1 - 2g``, the same as hiBench's native ``libero`` driver.
* RoboCasa (``robocasa/benchmark.py:247``): the raw value goes to robosuite's
  Panda gripper, which reads its sign, ``-1`` open (``PandaGripper.format_action``).
  So ``to_raw(g) = 1 - 2g`` too.
* CALVIN (``calvin/benchmark.py:600-620``): the raw value is CALVIN's ``[-1, 1]``,
  ``-1`` closed; vla-eval sends ``+1`` when it is above 0, else ``-1``. So
  ``to_raw(g) = 2g - 1``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable

#: The default vla-eval orchestrator step bound when a benchmark declares none
#: (``orchestrator.py:362``).
DEFAULT_MAX_STEPS = 300


def _identity(g: float) -> float:
    return float(g)


def _libero_raw(g: float) -> float:
    return 1.0 - 2.0 * float(g)


def _calvin_raw(g: float) -> float:
    return 2.0 * float(g) - 1.0


@dataclass(frozen=True)
class Profile:
    """One vla-eval benchmark behind the bridge.

    Attributes:
        name: The ``suite`` option that selects it.
        cls: ``module:Class`` of the vla-eval ``StepBenchmark``.
        trials: Episodes per task in the reference config (``episodes_per_task``).
        control_hz: Control rate; the driver's ``now()`` advances ``1 / control_hz``
            per step (vla-eval's ``step_dt``; SimplerEnv sets it per robot).
        to_raw: hiRobot gripper opening -> the benchmark's raw gripper value.
        params: Constructor params every task gets.
        tasks: Static ``(name, instruction, params)`` per task, for benchmarks
            that take one task per instance (SimplerEnv). Empty: the task list
            comes from the benchmark's own ``get_tasks()`` (needs the simulator).
        split_param: Constructor param the ``split`` option sets (``"suite"``
            for the LIBERO family), and its default.
        max_steps: Step budget per split, else ``default_max_steps``; ``0`` leaves
            the end to the environment (SimplerEnv's prepackaged
            ``max_episode_steps`` truncates; vla-eval's metadata reports
            ``max_steps: None`` there, so its orchestrator sets no bound either).
        reseed_env: Reseed the env before every reset (LIBERO family; see the driver).
        cameras: ``(name, width, height)`` of each image the benchmark sends,
            under vla-eval's key.
        source: The reference config, for the docstring and results.
        chain: Subtasks per episode for a chained benchmark (CALVIN: 5); the
            benchmark then reports how many were completed. ``0``: not chained.
        env_params: Constructor param -> environment variable that supplies it
            when the run does not (machine paths, kept out of the run spec).
    """

    name: str
    cls: str
    trials: int
    control_hz: int
    to_raw: Callable[[float], float]
    params: dict[str, Any] = field(default_factory=dict)
    tasks: tuple[tuple[str, str, dict[str, Any]], ...] = ()
    split_param: str = ""
    default_split: str = ""
    max_steps: dict[str, int] = field(default_factory=dict)
    default_max_steps: int = DEFAULT_MAX_STEPS
    reseed_env: bool = False
    cameras: tuple[tuple[str, int, int], ...] = ()
    source: str = ""
    chain: int = 0
    env_params: dict[str, str] = field(default_factory=dict)

    def budget(self, split: str) -> int:
        """Step budget for ``split``: the exact split, else the base suite it starts with.

        LIBERO-Pro names its splits ``<base suite>_<perturbation>`` and keeps the
        base suite's budget (``libero_pro/benchmark.py:120``).
        """
        if split in self.max_steps:
            return self.max_steps[split]
        for base, steps in self.max_steps.items():
            if split.startswith(base + "_"):
                return steps
        return self.default_max_steps


_SIMPLER = "vla_eval.benchmarks.simpler.benchmark:SimplerEnvBenchmark"

#: SimplerEnv visual-matching tasks (``configs/benchmarks/simpler/widowx_vm.yaml``).
#: Instructions are SimplerEnv's (``env.get_language_instruction()``).
WIDOWX_TASKS = (
    ("stack_green_cube", "stack the green block on the yellow block",
     {"task_name": "widowx_stack_cube"}),
    ("put_carrot_on_plate", "put carrot on plate", {"task_name": "widowx_carrot_on_plate"}),
    ("put_spoon_on_tablecloth", "put the spoon on the towel",
     {"task_name": "widowx_spoon_on_towel"}),
    ("put_eggplant_in_basket", "put eggplant into yellow basket",
     {"task_name": "widowx_put_eggplant_in_basket"}),
)

#: ``configs/benchmarks/simpler/google_robot_vm.yaml``. Instructions vary per
#: episode (object, drawer); the driver reports the env's.
GOOGLE_ROBOT_TASKS = (
    ("pick_coke_can", "pick coke can", {"task_name": "google_robot_pick_coke_can"}),
    ("pick_object", "pick object", {"task_name": "google_robot_pick_object"}),
    ("move_near", "move object near object", {"task_name": "google_robot_move_near"}),
    ("open_drawer", "open drawer", {"task_name": "google_robot_open_drawer"}),
    ("close_drawer", "close drawer", {"task_name": "google_robot_close_drawer"}),
    ("place_in_closed_drawer", "place object into drawer",
     {"task_name": "google_robot_place_in_closed_drawer"}),
)

#: ``libero/benchmark.py:48``: the longest training demo per suite plus margin.
LIBERO_MAX_STEPS = {
    "libero_spatial": 220,
    "libero_object": 280,
    "libero_goal": 300,
    "libero_10": 520,
    "libero_90": 400,
}

#: LIBERO-family params of the reference configs (``seed: 7``, ``num_steps_wait: 10``).
#: The bridge also asks for the wrist image and the 8-D state, which are only
#: extra observation keys.
_LIBERO_PARAMS = {"seed": 7, "num_steps_wait": 10, "send_wrist_image": True, "send_state": True}

_LIBERO_CAMERAS = (("agentview", 256, 256), ("wrist", 256, 256))

#: The original RoboCasa (v0.2) atomic tasks, one per instance (``robocasa/benchmark.py:40``:
#: robocasa's ``SINGLE_STAGE_TASK_DATASETS`` minus ``NavigateKitchen``). Instructions vary per
#: episode (objects, fixtures); the driver reports the env's ``ep_meta["lang"]``.
ROBOCASA_TASKS = tuple((t, t, {"tasks": [t]}) for t in (
    "PnPCounterToCab", "PnPCabToCounter", "PnPCounterToSink", "PnPSinkToCounter",
    "PnPCounterToMicrowave", "PnPMicrowaveToCounter", "PnPCounterToStove", "PnPStoveToCounter",
    "OpenSingleDoor", "CloseSingleDoor", "OpenDoubleDoor", "CloseDoubleDoor",
    "OpenDrawer", "CloseDrawer", "TurnOnSinkFaucet", "TurnOffSinkFaucet", "TurnSinkSpout",
    "TurnOnStove", "TurnOffStove", "CoffeeSetupMug", "CoffeeServeMug", "CoffeePressButton",
    "TurnOnMicrowave", "TurnOffMicrowave",
))

#: ``configs/benchmarks/robocasa/eval.yaml``: PandaOmron, 128 px, held-out objects (split B)
#: in the five evaluation scenes. The config leaves ``seed: null`` (unseeded); the bridge sets
#: ``seed: 0``, so episode ``k`` draws its scene from ``seed + k`` (``robocasa/benchmark.py:224``)
#: and does not depend on the episodes run before it.
_ROBOCASA_PARAMS = {"robot": "PandaOmron", "camera_size": 128, "obj_instance_split": "B",
                    "eval_scenes": True, "seed": 0, "send_state": True}

#: CALVIN ABC->D (``configs/benchmarks/calvin/eval.yaml``, ``calvin/benchmark.py``):
#: one vla-eval task per chain (``seq_0000`` .. ``seq_0999``), one episode each.
#: The env is scene D (the validation config pins ``calvin_scene_D``); the
#: ``abc_d`` split only names the training split the scores assume. Budget: 360
#: steps per subtask, which vla-eval enforces, so 5 x 360 for the chain
#: (``get_metadata``; CALVIN ``evaluate_policy.py:38``). 30 Hz (240 Hz physics,
#: action repeat 8).
CALVIN = Profile(
    name="calvin", cls="vla_eval.benchmarks.calvin.benchmark:CALVINBenchmark",
    trials=1, control_hz=30, to_raw=_calvin_raw,
    params={"num_sequences": 1000, "seed": 0, "send_wrist_image": True, "send_state": True},
    default_split="abc_d", default_max_steps=5 * 360,
    cameras=(("rgb_static", 200, 200), ("rgb_gripper", 200, 200)),
    source="configs/benchmarks/calvin/eval.yaml", chain=5,
    env_params={"dataset_path": "CALVIN_DATASET_PATH"},
)

PROFILES: dict[str, Profile] = {
    p.name: p
    for p in (
        Profile(
            name="simpler_widowx", cls=_SIMPLER, trials=24, control_hz=5, to_raw=_identity,
            default_max_steps=0,
            tasks=WIDOWX_TASKS, cameras=(("primary", 640, 480),), source="configs/benchmarks/simpler/widowx_vm.yaml",
        ),
        Profile(
            name="simpler_google_robot", cls=_SIMPLER, trials=24, control_hz=3, to_raw=_identity,
            default_max_steps=0,
            tasks=GOOGLE_ROBOT_TASKS, cameras=(("primary", 640, 512),), source="configs/benchmarks/simpler/google_robot_vm.yaml",
        ),
        Profile(
            # Each task ends at its robocasa registry horizon (300-1000 steps): max_steps 0.
            name="robocasa", cls="vla_eval.benchmarks.robocasa.benchmark:RoboCasaBenchmark",
            trials=50, control_hz=20, to_raw=_libero_raw, params=_ROBOCASA_PARAMS,
            default_max_steps=0, tasks=ROBOCASA_TASKS,
            cameras=(("robot0_agentview_left", 128, 128), ("robot0_eye_in_hand", 128, 128)),
            source="configs/benchmarks/robocasa/eval.yaml",
        ),
        Profile(
            name="libero", cls="vla_eval.benchmarks.libero.benchmark:LIBEROBenchmark",
            trials=50, control_hz=20, to_raw=_libero_raw, params=_LIBERO_PARAMS,
            split_param="suite", default_split="libero_spatial", max_steps=LIBERO_MAX_STEPS,
            reseed_env=True, cameras=_LIBERO_CAMERAS, source="configs/benchmarks/libero/all.yaml",
        ),
        Profile(
            name="libero_plus", cls="vla_eval.benchmarks.libero_plus.benchmark:LIBEROPlusBenchmark",
            trials=1, control_hz=20, to_raw=_libero_raw, params=_LIBERO_PARAMS,
            split_param="suite", default_split="libero_spatial", max_steps=LIBERO_MAX_STEPS,
            reseed_env=True, cameras=_LIBERO_CAMERAS, source="configs/benchmarks/libero_plus/all.yaml",
        ),
        Profile(
            name="libero_pro", cls="vla_eval.benchmarks.libero_pro.benchmark:LIBEROProBenchmark",
            trials=50, control_hz=20, to_raw=_libero_raw, params=_LIBERO_PARAMS,
            split_param="suite", default_split="libero_spatial_with_mug",
            max_steps=LIBERO_MAX_STEPS, reseed_env=True, cameras=_LIBERO_CAMERAS, source="configs/benchmarks/libero_pro/eval.yaml",
        ),
        Profile(
            name="libero_mem", cls="vla_eval.benchmarks.libero_mem.benchmark:LIBEROMemBenchmark",
            trials=50, control_hz=20, to_raw=_libero_raw, params=_LIBERO_PARAMS,
            split_param="suite", default_split="libero_mem", default_max_steps=1000,
            reseed_env=True, cameras=_LIBERO_CAMERAS, source="configs/benchmarks/libero_mem/eval.yaml",
        ),
        CALVIN,
    )
}
