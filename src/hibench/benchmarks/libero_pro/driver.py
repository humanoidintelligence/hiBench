"""LIBERO-PRO simulator driver: the LIBERO driver on a LIBERO-PRO suite.

LIBERO-PRO is a fork of LIBERO that registers its perturbed suites in the same
``libero.libero.benchmark`` registry and keeps LIBERO's env, robot, cameras and
controller, so :class:`LiberoProRobot` is :class:`~hibench.benchmarks.libero.LiberoRobot`
with three differences:

* ``suite`` is a LIBERO-PRO suite (``libero_spatial_object``, ``libero_goal_lan``,
  ``libero_10_with_mug``, ...), not one of LIBERO's five;
* ``instruction`` picks the instruction the policy sees. ``"filename"`` (default) is
  the task object's ``language``, derived from the BDDL file name, which is what
  LIBERO-PRO's evaluation (openvla-oft's ``get_libero_env``) and vla-evaluation-harness
  send. LIBERO-PRO keeps the original file names, so for the ``_lan`` and ``_task``
  suites this is the *original* instruction. ``"bddl"`` is the BDDL file's
  ``(:language ...)``, where LIBERO-PRO writes the paraphrase (``_lan``) and the
  new task's instruction (``_task``);
* the import error names the ``libero_pro`` extra.

Reset, observations, actions and the gripper conventions are LIBERO's (see
:mod:`hibench.benchmarks.libero.driver`). LIBERO-PRO, robosuite and torch are
imported in :meth:`connect`; LIBERO-PRO reads ``LIBERO_CONFIG_PATH`` like LIBERO.
"""

from __future__ import annotations

from typing import Any

from hirobot import Embodiment, register_body

from hibench.benchmarks.libero.driver import MAX_STEPS, LiberoRobot
from hibench.benchmarks.libero_pro.tasks import SUITE_TASKS

INSTRUCTION_SOURCES = ("filename", "bddl")


def base_suite(suite: str) -> str:
    """The LIBERO suite a LIBERO-PRO suite perturbs: ``libero_goal_lan`` -> ``libero_goal``."""
    for base in MAX_STEPS:
        if suite.startswith(base + "_"):
            return base
    raise ValueError(f"{suite!r} does not start with a LIBERO suite name")


def perturbation(suite: str) -> str:
    """What the suite changes: ``lan``, ``object``, ``swap``, ``task`` or ``with_<object>``."""
    return suite[len(base_suite(suite)) + 1:]


@register_body("libero_pro")
class LiberoProRobot(LiberoRobot):
    """Drive one LIBERO-PRO task through the Robot interface.

    Args:
        embodiment: The embodiment; LIBERO's Panda when ``None``.
        suite: LIBERO-PRO suite, a key of :data:`~hibench.benchmarks.libero_pro.tasks.SUITE_TASKS`.
        task_id: Task index within the suite.
        gripper: ``"openness"`` or ``"raw"``, as in LIBERO.
        instruction: ``"filename"`` or ``"bddl"``; see the module docstring.
        resolution, env_seed, num_steps_wait: As in LIBERO.
    """

    def __init__(
        self,
        embodiment: Embodiment | None = None,
        suite: str = "libero_spatial_object",
        task_id: int = 0,
        gripper: str = "openness",
        instruction: str = "filename",
        resolution: int = 256,
        env_seed: int = 7,
        num_steps_wait: int = 10,
    ) -> None:
        if suite not in SUITE_TASKS:
            raise ValueError(f"unknown LIBERO-PRO suite {suite!r}; one of {sorted(SUITE_TASKS)}")
        if instruction not in INSTRUCTION_SOURCES:
            raise ValueError(f"instruction must be one of {INSTRUCTION_SOURCES}, "
                             f"got {instruction!r}")
        super().__init__(embodiment, suite=base_suite(suite), task_id=task_id, gripper=gripper,
                         resolution=resolution, env_seed=env_seed,
                         num_steps_wait=num_steps_wait)
        self.suite = suite
        self.instruction_source = instruction

    def _create_env(self) -> Any:
        try:
            from libero.libero import benchmark
        except ImportError as exc:
            raise ImportError(
                "The libero_pro benchmark needs LIBERO-PRO, robosuite 1.4 and torch; install "
                "hibench[libero_pro] and LIBERO-PRO in its own environment "
                "(see docs/benchmarks/libero_pro.md)."
            ) from exc
        if self.suite not in benchmark.get_benchmark_dict():
            raise RuntimeError(
                f"suite {self.suite!r} is not registered: the installed `libero` package is "
                "not LIBERO-PRO, or its perturbation files are missing "
                "(see docs/benchmarks/libero_pro.md)."
            )
        env = super()._create_env()
        if self.instruction_source == "bddl":
            self.instruction = " ".join(str(env.language_instruction).split())
        return env
