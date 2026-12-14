"""LIBERO-Plus simulator driver: one perturbed LIBERO variant as a hiRobot robot.

LIBERO-Plus (https://github.com/sylvestf/LIBERO-plus) is a fork of LIBERO that
installs under the same ``libero`` package and registers the same suite names, each
listing its perturbed variants (2402 to 2591 per suite) instead of LIBERO's 10 tasks.
The perturbation is encoded in the variant's name and applied by the fork's env:
camera pose and robot initial state are parsed from ``_view_..._initstate_N`` in the
BDDL file name, sensor noise (``_noise_N``) blurs ``agentview_image`` in ``step`` and
``reset``, and the other axes have their own BDDL files and init states.

So the driver is :class:`~hibench.benchmarks.libero.LiberoRobot` with a different
task lookup; observations, actions, the gripper conventions, the 180-degree image
flip, env seed 7 and the 10 settle ticks are LIBERO's (see that driver). What
changes in :meth:`_create_env`:

* ``task_id`` is the variant's index in the fork's suite (task order 0);
* init states come from the fork's ``get_task_init_states``, which maps a variant
  to its base task's file (or its own, for layout variants, which hold one state);
* the BDDL path is the variant's, passed as the fork names it (``_view_`` variants
  have no file of that name; the env splits the name).

As in LIBERO's driver, the env has robosuite's ``ignore_done`` set: the episode
length is the benchmark's step budget alone, not the env's 1000-tick horizon.

LIBERO-Plus, robosuite and torch are imported in :meth:`connect`. Run it from its own
environment (the ``libero_plus`` extra and the fork, never next to LIBERO) with
``MUJOCO_GL=egl``; the fork reads ``LIBERO_CONFIG_PATH`` (default ``~/.libero``).
"""

from __future__ import annotations

import contextlib
import glob
import importlib
import io
import os
import sys
from typing import Any

from hirobot import register_body

from hibench.benchmarks.libero.driver import LiberoRobot

#: The LIBERO-Plus suites with perturbed variants (``libero_90`` has 90 unperturbed
#: tasks and no classification upstream, so it is not part of the benchmark).
SUITES = ("libero_spatial", "libero_object", "libero_goal", "libero_10")


@contextlib.contextmanager
def _torch_load_unpickled(torch: Any):
    """``torch.load`` with ``weights_only=False`` by default while the fork reads init states.

    The fork calls ``torch.load(path)``; its files are pickled numpy arrays, which
    torch >= 2.6 refuses by default.
    """
    load = torch.load

    def patched(*args, **kwargs):
        kwargs.setdefault("weights_only", False)
        return load(*args, **kwargs)

    torch.load = patched
    try:
        yield
    finally:
        torch.load = load


@register_body("libero_plus")
class LiberoPlusRobot(LiberoRobot):
    """Drive one LIBERO-Plus variant through the Robot interface.

    Takes :class:`~hibench.benchmarks.libero.LiberoRobot`'s arguments; ``suite`` is
    one of :data:`SUITES` and ``task_id`` the variant's index within it.
    """

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        if self.suite not in SUITES:
            raise ValueError(f"unknown LIBERO-Plus suite {self.suite!r}; one of {SUITES}")

    def _create_env(self) -> Any:
        """Build the variant's env, load its init states and instruction; tests replace this."""
        os.environ.setdefault("MUJOCO_GL", "egl")
        if os.environ["MUJOCO_GL"] == "egl":
            os.environ.setdefault("PYOPENGL_PLATFORM", "egl")
        # wand finds libMagickWand through MAGICK_HOME or the system library path; an
        # ImageMagick from conda-forge sits in the env prefix, which neither covers.
        if glob.glob(os.path.join(sys.prefix, "lib", "libMagickWand*")):
            os.environ.setdefault("MAGICK_HOME", sys.prefix)
        try:
            # wand first: once torch is loaded, wand's ctypes load of conda-forge's
            # libMagickWand fails ("MagickWand shared library not found").
            importlib.import_module("wand.api")
            import torch
            from libero.libero import benchmark, get_libero_path
            from libero.libero.envs import OffScreenRenderEnv
        except ImportError as exc:
            raise ImportError(
                "The libero_plus benchmark needs LIBERO-Plus, robosuite 1.4, torch and "
                "wand (ImageMagick); install hibench[libero_plus] and LIBERO-Plus in "
                "their own environment (see docs/benchmarks/libero_plus.md)."
            ) from exc
        # The fork prints the whole task order (thousands of ids) on construction.
        with contextlib.redirect_stdout(io.StringIO()):
            task_suite = benchmark.get_benchmark_dict()[self.suite]()
        task = task_suite.get_task(self.task_id)
        self.instruction = str(task.language)
        with _torch_load_unpickled(torch):
            self._init_states = task_suite.get_task_init_states(self.task_id)
        bddl = os.path.join(get_libero_path("bddl_files"), task.problem_folder, task.bddl_file)
        return OffScreenRenderEnv(bddl_file_name=bddl, camera_heights=self.resolution,
                                  camera_widths=self.resolution, ignore_done=True)
