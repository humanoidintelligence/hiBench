"""What a suite's ``[system]`` asks of the machine: a GPU, EGL / OSMesa, Vulkan, free disk.

Read only: missing system libraries come back as ``missing`` items with the command to
run (``sudo apt-get ...``), which this module never runs. :class:`Probe` reads the
machine; tests pass a subclass with canned answers.
"""

from __future__ import annotations

import glob
import os
import shutil
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from hibench.setup.manifest import Manifest
from hibench.setup.report import Item, SuiteReport
from hibench.setup.shell import output
from hibench.setup.steps import Target

#: System items whose absence stops the rest of a suite (nothing else is tried).
HARD = ("gpu", "disk")


_EGL_VENDOR_DIRS = ("/usr/share/glvnd/egl_vendor.d", "/etc/glvnd/egl_vendor.d")


_VULKAN_ICD_DIRS = ("/usr/share/vulkan/icd.d", "/etc/vulkan/icd.d")


_APT = {
    "egl": "sudo apt-get install -y libegl1 libgl1",
    "osmesa": "sudo apt-get install -y libosmesa6",
    "vulkan": "sudo apt-get install -y libvulkan1",
}


_GPU_FIX = "install the NVIDIA driver (https://www.nvidia.com/drivers); nvidia-smi must work"


class Probe:
    """Reads the machine. Tests pass a subclass with canned answers."""

    def nvidia_smi(self) -> str | None:
        """``name, driver`` lines from nvidia-smi, or None when it is missing or fails."""
        exe = shutil.which("nvidia-smi")
        if not exe:
            return None
        return output([exe, "--query-gpu=name,driver_version", "--format=csv,noheader"])

    def ldconfig(self) -> str:
        """``ldconfig -p``: the shared libraries the dynamic linker knows."""
        exe = shutil.which("ldconfig") or "/sbin/ldconfig"
        return output([exe, "-p"]) or ""

    def glob(self, pattern: str) -> list[str]:
        return glob.glob(pattern)

    def disk_free_gb(self, path: Path) -> float | None:
        p = path
        while not p.exists() and p != p.parent:
            p = p.parent
        try:
            return shutil.disk_usage(p).free / 1e9
        except OSError:
            return None

    def which(self, name: str) -> str | None:
        if name == "conda":
            return os.environ.get("CONDA_EXE") or shutil.which("conda") or shutil.which("mamba")
        return shutil.which(name)


@dataclass
class Facts:
    """What :class:`Probe` found, read once per ``setup`` call."""

    gpus: list[str]
    libs: str
    egl_nvidia: bool
    vulkan_nvidia: bool
    probe: Probe

    @classmethod
    def read(cls, probe: Probe) -> Facts:
        smi = probe.nvidia_smi()
        gpus = [line.strip() for line in (smi or "").splitlines() if line.strip()]
        libs = probe.ldconfig()
        egl_nvidia = "libEGL_nvidia.so" in libs or any(
            probe.glob(f"{d}/*nvidia*.json") for d in _EGL_VENDOR_DIRS)
        vulkan_nvidia = any(probe.glob(f"{d}/nvidia_icd*.json") for d in _VULKAN_ICD_DIRS)
        return cls(gpus=gpus, libs=libs, egl_nvidia=egl_nvidia, vulkan_nvidia=vulkan_nvidia,
                   probe=probe)

    def has_lib(self, soname: str) -> bool:
        return f"{soname} " in self.libs or f"{soname}\n" in self.libs or self.libs.endswith(soname)

    def gpu(self) -> tuple[bool, str]:
        if not self.gpus:
            return False, "nvidia-smi not found or failed"
        return True, "; ".join(dict.fromkeys(self.gpus))

    def egl(self) -> tuple[bool, str]:
        if not self.has_lib("libEGL.so.1"):
            return False, "libEGL.so.1 not in ldconfig -p"
        if self.gpus and not self.egl_nvidia:
            return False, "libEGL.so.1 found, but no NVIDIA EGL vendor library (libEGL_nvidia.so)"
        return True, "libEGL.so.1" + (" with the NVIDIA vendor library" if self.egl_nvidia else "")

    def osmesa(self, prefix: Path | None = None) -> tuple[bool, str]:
        if "libOSMesa.so" in self.libs:
            return True, "libOSMesa in ldconfig -p"
        if prefix is not None and self.probe.glob(str(prefix / "lib" / "libOSMesa.so*")):
            return True, f"libOSMesa in {prefix / 'lib'}"
        return False, "libOSMesa.so not found"

    def vulkan(self) -> tuple[bool, str]:
        if not self.has_lib("libvulkan.so.1"):
            return False, "libvulkan.so.1 not in ldconfig -p"
        if not self.vulkan_nvidia:
            return False, "libvulkan.so.1 found, but no nvidia_icd.json in " + ", ".join(_VULKAN_ICD_DIRS)
        return True, "libvulkan.so.1 with nvidia_icd.json"


def _osmesa_fix() -> str:
    return f"{_APT['osmesa']}  # or, without sudo: conda install -c conda-forge mesalib"


def system_report(facts: Facts, home: Path, manifests: Sequence[Manifest]) -> list[Item]:
    """The machine as a whole, for the top-level ``system`` list.

    An item no requested suite needs is ``required: false`` (with the fix, for reference).
    hiBench never installs system software: a missing item has ``auto: false`` and the
    command to run in ``how``.
    """
    need_gpu = any(m.system.gpu for m in manifests)
    need_gl = {m.system.gl for m in manifests} - {""}
    need_vulkan = any(m.system.vulkan for m in manifests)
    need_conda = any(m.auto for m in manifests)
    need_git = any(m.auto and m.sources for m in manifests)
    out = []

    def item(name: str, ok: bool, reason: str, needed: bool, fix: str) -> None:
        if not ok and not needed:
            reason += "; no suite here needs it"
        out.append(Item("system", name, "ok" if ok else "missing", reason,
                        "" if ok else fix, required=needed))

    ok, why = facts.gpu()
    item("gpu", ok, why, need_gpu, _GPU_FIX)
    ok, why = facts.egl()
    item("egl", ok, why, bool(need_gl & {"egl"}), _APT["egl"])
    ok, why = facts.osmesa()
    item("osmesa", ok, why, "osmesa" in need_gl, _osmesa_fix())
    ok, why = facts.vulkan()
    item("vulkan", ok, why, need_vulkan, _APT["vulkan"])
    free = facts.probe.disk_free_gb(home)
    out.append(Item("system", "disk", "ok" if free is not None else "unknown",
                    f"{free:.0f} GB free at {home}" if free is not None
                    else f"cannot read free space at {home}"))
    for tool, needed, fix in (("conda", need_conda, "install Miniforge or Miniconda, or set CONDA_EXE"),
                              ("git", need_git, "install git")):
        path = facts.probe.which(tool)
        item(tool, bool(path), path or f"{tool} not on PATH", needed, fix)
    return out


def suite_system(m: Manifest, t: Target, facts: Facts, rep: SuiteReport) -> None:
    """The suite's own ``[system]`` needs, as items of its report (read only)."""
    s = m.system

    def add(name: str, ok: bool, reason: str, fix: str) -> None:
        rep.add("system", name, "ok" if ok else "missing", reason, "" if ok else fix)

    if s.gpu:
        ok, why = facts.gpu()
        add("gpu", ok, why, _GPU_FIX)
    if s.gl in ("egl", "egl-or-osmesa"):
        ok, why = facts.egl()
        if not ok and s.gl == "egl-or-osmesa":
            mesa, mwhy = facts.osmesa(t.prefix)
            if mesa:
                add("gl:egl-or-osmesa", True, f"no EGL ({why}); {mwhy}: run with MUJOCO_GL=osmesa", "")
            else:
                add("gl:egl-or-osmesa", False, f"{why}; {mwhy}",
                    f"{_APT['egl']}  # or: {_osmesa_fix()}")
        else:
            add(f"gl:{s.gl}", ok, why, _APT["egl"])
    if s.gl == "osmesa":
        ok, why = facts.osmesa(t.prefix)
        add("gl:osmesa", ok, why, _osmesa_fix())
    if s.vulkan:
        ok, why = facts.vulkan()
        add("vulkan", ok, why, _APT["vulkan"])
    if s.disk_gb:
        free = facts.probe.disk_free_gb(t.home)
        if free is None:
            rep.add("system", "disk", "unknown", f"cannot read free space at {t.home}")
        elif free >= s.disk_gb:
            add("disk", True, f"{free:.0f} GB free, needs {s.disk_gb:g} GB", "")
        elif t.python.is_file():
            add("disk", True, f"{free:.0f} GB free (needs {s.disk_gb:g} GB for a fresh "
                "install; the environment is already there)", "")
        else:
            add("disk", False, f"{free:.0f} GB free at {t.home}, needs {s.disk_gb:g} GB",
                "free some space, or pick another root with --home")
