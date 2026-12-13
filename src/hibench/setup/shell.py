"""Running the commands of an install or a setup.

Every child gets stdin from /dev/null and git's terminal prompt off, so a command that
asks for input fails at once instead of waiting; :func:`prompted` tells that failure
from others.
"""

from __future__ import annotations

import os
import shlex
import shutil
import subprocess
import sys
from collections.abc import Sequence
from pathlib import Path

from hibench.setup.manifest import InstallError


def log(msg: str) -> None:
    print(f"[hibench] {msg}", file=sys.stderr, flush=True)


def cmd_text(cmd: Sequence[str] | str) -> str:
    return cmd if isinstance(cmd, str) else shlex.join([str(c) for c in cmd])


def _argv(cmd: Sequence[str] | str) -> list[str]:
    return ["bash", "-c", cmd] if isinstance(cmd, str) else [str(c) for c in cmd]


def run(cmd: Sequence[str] | str, step: str, cwd: Path | None = None,
        env: dict[str, str] | None = None, quiet: bool = False) -> None:
    """Run ``cmd`` with its output on the terminal; raise :class:`InstallError` on failure.

    A string is a shell command (``bash -c``), a list is run as is. ``quiet`` sends its
    stdout to stderr.
    """
    log(f"{step}: $ {cmd_text(cmd)}")
    try:
        proc = subprocess.run(_argv(cmd), cwd=cwd, env=no_prompt_env(env), check=False,
                              stdin=subprocess.DEVNULL, stdout=sys.stderr if quiet else None)
    except OSError as exc:
        raise InstallError(f"{step}: cannot run {cmd_text(cmd)}: {exc}") from exc
    if proc.returncode != 0:
        raise InstallError(f"{step} failed (exit {proc.returncode}): {cmd_text(cmd)}")


# Every child gets stdin from /dev/null: a command that asks for input fails at once
# instead of waiting. Python's input() then raises this; it marks "the upstream prompted".
PROMPTED = "upstream prompted for input"


_PROMPT_MARKS = ("EOFError: EOF when reading a line",)


def prompted(text: str) -> bool:
    """Whether a child's stderr shows it asked for input (and got end of file)."""
    return any(mark in text for mark in _PROMPT_MARKS)


def no_prompt_env(env: dict[str, str] | None) -> dict[str, str]:
    """``env`` (default: this process's) with git's terminal prompt off; git asks on the
    tty, not stdin, so /dev/null alone does not stop it."""
    out = dict(os.environ if env is None else env)
    out["GIT_TERMINAL_PROMPT"] = "0"
    return out


def check_status(cmd: Sequence[str] | str, cwd: Path | None = None,
                 env: dict[str, str] | None = None) -> str:
    """``"ok"`` if ``cmd`` exits 0, ``"prompted"`` if it failed asking for input, else
    ``"failed"``. Output hidden; used for ``check`` commands."""
    try:
        proc = subprocess.run(_argv(cmd), cwd=cwd, env=no_prompt_env(env), check=False,
                              stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                              stderr=subprocess.PIPE, text=True, errors="replace")
    except OSError:
        return "failed"
    if proc.returncode == 0:
        return "ok"
    return "prompted" if prompted(proc.stderr) else "failed"


def passes(cmd: Sequence[str] | str, cwd: Path | None = None,
           env: dict[str, str] | None = None) -> bool:
    """Whether ``cmd`` exits 0 (output hidden); used for ``check`` commands."""
    return check_status(cmd, cwd, env) == "ok"


def output(cmd: Sequence[str], cwd: Path | None = None) -> str | None:
    """The stripped stdout of ``cmd``, or None if it fails."""
    try:
        proc = subprocess.run([str(c) for c in cmd], cwd=cwd, check=False,
                              env=no_prompt_env(None), stdin=subprocess.DEVNULL,
                              capture_output=True, text=True)
    except OSError:
        return None
    return proc.stdout.strip() if proc.returncode == 0 else None


def find_exe(kind: str) -> str:
    """The ``conda`` / ``git`` executable, or a clear error."""
    if kind == "conda":
        exe = os.environ.get("CONDA_EXE") or shutil.which("conda") or shutil.which("mamba")
        hint = "install Miniconda / Miniforge or set CONDA_EXE"
    else:
        exe = shutil.which(kind)
        hint = f"install {kind}"
    if not exe:
        raise InstallError(f"{kind} not found on PATH: {hint}")
    return exe
