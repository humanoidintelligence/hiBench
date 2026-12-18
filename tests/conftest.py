"""Fixtures shared by ``test_install`` and ``test_setup``: a local upstream git repository,
a fake conda (it makes a venv of this Python) and a pip recorder. No network."""

from __future__ import annotations

import subprocess
import sys
import textwrap
from pathlib import Path

import pytest

from hibench.setup import steps


def _git(*args: str, cwd: Path) -> str:
    return subprocess.run(["git", *args], cwd=cwd, check=True, capture_output=True,
                          text=True).stdout.strip()


@pytest.fixture
def upstream(tmp_path: Path) -> tuple[Path, str, str]:
    """A git repo with two commits; returns (path, first sha, second sha)."""
    repo = tmp_path / "upstream"
    repo.mkdir()
    _git("init", "-q", cwd=repo)
    _git("config", "user.email", "t@example.com", cwd=repo)
    _git("config", "user.name", "t", cwd=repo)
    _git("config", "uploadpack.allowAnySHA1InWant", "true", cwd=repo)
    (repo / "up.py").write_text("V = 1\n")
    _git("add", ".", cwd=repo)
    _git("commit", "-q", "-m", "one", cwd=repo)
    first = _git("rev-parse", "HEAD", cwd=repo)
    (repo / "up.py").write_text("V = 2\n")
    _git("commit", "-q", "-am", "two", cwd=repo)
    second = _git("rev-parse", "HEAD", cwd=repo)
    return repo, first, second


@pytest.fixture
def fake_tools(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """A fake conda (venv with this Python's site-packages) and a pip recorder.

    Returns the log file: one JSON line per conda / pip call.
    """
    log = tmp_path / "calls.jsonl"
    conda = tmp_path / "bin" / "conda"
    conda.parent.mkdir()
    conda.write_text(textwrap.dedent(f"""\
        #!{sys.executable}
        import json, subprocess, sys
        args = sys.argv[1:]
        with open({str(log)!r}, "a") as f:
            f.write(json.dumps(["conda", *args]) + "\\n")
        if args[:1] == ["create"]:
            prefix = args[args.index("-p") + 1]
            subprocess.run([{sys.executable!r}, "-m", "venv", "--without-pip",
                            "--system-site-packages", prefix], check=True)
        elif args[:1] == ["info"]:
            print({str(tmp_path / "base")!r})
        """))
    conda.chmod(0o755)
    monkeypatch.setenv("CONDA_EXE", str(conda))

    def pip_cmd(t: steps.Target, *args: str) -> list[str]:
        code = (f"import json, sys; open({str(log)!r}, 'a').write("
                "json.dumps(['pip', *sys.argv[1:]]) + '\\n')")
        return [sys.executable, "-c", code, *args]

    monkeypatch.setattr(steps, "pip_cmd", pip_cmd)
    return log


@pytest.fixture(autouse=True)
def _no_named_envs(monkeypatch: pytest.MonkeyPatch) -> None:
    """Keep this machine's conda environments (``~/anaconda3/envs/hibench-*``) out of the
    tests: setup and status would find them. A test that wants named envs sets its own."""
    import os

    monkeypatch.setattr(steps, "named_env_dirs", list)
    for key in list(os.environ):
        if key.startswith(steps.ENV_VAR_PREFIX):
            monkeypatch.delenv(key)
