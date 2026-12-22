"""``hibench setup``: take a suite from the system check to a short smoke run.

Stages, in order, per suite:

``system``
    What the suite's ``[system]`` asks of the machine (:mod:`hibench.setup.system`).
``env``
    The suite's environment, built by :func:`hibench.setup.steps.env_steps` (the same
    steps as ``hibench install``), then the manifest's ``check``. A suite with
    ``auto = false`` is only checked, in an environment the user built (``--prefix`` /
    ``--name``).
``hirobot``
    hiRobot models the suite needs, through :func:`hirobot_setup`, the one place that
    calls hiRobot.
``data``
    ``[[assets]]`` downloads and ``[[manual]]`` steps (licence terms, datasets the user
    has to request). Nothing here accepts terms for the user.
``smoke``
    ``hibench run <suite> --policy idle`` for a few steps, in the suite's environment.

The report and its modes are in :mod:`hibench.setup.report`.
"""

from __future__ import annotations

import contextlib
import json
import os
import shlex
import subprocess
import sys
import tempfile
import threading
import time
from collections.abc import Iterator, Sequence
from pathlib import Path
from typing import Any

from hibench.setup.manifest import InstallError, Manifest, UsageError
from hibench.setup.report import MODES, SCHEMA, TOOL, Item, SuiteReport
from hibench.setup.shell import PROMPTED, check_status, log, no_prompt_env, passes, prompted, run
from hibench.setup.steps import (
    Plan,
    Target,
    activate_hint,
    data_steps,
    env_steps,
    fill,
    manual_met,
    placeholders,
    python_version,
    step_env,
    target_for,
)
from hibench.setup.system import HARD, Facts, Probe, suite_system, system_report


def hirobot_setup(m: Manifest, t: Target, mode: str, env: dict[str, str],
                  quiet: bool = False) -> list[Item]:
    """The one place that asks hiRobot for the models a suite needs.

    ``hirobot setup`` takes a robot config, not model names, so simulation models come
    from ``hirobot assets fetch`` / ``is_fetched`` in the suite's environment. Nothing
    else in hiBench calls hiRobot's CLI.
    """
    names = m.hirobot_assets
    if not names:
        return []
    fetch = shlex.join([str(t.prefix / "bin" / "hirobot"), "assets", "fetch", *names])
    label = ", ".join(names)

    def item(status: str, reason: str, how: str = "") -> list[Item]:
        return [Item("model", label, status, reason, how, auto=True, source="hirobot")]

    if not t.python.is_file():
        if mode == "apply":
            return item("failed", "the environment is not built", fetch)
        return item("missing", "the environment is not built yet", fetch)
    probe = ("import sys; from hirobot import assets; "
             f"sys.exit(0 if all(assets.is_fetched(n) for n in {list(names)!r}) else 1)")
    if passes([t.python, "-c", probe], env=env):
        return item("ok", "fetched")
    if mode != "apply":
        return item("missing", "not fetched", fetch)
    try:
        run(fetch, "hirobot models", env=env, quiet=quiet)
    except InstallError as exc:
        return item("failed", str(exc), fetch)
    return item("downloaded", "fetched")


def smoke_command(m: Manifest, t: Target, out: Path) -> list[str]:
    """``python -m hibench.cli run <suite> --policy idle ...`` in the suite's environment."""
    s = m.smoke
    cmd = [str(t.python), "-m", "hibench.cli", "run", m.suite, "--policy", "idle",
           "--tasks", s.tasks]
    if s.trials:
        cmd += ["--trials", str(s.trials)]
    if s.max_steps:
        cmd += ["-o", f"max_steps={s.max_steps}"]
    for k, v in s.options.items():
        cmd += ["-o", f"{k}={v if isinstance(v, str) else json.dumps(v)}"]
    return cmd + ["--out", str(out)]


def run_smoke(m: Manifest, t: Target, env: dict[str, str],
              quiet: bool = False, keep: bool = True) -> Item:
    """Run the smoke command; ok when it exits 0 and its summary has an episode.

    ``keep``: leave the summary in ``$HIBENCH_HOME/smoke/`` (``setup``); otherwise it goes
    to a temporary directory that is removed (``--check`` writes nothing).
    """
    if not keep:
        with tempfile.TemporaryDirectory(prefix="hibench-smoke-") as tmp:
            rep = _smoke(m, t, env, Path(tmp) / f"{m.suite}.json", quiet)
            rep.reason = rep.reason.split("; summary ")[0]
            return rep
    out = t.home / "smoke" / f"{m.suite}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    for old in (out, out.with_suffix(".episodes.jsonl")):
        if old.exists():
            old.unlink()
    return _smoke(m, t, env, out, quiet)


def _run_teeing_stderr(cmd: list[str], env: dict[str, str], timeout: float,
                       quiet: bool) -> tuple[int, str]:
    """Run ``cmd`` with stdin from /dev/null; its stderr still reaches ours, and the last
    64 kB of it come back too, to tell a prompt for input from other failures."""
    # quiet: stdout goes to our stderr (it keeps --json's stdout clean). A sys.stderr with
    # no file descriptor (a captured one, under pytest) cannot take it; drop it then.
    stdout: Any = None
    if quiet:
        try:
            sys.stderr.fileno()
            stdout = sys.stderr
        except (AttributeError, OSError, ValueError):
            stdout = subprocess.DEVNULL
    proc = subprocess.Popen(cmd, env=env, stdin=subprocess.DEVNULL, stdout=stdout,
                            stderr=subprocess.PIPE)
    tail = bytearray()

    def pump() -> None:
        assert proc.stderr is not None
        for chunk in iter(lambda: proc.stderr.read1(4096), b""):
            text = chunk.decode(errors="replace")
            sys.stderr.write(text)
            sys.stderr.flush()
            tail.extend(chunk)
            del tail[:-65536]

    reader = threading.Thread(target=pump, daemon=True)
    reader.start()
    try:
        code = proc.wait(timeout=timeout)
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.wait()
        raise
    finally:
        reader.join(timeout=5)
    return code, tail.decode(errors="replace")


def _smoke(m: Manifest, t: Target, env: dict[str, str], out: Path,
           quiet: bool) -> Item:
    cmd = smoke_command(m, t, out)
    log(f"smoke {m.suite}: $ {shlex.join(cmd)}")
    start = time.monotonic()
    try:
        code, stderr = _run_teeing_stderr(cmd, no_prompt_env(env), m.smoke.timeout, quiet)
    except subprocess.TimeoutExpired:
        return Item("smoke", "smoke", "failed",
                          f"timed out after {m.smoke.timeout} s", shlex.join(cmd))
    except OSError as exc:
        return Item("smoke", "smoke", "failed", f"cannot run: {exc}", shlex.join(cmd))
    secs = time.monotonic() - start
    if code != 0 and prompted(stderr):
        return Item("smoke", "smoke", "failed", f"{PROMPTED} (stdin is closed)",
                          shlex.join(cmd))
    if code != 0:
        return Item("smoke", "smoke", "failed", f"exit {code} after "
                          f"{secs:.0f} s", shlex.join(cmd))
    try:
        summary = json.loads(out.read_text())
    except (OSError, ValueError):
        return Item("smoke", "smoke", "failed", f"exit 0 but no summary at {out}",
                          shlex.join(cmd))
    episodes = summary.get("episodes", 0)
    if not episodes:
        return Item("smoke", "smoke", "failed", "exit 0 but no episode ran",
                          shlex.join(cmd))
    steps = sum(e.get("steps", 0) for e in summary.get("per_episode", []))
    return Item("smoke", "smoke", "ok", f"{episodes} episode(s), {steps} steps, "
                      f"{secs:.1f} s; summary {out}")


def step_name(step: str, t: Target) -> tuple[str, str]:
    """``(stage, name)`` for a step label of :mod:`hibench.setup.steps`, short and stable.

    ``env /abs/prefix`` -> ``env``; ``pip torch`` -> ``pip:torch``; ``source X`` ->
    ``source:X``; ``source X (editable)`` -> ``link:X``; ``hirobot (spec)`` -> ``package:hirobot``;
    ``file /abs/config/x.yaml`` -> ``file:x.yaml``; ``build X`` -> ``build:X``;
    ``assets X (size)`` -> ``assets:X``; ``env vars`` -> ``env-vars``.
    """
    head, _, rest = step.partition(" ")
    first = rest.split(" ", 1)[0] if rest else ""
    if step == "env vars":
        return "env", "env-vars"
    if head == "env":
        return "env", "env"
    if head in ("hirobot", "hibench"):
        return "env", f"package:{head}"
    if head == "source":
        return "env", (f"link:{first}" if "(" in rest else f"source:{first}")
    if head == "file":
        path = Path(rest)
        try:
            rel = path.relative_to(t.home / "config")
            rel = Path(*rel.parts[1:]) if len(rel.parts) > 1 else rel
        except ValueError:
            rel = Path(path.name)
        return "env", f"file:{rel}"
    if head == "assets":
        return "data", f"assets:{first}"
    if head in ("pip", "build"):
        return "env", f"{head}:{first}"
    return "env", step


def _adopted(t: Target, explicit: bool) -> bool:
    """An environment the user named that ``hibench install`` did not build."""
    return explicit and t.python.is_file() and not (t.prefix / ".hibench").is_dir()


def conda_env_vars(prefix: Path) -> dict[str, str]:
    """The variables ``conda env config vars set`` stored in ``prefix`` (conda-meta/state)."""
    try:
        state = json.loads((prefix / "conda-meta" / "state").read_text())
    except (OSError, ValueError):
        return {}
    env_vars = state.get("env_vars", {}) if isinstance(state, dict) else {}
    return {str(k): str(v) for k, v in env_vars.items()} if isinstance(env_vars, dict) else {}


def adopted_env(m: Manifest, t: Target) -> dict[str, str]:
    """The step env for an environment the user built: their settings win over [env].

    For each ``[env]`` key: the env's own conda var, else this shell's value, else the
    manifest's value only when it is a constant (``MUJOCO_GL = "egl"``). A value with a
    placeholder points into ``$HIBENCH_HOME``, where a hand-built env has nothing; setting
    it anyway makes LIBERO create that directory and prompt for its config.
    """
    env = step_env(t, m)
    own = conda_env_vars(t.prefix)
    for key, value in m.env.items():
        if key in own:
            env[key] = own[key]
        elif key in os.environ:
            env[key] = os.environ[key]
        elif "{" in value:
            env.pop(key, None)
    env.update({k: v for k, v in own.items() if k not in m.env})
    return env


def _env_check(m: Manifest, t: Target, env: dict[str, str], mode: str,
               rep: SuiteReport) -> bool:
    if not t.python.is_file():
        if mode == "dry_run" and m.auto:
            rep.add("env", "check", "missing", "runs once the environment is built",
                    fill(m.check, placeholders(m, t), shell=True), auto=True)
        else:
            rep.add("env", "check", "blocked", "the environment is not built yet",
                    blocked_by=["env"])
        return False
    have = python_version(t.python)
    if have != m.python:
        rep.add("env", "python", "missing", f"{t.prefix} has Python {have}, the manifest "
                f"wants {m.python}", "use another --prefix / --name")
        return False
    check = fill(m.check, placeholders(m, t), shell=True)
    result = check_status(check, env=env)
    if result == "ok":
        rep.add("env", "check", "ok", "imports work")
        return True
    if result == "prompted":
        rep.add("env", "check", "failed", f"{PROMPTED} (stdin is closed)", check)
        return False
    status = "failed" if mode == "apply" else "missing"
    rep.add("env", "check", status, "the environment's check fails", check)
    return False


#: What an agent-track run needs on top (``hirobot[mcp]``'s ``mcp`` requirement).
MCP_REQUIREMENT = "mcp>=2.3,<3"


def _mcp(t: Target, env: dict[str, str], rep: SuiteReport) -> None:
    """Whether ``mcp`` imports in the env. Optional: only the agent track's MCP policies need it.

    Not installed by setup: in an env with exact pins (Isaac Sim's) it moves them.
    """
    if check_status([str(t.python), "-c", "import mcp"], env=env) == "ok":
        rep.add("env", "mcp", "ok", "importable (agent track)", required=False)
        return
    rep.add("env", "mcp", "missing", "not installed; only the agent track (hiUI / hiAgent "
            "MCP policies) needs it",
            f"{shlex.quote(str(t.python))} -m pip install {shlex.quote(MCP_REQUIREMENT)} "
            "(it may upgrade packages the env pins; run pip check after)", required=False)


@contextlib.contextmanager
def _environ(env: dict[str, str]) -> Iterator[None]:
    """``os.environ`` is ``env`` inside the block."""
    old = dict(os.environ)
    os.environ.clear()
    os.environ.update(env)
    try:
        yield
    finally:
        os.environ.clear()
        os.environ.update(old)


def _task_assets(m: Manifest, env: dict[str, str], rep: SuiteReport) -> None:
    """How many tasks have their assets on disk (``Benchmark.task_assets``), when the suite says.

    Read in this process with the suite env's variables (e.g. ``$ROBODOJO_ROOT``). A suite
    whose hook returns ``None`` for every task adds no item; no task with assets is missing.
    """
    from hibench.registry import available_benchmarks, make_benchmark

    if m.suite not in available_benchmarks():
        return
    with _environ(env):
        try:
            bench = make_benchmark(m.suite)
            have = [bench.task_assets(task) for task in bench.tasks()]
        except Exception as exc:  # noqa: BLE001 - informational; the check covers the rest
            rep.add("data", "task-assets", "unknown", f"could not tell: {exc}", required=False)
            return
    known = [h for h in have if h is not None]
    if not known:
        return
    n, total = sum(known), len(have)
    if n:
        rep.add("data", "task-assets", "ok", f"{n}/{total} tasks have their assets "
                "(hibench describe: tasks[].assets)")
    else:
        rep.add("data", "task-assets", "missing", f"0/{total} tasks have their assets",
                f"download the suite's assets, see {m.docs}")


def _data(m: Manifest, t: Target, plan: Plan, env: dict[str, str],
          adopted: bool, rep: SuiteReport) -> None:
    if adopted and m.assets:
        rep.add("data", "assets", "unknown", "an environment hibench did not build: its "
                "assets are where it put them; the check and the smoke run cover them")
    elif m.assets:
        data_steps(m, t, plan, env)
    values = placeholders(m, t)
    for s in m.manual:
        # A step for the user (licence terms, a dataset on request) whose check fails is
        # missing, not external: hiBench checked it, and the suite cannot run without it.
        met = t.python.is_file() and manual_met(s, m, t, env)
        rep.add("data", s.name, "ok" if met else "missing",
                "done" if met else "a step for you to do",
                "" if met else fill(s.instructions, values))


def setup_suite(m: Manifest, home: Path, facts: Facts, mode: str, smoke: bool,
                prefix: str | None = None, name: str | None = None,
                hirobot: str | None = None, hibench: str | None = None,
                quiet: bool = False) -> SuiteReport:
    t = target_for(m, home, prefix, name, lookup=True)
    rep = SuiteReport(m.suite, str(t.prefix), activate_hint(t), mode)
    rep.python = str(t.python) if t.python.is_file() else None

    def record(step: str, status: str, reason: str, fix: str) -> None:
        kind, short = step_name(step, t)
        if status == "missing":
            rep.add(kind, short, "missing", "not done" if mode == "check" else reason, fix,
                    auto=True)
        elif mode == "apply" and reason == "done":
            rep.add(kind, short, "downloaded" if kind == "data" else "installed", reason)
        else:
            rep.add(kind, short, status, reason, fix)

    out = home / "smoke" / f"{m.suite}.json"
    suite_system(m, t, facts, rep)
    hard = [i.name for i in rep.items if i.kind == "system" and i.name in HARD
            and i.status == "missing"]
    if hard:
        rep.add("env", "env", "blocked", "a system requirement is missing", blocked_by=hard)
        rep.add("smoke", "smoke", "blocked", "a system requirement is missing", blocked_by=hard)
        return rep
    plan = Plan(dry_run=mode != "apply", record=record, quiet=quiet)
    # A found environment is the user's even if `hibench install --name` built it: only check it.
    adopted = (bool(t.found) and t.python.is_file()) or _adopted(t, bool(prefix or name))
    env = step_env(t, m)
    try:
        if not m.auto and not t.python.is_file():
            rep.add("env", "env", "missing", "hibench cannot build this environment",
                    f"follow {m.docs}, then: hibench setup {m.suite} --prefix <env>")
        elif not m.auto or adopted:
            env = adopted_env(m, t)
            how = f", found as {t.found}" if t.found else ""
            rep.add("env", "env", "ok", f"{t.prefix} (built by hand{how}; only checked)")
        else:
            env = env_steps(m, t, plan, hirobot, hibench)
        checked = _env_check(m, t, env, mode, rep)
        if checked:
            _mcp(t, env, rep)
        rep.items += hirobot_setup(m, t, mode, env, quiet=quiet)
        _data(m, t, plan, env, adopted or not m.auto, rep)
        if t.python.is_file():
            _task_assets(m, env, rep)
    except InstallError as exc:
        plan._pending = {}
        rep.add("env", "install", "failed", str(exc))
        rep.python = str(t.python) if t.python.is_file() else None
        rep.add("smoke", "smoke", "blocked", "an earlier step failed", blocked_by=["install"])
        return rep
    if not smoke:
        rep.add("smoke", "smoke", "unknown", "not run (--no-smoke)" if mode == "apply" else
                "not run by --check (add --smoke)", shlex.join(smoke_command(m, t, out)),
                required=False)
    elif mode == "dry_run":
        rep.add("smoke", "smoke", "missing", "would run", shlex.join(smoke_command(m, t, out)),
                auto=True)
    elif not checked or rep.not_ready():
        rep.add("smoke", "smoke", "blocked", "earlier items are not ready",
                shlex.join(smoke_command(m, t, out)),
                blocked_by=[i.name for i in rep.not_ready()] or ["env"])
    else:
        rep.items.append(run_smoke(m, t, env, quiet=quiet, keep=mode == "apply"))
    rep.python = str(t.python) if t.python.is_file() else None  # after apply, which may build it
    return rep


def setup(manifests: Sequence[Manifest], home: Path, mode: str = "apply",
          smoke: bool | None = None, prefix: str | None = None, name: str | None = None,
          hirobot: str | None = None, hibench: str | None = None, quiet: bool = False,
          probe: Probe | None = None) -> dict[str, Any]:
    """Run ``hibench setup`` and return the report.

    Raises :class:`~hibench.setup.manifest.UsageError` for bad arguments (exit code 2).
    """
    if mode not in MODES:
        raise UsageError(f"mode must be one of {', '.join(MODES)}")
    manifests = list(manifests)
    if (prefix or name) and len(manifests) > 1:
        raise UsageError("--prefix / --name name one environment; set up one suite at a time")
    if smoke is None:
        smoke = mode != "check"
    facts = Facts.read(probe or Probe())
    reports = [setup_suite(m, home, facts, mode, smoke, prefix, name, hirobot, hibench,
                           quiet=quiet) for m in manifests]
    targets = [r.to_dict() for r in reports]
    return {
        "tool": TOOL,
        "schema": SCHEMA,
        "mode": mode,
        "ready": all(r["ready"] for r in targets),
        "targets": targets,
        "home": str(home),
        "system": [i.to_dict() for i in system_report(facts, home, manifests)],
    }
