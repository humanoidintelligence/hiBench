"""Where a suite is installed, and the steps that build its environment and fetch its data.

Everything goes under the install root (``$HIBENCH_HOME``, default ``~/.cache/hibench``)::

    src/<name>/        upstream source checkouts, at the pinned commit
    conda/<suite>/     the suite's conda environment (default; --prefix / --name override)
    config/<suite>/    config files the manifest writes

Every step is idempotent: a source already at its commit, a pip step or a source install
whose stamp in the environment matches, a file with the same content and a step whose
``check`` passes are skipped. A :class:`Plan` runs the steps, or in a dry run only says
what each would do.
"""

from __future__ import annotations

import hashlib
import os
import re
import shlex
import shutil
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from hibench.setup.manifest import (
    DEFAULT_HOME,
    HOME_ENV,
    NAME_RE,
    PLACEHOLDER_RE,
    InstallError,
    Manifest,
    Source,
    Step,
    UsageError,
)
from hibench.setup.shell import cmd_text, find_exe, log, output, passes, run

#: hiRobot installed into a suite's environment unless ``--hirobot`` says otherwise.
HIROBOT_SPEC = "hirobot @ git+https://github.com/humanoidintelligence/hiRobot.git@v0.0.17"


def home_dir(home: str | Path | None = None) -> Path:
    raw = home or os.environ.get(HOME_ENV) or DEFAULT_HOME
    return Path(raw).expanduser().resolve()


@dataclass
class Target:
    """Where one suite is installed: the install root and the conda prefix."""

    home: Path
    prefix: Path
    named: str = ""  # the env name when --name was given or a named env was found
    #: How :func:`target_for` found an environment the user built ("" when it did not
    #: look or found none): such an environment is only checked, never changed.
    found: str = ""

    @property
    def python(self) -> Path:
        return self.prefix / "bin" / "python"


#: ``HIBENCH_ENV_<SUITE>`` (suite upper-cased) names a suite's environment: a prefix
#: path, or the name of a conda environment.
ENV_VAR_PREFIX = "HIBENCH_ENV_"


def env_var(suite: str) -> str:
    return ENV_VAR_PREFIX + suite.upper()


def env_name(suite: str) -> str:
    """The conda environment name hibench looks for: ``hibench-<suite>``, ``_`` as ``-``."""
    return "hibench-" + suite.replace("_", "-")


def named_env_dirs() -> list[Path]:
    """Directories that may hold named conda environments, without running conda.

    ``CONDA_ENVS_PATH``, ``<base>/envs`` of ``CONDA_EXE`` (``<base>/bin/conda``) and the
    usual install places in the home directory, in that order.
    """
    dirs = [Path(p) for p in os.environ.get("CONDA_ENVS_PATH", "").split(os.pathsep) if p]
    exe = os.environ.get("CONDA_EXE")
    if exe:
        dirs.append(Path(exe).resolve().parent.parent / "envs")
    for base in ("anaconda3", "miniconda3", "miniforge3", "mambaforge"):
        dirs.append(Path.home() / base / "envs")
    seen: list[Path] = []
    for d in dirs:
        if d not in seen:
            seen.append(d)
    return seen


def _named_env(name: str) -> Path | None:
    for d in named_env_dirs():
        if (d / name / "bin" / "python").is_file():
            return d / name
    return None


def target_for(m: Manifest, home: Path, prefix: str | Path | None = None,
               name: str | None = None, lookup: bool = False) -> Target:
    """Where suite ``m``'s environment is.

    ``--prefix`` / ``--name`` win. Otherwise ``$HIBENCH_HOME/conda/<suite>``; with
    ``lookup`` (``setup`` and ``status``, never ``install``), an environment the user
    built is used first when there is one: ``$HIBENCH_ENV_<SUITE>``, else, when
    ``$HIBENCH_HOME/conda/<suite>`` has no Python, a conda environment named
    ``hibench-<suite>`` (:func:`env_name`) in :func:`named_env_dirs`.
    """
    if prefix and name:
        raise UsageError("give --prefix or --name, not both")
    if name:
        if not NAME_RE.match(name):
            raise UsageError(f"--name {name!r} must match {NAME_RE.pattern}")
        return Target(home=home, prefix=conda_envs_dir() / name, named=name)
    if prefix:
        return Target(home=home, prefix=Path(prefix).expanduser().resolve())
    default = Target(home=home, prefix=home / "conda" / m.suite)
    if not lookup:
        return default
    var = env_var(m.suite)
    value = os.environ.get(var, "").strip()
    if value:
        if "/" in value:
            return Target(home=home, prefix=Path(value).expanduser().resolve(),
                          found=f"${var}")
        where = _named_env(value)
        if where is None:
            raise UsageError(f"${var}={value}: no conda environment of that name in "
                             + ", ".join(str(d) for d in named_env_dirs()))
        return Target(home=home, prefix=where, named=value, found=f"${var}")
    if default.python.is_file():
        return default
    where = _named_env(env_name(m.suite))
    if where is not None:
        return Target(home=home, prefix=where, named=env_name(m.suite),
                      found=f"conda env {env_name(m.suite)}")
    return default


def conda_envs_dir() -> Path:
    """``<conda base>/envs``, where ``conda create -n`` puts named environments."""
    conda = find_exe("conda")
    base = output([conda, "info", "--base"])
    if not base:
        raise InstallError(f"cannot find the conda base directory with {conda} info --base")
    return Path(base) / "envs"


def source_dir(src: Source, home: Path) -> Path:
    return home / "src" / src.name


def config_dir(m: Manifest, home: Path) -> Path:
    return home / "config" / m.suite


def placeholders(m: Manifest, t: Target) -> dict[str, str]:
    """``{conda}`` is the conda executable, for [[build]] steps that need conda packages
    (``{conda} install -y -p {prefix} ...``); ``conda`` when none is found, so a check
    still reads and the step's own run fails with "conda: command not found"."""
    conda = os.environ.get("CONDA_EXE") or shutil.which("conda") or shutil.which("mamba")
    values = {"python": str(t.python), "prefix": str(t.prefix), "home": str(t.home),
              "suite": m.suite, "config": str(config_dir(m, t.home)),
              "conda": conda or "conda"}
    for s in m.sources:
        values[f"src:{s.name}"] = str(source_dir(s, t.home))
    return values


def fill(text: str, values: dict[str, str], shell: bool = False) -> str:
    """Replace ``{placeholder}``s in ``text``; shell-quote the values for shell commands."""

    def sub(match: re.Match) -> str:
        value = values[match.group(1)]
        return shlex.quote(value) if shell else value

    return PLACEHOLDER_RE.sub(sub, text)


def _digest(*parts: str) -> str:
    return hashlib.sha256("\0".join(parts).encode()).hexdigest()


def _stamp_path(t: Target, kind: str, name: str) -> Path:
    return t.prefix / ".hibench" / f"{kind}-{name}"


def _stamped(t: Target, kind: str, name: str, value: str) -> bool:
    p = _stamp_path(t, kind, name)
    return p.is_file() and p.read_text().strip() == value


def _stamp(t: Target, kind: str, name: str, value: str) -> None:
    p = _stamp_path(t, kind, name)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(value + "\n")


def step_env(t: Target, m: Manifest) -> dict[str, str]:
    """The process environment of build / check commands: the env's bin first, [env] set."""
    env = dict(os.environ)
    bin_dir = t.python.parent
    env["PATH"] = f"{bin_dir}{os.pathsep}{env.get('PATH', '')}"
    env[HOME_ENV] = str(t.home)
    env["CONDA_PREFIX"] = str(t.prefix)
    env["PIP_USER"] = "0"
    env["PYTHONNOUSERSITE"] = "1"
    values = placeholders(m, t)
    env.update({k: fill(v, values) for k, v in m.env.items()})
    return env


class Plan:
    """Runs the steps, or with ``dry_run`` only says what each would do.

    ``record`` (optional) is called once per step outcome as ``record(step, status,
    reason, fix)``: ``"ok"`` for a step already done or just done, ``"missing"`` for one a
    dry run would do (``fix`` is the command). ``hibench setup`` uses it to build its
    report; ``hibench install`` does not set it. ``quiet`` sends commands' stdout to
    stderr, so a caller's stdout stays machine-readable.
    """

    def __init__(self, dry_run: bool = False, record: Any = None, quiet: bool = False):
        self.dry_run = dry_run
        self.record = record
        self.quiet = quiet
        self._pending: dict[str, list[str]] = {}

    def skip(self, step: str, why: str) -> None:
        log(f"{step}: {why}, skipped")
        self.flush()
        if self.record:
            self.record(step, "ok", why, "")

    def do(self, cmd: Sequence[str] | str, step: str, cwd: Path | None = None,
           env: dict[str, str] | None = None) -> None:
        if self.dry_run:
            log(f"{step}: would run $ {cmd_text(cmd)}")
            self._pending.setdefault(step, []).append(cmd_text(cmd))
            return
        run(cmd, step, cwd=cwd, env=env, quiet=self.quiet)
        self._pending.setdefault(step, []).append(cmd_text(cmd))

    def note(self, step: str, what: str) -> None:
        """A step that is not a command (writing a file, a .pth): pending in a dry run."""
        self._pending.setdefault(step, []).append(what)

    def flush(self) -> None:
        """Report the steps :meth:`do` / :meth:`note` collected since the last flush."""
        for step, cmds in self._pending.items():
            if self.record:
                if self.dry_run:
                    self.record(step, "missing", "would run", " && ".join(cmds))
                else:
                    self.record(step, "ok", "done", "")
        self._pending = {}


def python_version(python: Path) -> str | None:
    return output([python, "-c",
                   "import sys; print('%d.%d' % sys.version_info[:2])"])


def build_env(m: Manifest, t: Target, plan: Plan) -> None:
    """Create the conda environment with the manifest's Python, unless it exists."""
    step = f"env {t.prefix}"
    if t.python.is_file():
        have = python_version(t.python)
        if have != m.python:
            raise InstallError(f"{step}: has Python {have}, the manifest wants {m.python}; "
                               "use another --prefix / --name, or remove it yourself")
        plan.skip(step, f"Python {have} present")
        return
    if (t.prefix.exists() and any(t.prefix.iterdir())) and not plan.dry_run:
        raise InstallError(f"{step}: exists without bin/python; move it away and run again")
    conda = find_exe("conda")
    where = ["-n", t.named] if t.named else ["-p", str(t.prefix)]
    if not t.named and not plan.dry_run:
        t.prefix.parent.mkdir(parents=True, exist_ok=True)
    plan.do([conda, "create", "-y", "-q", *where, f"python={m.python}", "pip"], step)


def pip_cmd(t: Target, *args: str) -> list[str]:
    return [str(t.python), "-m", "pip", "install", *args]


def run_pip(m: Manifest, t: Target, plan: Plan, env: dict[str, str]) -> None:
    values = placeholders(m, t)
    for p in m.pip:
        step = f"pip {p.name}"
        args = [fill(a, values) for a in p.args]
        digest = _digest(*args)
        if _stamped(t, "pip", p.name, digest):
            plan.skip(step, "installed with these arguments")
            continue
        plan.do(pip_cmd(t, *args), step, env=env)
        if not plan.dry_run:
            _stamp(t, "pip", p.name, digest)


def source_head(path: Path) -> str | None:
    """The commit checked out in ``path``, or None if it is not a git checkout."""
    if not (path / ".git").exists():
        return None
    return output(["git", "-C", path, "rev-parse", "HEAD"])


def source_ready(src: Source, home: Path) -> bool:
    return source_head(source_dir(src, home)) == src.commit


def fetch_source(src: Source, home: Path, plan: Plan) -> None:
    """Clone ``src`` into ``$HIBENCH_HOME/src/<name>`` at its commit; skip if already there.

    An existing checkout at another commit is moved to the pinned one only if it has no
    local changes; otherwise this stops and says so. Only the pinned commit is fetched.
    """
    dest = source_dir(src, home)
    step = f"source {src.name}"
    head = source_head(dest)
    if head == src.commit:
        plan.skip(step, f"at {src.commit[:12]}")
        return
    git = find_exe("git")
    if dest.exists() and head is None:
        raise InstallError(f"{step}: {dest} exists but is not a git checkout; move it "
                           "away and run again")
    if head is not None:
        dirty = output([git, "-C", dest, "status", "--porcelain", "--untracked-files=no"])
        if dirty is None or dirty:
            raise InstallError(f"{step}: {dest} is at {head[:12]} with local changes, not at "
                               f"the pinned {src.commit[:12]}; commit or discard them (or "
                               "move the directory away) and run again")
    if src.notice:
        log(f"{step}: NOTICE: {src.notice}")
    if src.license:
        log(f"{step}: license: {src.license}")
    if head is None:
        partial = dest.with_name(dest.name + ".partial")
        if not plan.dry_run:
            dest.parent.mkdir(parents=True, exist_ok=True)
            if partial.exists():
                shutil.rmtree(partial)
        plan.do([git, "init", "-q", partial], step)
        plan.do([git, "-C", partial, "remote", "add", "origin", src.url], step)
        plan.do([git, "-C", partial, "fetch", "-q", "--depth", "1", "origin", src.commit], step)
        plan.do([git, "-C", partial, "checkout", "-q", "--detach", "FETCH_HEAD"], step)
        if not plan.dry_run:
            partial.rename(dest)
    else:
        plan.do([git, "-C", dest, "fetch", "-q", "--depth", "1", "origin", src.commit], step)
        plan.do([git, "-C", dest, "checkout", "-q", "--detach", src.commit], step)
    if src.submodules:
        plan.do([git, "-C", dest, "submodule", "update", "--init", "--recursive",
                 "--depth", "1"], step)


def link_source(src: Source, m: Manifest, t: Target, plan: Plan,
                env: dict[str, str]) -> None:
    """Install ``src`` into the environment as its ``install`` says.

    ``editable``: ``pip install -e``; ``editable-compat``: the same with
    ``editable_mode=compat`` (a ``.pth`` with the checkout, for repos whose packages
    setuptools cannot map, such as LIBERO); ``path``: a ``.pth`` file in site-packages;
    ``none``: nothing. A stamp in the environment records the commit and arguments.
    """
    if src.install == "none":
        return
    step = f"source {src.name} ({src.install})"
    values = placeholders(m, t)
    args = [fill(a, values) for a in src.pip_args]
    digest = _digest(src.commit, src.install, *args)
    if _stamped(t, "src", src.name, digest):
        plan.skip(step, "already in the environment")
        return
    path = str(source_dir(src, t.home))
    if src.install == "editable":
        plan.do(pip_cmd(t, *args, "-e", path), step, env=env)
    elif src.install == "editable-compat":
        plan.do(pip_cmd(t, *args, "--config-settings", "editable_mode=compat", "-e", path),
                step, env=env)
    else:
        plan.note(step, f"add {path} to sys.path of {t.python}")
        if plan.dry_run:
            log(f"{step}: would add {path} to sys.path of {t.python}")
            return
        site = output([t.python, "-c",
                       "import sysconfig; print(sysconfig.get_paths()['purelib'])"])
        if not site:
            raise InstallError(f"{step}: cannot find site-packages of {t.python}")
        (Path(site) / f"hibench-src-{src.name}.pth").write_text(f"{path}\n")
        log(f"{step}: added {path} to sys.path of {t.python}")
    if not plan.dry_run:
        _stamp(t, "src", src.name, digest)


def hibench_checkout() -> Path | None:
    """The hiBench checkout this module runs from, or None for an installed wheel."""
    root = Path(__file__).resolve().parents[3]
    pyproject = root / "pyproject.toml"
    if pyproject.is_file() and 'name = "hibench"' in pyproject.read_text():
        return root
    return None


def self_specs(m: Manifest, hirobot: str | None, hibench: str | None) -> list[tuple[str, list[str]]]:
    """The pip arguments that put hiRobot and hiBench (with the suite's extra) in the env."""
    robot = hirobot or HIROBOT_SPEC
    if hibench is None:
        root = hibench_checkout()
        if root is None:
            raise InstallError("this hibench is not a source checkout; say what to install "
                               "with --hibench (for example a git URL)")
        hibench = f"-e {root}"
    return [("hirobot", pip_args(robot)), ("hibench", pip_args(hibench, m.extra))]


def pip_args(spec: str, extra: str = "") -> list[str]:
    """Split a ``--hirobot`` / ``--hibench`` spec into pip arguments, adding ``[extra]``.

    A PEP 508 direct reference (``name @ url``) is one requirement, so it stays one
    argument and the extra goes after the name; anything else is split like a shell
    command (``-e /path``) and the extra goes on the last word.
    """
    suffix = f"[{extra}]" if extra else ""
    if " @ " in spec:
        name, url = spec.split(" @ ", 1)
        return [f"{name.strip()}{suffix} @ {url.strip()}"]
    args = shlex.split(spec)
    if not args:
        raise UsageError("an empty --hirobot / --hibench spec")
    if suffix:
        args[-1] += suffix
    return args


def install_self(m: Manifest, t: Target, plan: Plan, env: dict[str, str],
                 hirobot: str | None, hibench: str | None) -> None:
    for name, args in self_specs(m, hirobot, hibench):
        step = f"{name} ({' '.join(args)})"
        digest = _digest(*args)
        if _stamped(t, "self", name, digest) and passes(
                [t.python, "-c", f"import {name}"], env=env):
            plan.skip(step, "installed from this spec")
            continue
        plan.do(pip_cmd(t, *args), step, env=env)
        if not plan.dry_run:
            _stamp(t, "self", name, digest)


def write_files(m: Manifest, t: Target, plan: Plan) -> None:
    values = placeholders(m, t)
    root = config_dir(m, t.home)
    for f in m.files:
        path = root / f.path
        content = fill(f.content, values)
        step = f"file {path}"
        if path.is_file() and path.read_text() == content:
            plan.skip(step, "up to date")
            continue
        plan.note(step, f"write {path}")
        if plan.dry_run:
            log(f"{step}: would write")
            continue
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content)
        log(f"{step}: written")


def run_steps(steps: Sequence[Step], kind: str, m: Manifest, t: Target, plan: Plan,
              env: dict[str, str]) -> None:
    values = placeholders(m, t)
    for s in steps:
        step = f"{kind} {s.name}" + (f" ({s.size})" if s.size else "")
        if t.python.is_file() and passes(fill(s.check, values, shell=True), env=env):
            plan.skip(step, "check passes")
            continue
        plan.do(fill(s.run, values, shell=True), step, env=env)
        if not plan.dry_run and not passes(fill(s.check, values, shell=True), env=env):
            raise InstallError(f"{step}: ran, but its check still fails: "
                               f"{fill(s.check, values, shell=True)}")


def set_env_vars(m: Manifest, t: Target, plan: Plan) -> None:
    """Write the manifest's [env] into the conda env, so ``conda activate`` sets them."""
    if not m.env:
        return
    values = placeholders(m, t)
    pairs = [f"{k}={fill(v, values)}" for k, v in sorted(m.env.items())]
    step = "env vars"
    stamp = _digest(*pairs)
    if _stamped(t, "env", "vars", stamp):
        plan.skip(step, "set")
        return
    plan.do([find_exe("conda"), "env", "config", "vars", "set", "-p", str(t.prefix), *pairs],
            step)
    if not plan.dry_run:
        _stamp(t, "env", "vars", stamp)


def manual_met(s: Step, m: Manifest, t: Target, env: dict[str, str]) -> bool:
    return passes(fill(s.check, placeholders(m, t), shell=True), env=env)


def activate_hint(t: Target) -> str:
    return f"conda activate {t.named or t.prefix}"


def smoke_hint(m: Manifest) -> str:
    return f"hibench run {m.suite} --policy idle --tasks 0 --trials 1 -o max_steps=20"


def env_steps(m: Manifest, t: Target, plan: Plan, hirobot: str | None = None,
              hibench: str | None = None) -> dict[str, str]:
    """The environment part of an install, in manifest order; returns the step env.

    Creates the env, runs [[pip]], clones and installs [[sources]], installs hiRobot and
    hiBench, writes [[files]], runs [[build]] and writes [env] into the env.
    """
    build_env(m, t, plan)
    plan.flush()
    env = step_env(t, m)
    run_pip(m, t, plan, env)
    plan.flush()
    for src in m.sources:
        fetch_source(src, t.home, plan)
        plan.flush()
        link_source(src, m, t, plan, env)
        plan.flush()
    install_self(m, t, plan, env, hirobot, hibench)
    plan.flush()
    write_files(m, t, plan)
    plan.flush()
    run_steps(m.build, "build", m, t, plan, env)
    plan.flush()
    set_env_vars(m, t, plan)
    plan.flush()
    return env


def data_steps(m: Manifest, t: Target, plan: Plan, env: dict[str, str]) -> None:
    """The [[assets]] downloads (``hibench fetch`` runs only these)."""
    run_steps(m.assets, "assets", m, t, plan, env)
    plan.flush()
