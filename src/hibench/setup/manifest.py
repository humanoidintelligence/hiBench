"""A suite's ``install.toml``: the schema, parsing and validation, and finding the manifests.

Each simulator suite that can be installed has a manifest
``src/hibench/benchmarks/<suite>/install.toml`` (shipped as package data). It names the
Python version, the pip packages to install first, the upstream sources (a git URL and a
40-character commit), the hibench extra, config files to write, assets to download,
other build steps, manual steps the user has to do, the environment variables to set in
the environment, and a ``check`` command that imports what the driver needs.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

MANIFEST = "install.toml"


HOME_ENV = "HIBENCH_HOME"


DEFAULT_HOME = "~/.cache/hibench"


ENV_KINDS = ("conda",)


NAME_RE = re.compile(r"^[A-Za-z0-9_][A-Za-z0-9_.-]{0,63}$")


_COMMIT_RE = re.compile(r"^[0-9a-f]{40}$")


_PY_RE = re.compile(r"^3\.[0-9]{1,2}$")


PLACEHOLDER_RE = re.compile(r"\{(python|prefix|home|suite|config|conda|src:[^{}]+)\}")


_SOURCE_INSTALLS = ("none", "editable", "editable-compat", "path")


_TOP_KEYS = {"suite", "python", "extra", "note", "pip", "sources", "files", "assets",
             "build", "manual", "env", "check", "auto", "docs", "system", "smoke",
             "hirobot"}


_PIP_KEYS = {"name", "args"}


_SOURCE_KEYS = {"name", "url", "commit", "install", "pip_args", "submodules", "license",
                "notice"}


_FILE_KEYS = {"path", "content"}


_STEP_KEYS = {"name", "run", "check", "size"}


_MANUAL_KEYS = {"name", "check", "instructions"}


_SYSTEM_KEYS = {"gpu", "gl", "vulkan", "disk_gb"}


_GL_KINDS = ("", "egl", "osmesa", "egl-or-osmesa")


_SMOKE_KEYS = {"tasks", "max_steps", "trials", "options", "timeout"}


_HIROBOT_KEYS = {"assets"}


class InstallError(RuntimeError):
    """A manifest is invalid, a suite is unknown, or an install step failed."""


class UsageError(InstallError):
    """Bad arguments: an unknown suite, --prefix with --name, names with --all (exit 2)."""


@dataclass
class PipStep:
    name: str
    args: list[str]


@dataclass
class Source:
    name: str
    url: str
    commit: str
    install: str = "none"
    pip_args: list[str] = field(default_factory=list)
    submodules: bool = False
    license: str = ""
    notice: str = ""


@dataclass
class FileStep:
    path: str
    content: str


@dataclass
class Step:
    name: str
    run: str = ""
    check: str = ""
    size: str = ""
    instructions: str = ""


@dataclass
class System:
    """What a suite needs of the machine (``[system]``); checked by ``hibench setup``."""

    gpu: bool = False
    gl: str = ""          # "", "egl", "osmesa" or "egl-or-osmesa"
    vulkan: bool = False
    disk_gb: float = 0.0  # free space the install root needs


@dataclass
class Smoke:
    """The short ``idle`` run ``hibench setup`` does at the end (``[smoke]``)."""

    tasks: str = "0"
    max_steps: int = 20   # 0: do not pass -o max_steps
    trials: int = 1       # 0: do not pass --trials
    options: dict[str, Any] = field(default_factory=dict)
    timeout: int = 900


@dataclass
class Manifest:
    suite: str
    python: str
    path: Path
    extra: str = ""
    note: str = ""
    pip: list[PipStep] = field(default_factory=list)
    sources: list[Source] = field(default_factory=list)
    files: list[FileStep] = field(default_factory=list)
    assets: list[Step] = field(default_factory=list)
    build: list[Step] = field(default_factory=list)
    manual: list[Step] = field(default_factory=list)
    env: dict[str, str] = field(default_factory=dict)
    check: str = ""
    #: False: hiBench cannot build this suite's environment; ``setup`` only checks one
    #: the user built by hand (``--prefix`` / ``--name``) and points at ``docs``.
    auto: bool = True
    docs: str = ""
    system: System = field(default_factory=System)
    smoke: Smoke = field(default_factory=Smoke)
    hirobot_assets: list[str] = field(default_factory=list)


def _toml_loads(text: str) -> dict[str, Any]:
    try:
        import tomllib  # Python 3.11+
    except ImportError:
        try:
            import tomli as tomllib  # type: ignore[no-redef]
        except ImportError as exc:
            raise InstallError("reading install.toml on Python < 3.11 needs tomli: "
                               "pip install tomli") from exc
    try:
        return tomllib.loads(text)
    except tomllib.TOMLDecodeError as exc:
        raise InstallError(str(exc)) from exc


def _keys(raw: Any, allowed: set[str], where: str) -> dict[str, Any]:
    if not isinstance(raw, dict):
        raise InstallError(f"{where}: must be a table")
    unknown = sorted(set(raw) - allowed)
    if unknown:
        raise InstallError(f"{where}: unknown key(s) {', '.join(unknown)}; "
                           f"known: {', '.join(sorted(allowed))}")
    return raw


def _str(raw: dict[str, Any], key: str, where: str, required: bool = True) -> str:
    value = raw.get(key)
    if value is None:
        if required:
            raise InstallError(f"{where}: {key} is required")
        return ""
    if not isinstance(value, str) or (required and not value):
        raise InstallError(f"{where}: {key} must be a non-empty string")
    return value


def _name(raw: dict[str, Any], where: str) -> str:
    name = _str(raw, "name", where)
    if not NAME_RE.match(name):
        raise InstallError(f"{where}: name {name!r} must match {NAME_RE.pattern}")
    return name


def _str_list(raw: dict[str, Any], key: str, where: str, required: bool = True) -> list[str]:
    value = raw.get(key, [] if not required else None)
    if (not isinstance(value, list) or (required and not value)
            or not all(isinstance(v, str) and v for v in value)):
        raise InstallError(f"{where}: {key} must be a "
                           f"{'non-empty ' if required else ''}list of non-empty strings")
    return list(value)


def _tables(raw: dict[str, Any], key: str, where: str) -> list[Any]:
    value = raw.get(key, [])
    if not isinstance(value, list):
        raise InstallError(f"{where}: {key} must be an array of tables ([[{key}]])")
    return value


def _unique(names: Iterable[str], what: str, where: str) -> None:
    seen: set[str] = set()
    for n in names:
        if n in seen:
            raise InstallError(f"{where}: duplicate {what} name {n!r}")
        seen.add(n)


def parse_manifest(raw: Any, path: Path) -> Manifest:
    """Validate a parsed ``install.toml`` and return it as a :class:`Manifest`."""
    where = str(path)
    raw = _keys(raw, _TOP_KEYS, where)
    suite = _str(raw, "suite", where)
    if not NAME_RE.match(suite):
        raise InstallError(f"{where}: suite {suite!r} must match {NAME_RE.pattern}")
    python = _str(raw, "python", where)
    if not _PY_RE.match(python):
        raise InstallError(f"{where}: python must look like '3.11', got {python!r}")
    m = Manifest(suite=suite, python=python, path=path,
                 extra=_str(raw, "extra", where, required=False),
                 note=_str(raw, "note", where, required=False),
                 check=_str(raw, "check", where))
    for i, t in enumerate(_tables(raw, "pip", where)):
        w = f"{where}: pip[{i}]"
        t = _keys(t, _PIP_KEYS, w)
        m.pip.append(PipStep(name=_name(t, w), args=_str_list(t, "args", w)))
    for i, t in enumerate(_tables(raw, "sources", where)):
        w = f"{where}: sources[{i}]"
        t = _keys(t, _SOURCE_KEYS, w)
        commit = _str(t, "commit", w)
        if not _COMMIT_RE.match(commit):
            raise InstallError(f"{w}: commit must be a full 40-character hex SHA, "
                               f"got {commit!r}")
        install = t.get("install", "none")
        if install not in _SOURCE_INSTALLS:
            raise InstallError(f"{w}: install must be one of {', '.join(_SOURCE_INSTALLS)}")
        submodules = t.get("submodules", False)
        if not isinstance(submodules, bool):
            raise InstallError(f"{w}: submodules must be true or false")
        m.sources.append(Source(
            name=_name(t, w), url=_str(t, "url", w), commit=commit, install=install,
            pip_args=_str_list(t, "pip_args", w, required=False), submodules=submodules,
            license=_str(t, "license", w, required=False),
            notice=_str(t, "notice", w, required=False)))
    for i, t in enumerate(_tables(raw, "files", where)):
        w = f"{where}: files[{i}]"
        t = _keys(t, _FILE_KEYS, w)
        rel = _str(t, "path", w)
        if rel.startswith("/") or ".." in Path(rel).parts:
            raise InstallError(f"{w}: path must be relative to the config directory")
        m.files.append(FileStep(path=rel, content=_str(t, "content", w)))
    for key, target, need_run in (("assets", m.assets, True), ("build", m.build, True)):
        for i, t in enumerate(_tables(raw, key, where)):
            w = f"{where}: {key}[{i}]"
            t = _keys(t, _STEP_KEYS, w)
            target.append(Step(name=_name(t, w), run=_str(t, "run", w),
                               check=_str(t, "check", w),
                               size=_str(t, "size", w, required=False)))
    for i, t in enumerate(_tables(raw, "manual", where)):
        w = f"{where}: manual[{i}]"
        t = _keys(t, _MANUAL_KEYS, w)
        m.manual.append(Step(name=_name(t, w), check=_str(t, "check", w),
                             instructions=_str(t, "instructions", w)))
    env = raw.get("env", {})
    if not isinstance(env, dict) or not all(isinstance(k, str) and isinstance(v, str)
                                            for k, v in env.items()):
        raise InstallError(f"{where}: env must be a table of strings")
    m.env = dict(env)
    auto = raw.get("auto", True)
    if not isinstance(auto, bool):
        raise InstallError(f"{where}: auto must be true or false")
    m.auto = auto
    m.docs = _str(raw, "docs", where, required=False)
    if not m.auto and not m.docs:
        raise InstallError(f"{where}: auto = false needs docs (where the manual install is)")
    m.system = _parse_system(raw.get("system", {}), f"{where}: system")
    m.smoke = _parse_smoke(raw.get("smoke", {}), f"{where}: smoke")
    robot = _keys(raw.get("hirobot", {}), _HIROBOT_KEYS, f"{where}: hirobot")
    m.hirobot_assets = _str_list(robot, "assets", f"{where}: hirobot", required=False)
    _unique([p.name for p in m.pip], "pip", where)
    _unique([s.name for s in m.sources], "source", where)
    _unique([s.name for s in [*m.assets, *m.build, *m.manual]], "step", where)
    _check_placeholders(m, where)
    return m


def _parse_system(raw: Any, where: str) -> System:
    raw = _keys(raw, _SYSTEM_KEYS, where)
    s = System()
    for key in ("gpu", "vulkan"):
        value = raw.get(key, False)
        if not isinstance(value, bool):
            raise InstallError(f"{where}: {key} must be true or false")
        setattr(s, key, value)
    s.gl = raw.get("gl", "")
    if s.gl not in _GL_KINDS:
        raise InstallError(f"{where}: gl must be one of {', '.join(repr(k) for k in _GL_KINDS)}")
    disk = raw.get("disk_gb", 0)
    if isinstance(disk, bool) or not isinstance(disk, (int, float)) or disk < 0:
        raise InstallError(f"{where}: disk_gb must be a number >= 0")
    s.disk_gb = float(disk)
    return s


def _parse_smoke(raw: Any, where: str) -> Smoke:
    raw = _keys(raw, _SMOKE_KEYS, where)
    s = Smoke()
    tasks = raw.get("tasks", s.tasks)
    if not isinstance(tasks, str) or not re.fullmatch(r"[0-9]+([,-][0-9]+)*", tasks):
        raise InstallError(f"{where}: tasks must be task ids such as '0' or '0-2'")
    s.tasks = tasks
    for key in ("max_steps", "trials", "timeout"):
        value = raw.get(key, getattr(s, key))
        if isinstance(value, bool) or not isinstance(value, int) or value < 0:
            raise InstallError(f"{where}: {key} must be an integer >= 0")
        setattr(s, key, value)
    if s.timeout == 0:
        raise InstallError(f"{where}: timeout must be > 0")
    options = raw.get("options", {})
    if not isinstance(options, dict) or not all(isinstance(k, str) for k in options):
        raise InstallError(f"{where}: options must be a table")
    s.options = dict(options)
    return s


def _manifest_strings(m: Manifest) -> list[str]:
    out = [m.check, *m.env.values()]
    out += [a for p in m.pip for a in p.args]
    out += [a for s in m.sources for a in s.pip_args]
    out += [f.content for f in m.files]
    out += [s.run for s in [*m.assets, *m.build]]
    out += [s.check for s in [*m.assets, *m.build, *m.manual]]
    out += [s.instructions for s in m.manual]
    return out


def _check_placeholders(m: Manifest, where: str) -> None:
    names = {s.name for s in m.sources}
    for text in _manifest_strings(m):
        for match in re.finditer(r"\{([^{}]*)\}", text):
            token = match.group(1)
            if not PLACEHOLDER_RE.fullmatch("{" + token + "}"):
                raise InstallError(f"{where}: unknown placeholder {{{token}}}")
            if token.startswith("src:") and token[4:] not in names:
                raise InstallError(f"{where}: {{{token}}} names no [[sources]] entry")


def load_manifest(path: str | Path) -> Manifest:
    path = Path(path)
    if not path.is_file():
        raise InstallError(f"{path} not found")
    return parse_manifest(_toml_loads(path.read_text()), path)


def manifests_dir() -> Path:
    """``src/hibench/benchmarks``: each ``<suite>/install.toml`` is a manifest."""
    return Path(__file__).resolve().parents[1] / "benchmarks"


def all_manifests(root: Path | None = None) -> list[Manifest]:
    root = root or manifests_dir()
    return [load_manifest(p) for p in sorted(root.glob(f"*/{MANIFEST}"))]


def resolve(names: Sequence[str], manifests: Sequence[Manifest],
            all_: bool = False) -> list[Manifest]:
    """The manifests named by suite, in the order given; all of them with ``all_``."""
    if all_:
        if names:
            raise UsageError("give suite names or --all, not both")
        return list(manifests)
    if not names:
        raise UsageError("name at least one suite (or --all)")
    by_suite = {m.suite: m for m in manifests}
    out = []
    for n in names:
        if n not in by_suite:
            known = ", ".join(sorted(by_suite)) or "none"
            raise UsageError(f"no install manifest for suite {n!r}; suites with one: {known}")
        out.append(by_suite[n])
    return out
