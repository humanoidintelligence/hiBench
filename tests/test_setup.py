"""``hibench setup`` against a fake machine, a fake conda and a fake pip.

No network, no package installs, no downloads: the machine is a :class:`setup.Probe` with
canned ``nvidia-smi`` / ``ldconfig -p`` answers, conda makes a venv of this Python, pip is
a recorder (the ``fake_tools`` fixture of ``test_install``). The smoke run is a real
``hibench run reach --policy idle`` in that venv: ``reach`` needs no simulator.
"""

from __future__ import annotations

import json
import os
import textwrap
from pathlib import Path

import pytest
from test_install import PY, _calls

from hibench.cli import main
from hibench.setup import install as ins
from hibench.setup import manifest as mf
from hibench.setup import report as rp
from hibench.setup import shell as sh
from hibench.setup import steps
from hibench.setup import suite as su
from hibench.setup import system as sy

LDCONFIG_FULL = textwrap.dedent("""\
    1234 libs found in cache `/etc/ld.so.cache'
    \tlibvulkan.so.1 (libc6,x86-64) => /lib/x86_64-linux-gnu/libvulkan.so.1
    \tlibEGL_nvidia.so.0 (libc6,x86-64) => /lib/x86_64-linux-gnu/libEGL_nvidia.so.0
    \tlibEGL.so.1 (libc6,x86-64) => /lib/x86_64-linux-gnu/libEGL.so.1
    \tlibOSMesa.so.8 (libc6,x86-64) => /lib/x86_64-linux-gnu/libOSMesa.so.8
    """)


class FakeProbe(sy.Probe):
    def __init__(self, smi: str | None = "NVIDIA RTX 4090, 580.0", libs: str = LDCONFIG_FULL,
                 icd: bool = True, free_gb: float = 500.0, tools: bool = True):
        self.smi, self.libs, self.icd, self.free_gb, self.tools = smi, libs, icd, free_gb, tools

    def nvidia_smi(self):
        return self.smi

    def ldconfig(self):
        return self.libs

    def glob(self, pattern):
        if "vulkan" in pattern and self.icd:
            return [pattern.replace("*", "")]
        return []

    def disk_free_gb(self, path):
        return self.free_gb

    def which(self, name):
        return f"/usr/bin/{name}" if self.tools else None


def _manifest(tmp_path: Path, body: str, name: str = "m") -> mf.Manifest:
    path = tmp_path / name / "install.toml"
    path.parent.mkdir(exist_ok=True)
    path.write_text(textwrap.dedent(body))
    return mf.load_manifest(path)


def _reach(tmp_path: Path, extra: str = "") -> mf.Manifest:
    """A manifest for the dependency-free ``reach`` suite, so the smoke run is real."""
    return _manifest(tmp_path, f"""\
        suite = "reach"
        python = "{PY}"
        check = "{{python}} -c 'import hibench'"

        [system]
        gl = "egl"
        disk_gb = 1

        [smoke]
        max_steps = 5
        timeout = 120

        [[assets]]
        name = "data"
        size = "1 KB"
        run = "mkdir -p {{home}}/data && echo x > {{home}}/data/a"
        check = "test -f {{home}}/data/a"
        {extra}
        """)


def _steps(report: dict, suite: int = 0) -> dict[str, dict]:
    return {f"{s['kind']}/{s['name']}": s for s in report["targets"][suite]["items"]}


def _code(report: dict) -> int:
    return rp.exit_code(report)


# --------------------------------------------------------------------------- manifests


def test_shipped_manifests_have_setup_fields():
    ms = {m.suite: m for m in mf.all_manifests()}
    for suite in ("metaworld", "libero", "robocasa365"):
        assert ms[suite].auto and ms[suite].system.gl == "egl", suite
    for m in ms.values():
        assert m.auto or m.docs, m.suite
        assert m.docs == "" or m.docs.startswith("docs/benchmarks/"), m.suite
        if m.docs:
            page = Path(__file__).resolve().parents[1] / m.docs.split("#")[0]
            assert page.is_file(), (m.suite, m.docs)


@pytest.mark.parametrize("body, msg", [
    ('[system]\ngl = "x11"\n', "gl must be one of"),
    ('[system]\ngpu = "yes"\n', "gpu must be true or false"),
    ('[system]\ndisk_gb = -1\n', "disk_gb must be"),
    ('[system]\nram = 1\n', "unknown key"),
    ('[smoke]\ntasks = "all"\n', "tasks must be task ids"),
    ('[smoke]\nmax_steps = -1\n', "max_steps must be"),
    ('[smoke]\ntimeout = 0\n', "timeout must be > 0"),
    ('auto = false\n', "auto = false needs docs"),
    ('[hirobot]\nassets = "g1"\n', "assets must be"),
])
def test_bad_setup_fields(tmp_path, body, msg):
    with pytest.raises(mf.InstallError, match=msg):
        _manifest(tmp_path, f'suite = "x"\npython = "3.11"\ncheck = "true"\n{body}')


# --------------------------------------------------------------------------- system


def test_system_all_present(tmp_path):
    facts = sy.Facts.read(FakeProbe())
    rows = {s.name: s for s in sy.system_report(facts, tmp_path, [_reach(tmp_path)])}
    assert [rows[n].status for n in ("gpu", "egl", "osmesa", "vulkan", "disk", "conda")] == \
        ["ok"] * 6
    assert "RTX 4090" in rows["gpu"].reason


def test_system_missing_libraries_print_fixes_only(tmp_path):
    libs = "\tlibGL.so.1 (libc6,x86-64) => /lib/libGL.so.1\n"
    facts = sy.Facts.read(FakeProbe(smi=None, libs=libs, icd=False))
    m = _manifest(tmp_path, f"""\
        suite = "x"
        python = "{PY}"
        check = "true"
        [system]
        gpu = true
        gl = "egl"
        vulkan = true
        """)
    rows = {s.name: s for s in sy.system_report(facts, tmp_path, [m])}
    assert rows["gpu"].status == "missing" and rows["gpu"].required
    assert rows["egl"].status == "missing" and rows["egl"].how.startswith("sudo apt-get")
    assert rows["vulkan"].status == "missing" and "libvulkan1" in rows["vulkan"].how
    assert not any(r.auto for r in rows.values())  # system software: never installed
    # nobody asked for OSMesa: reported, but not a blocker
    assert rows["osmesa"].status == "missing" and not rows["osmesa"].required
    assert "mesalib" in rows["osmesa"].how


def test_egl_without_nvidia_vendor_on_a_gpu_machine(tmp_path):
    libs = "\tlibEGL.so.1 (libc6,x86-64) => /lib/libEGL.so.1\n"
    ok, why = sy.Facts.read(FakeProbe(libs=libs)).egl()
    assert not ok and "NVIDIA EGL vendor" in why
    # without a GPU, Mesa's EGL is enough
    ok, _ = sy.Facts.read(FakeProbe(smi=None, libs=libs)).egl()
    assert ok


def test_egl_or_osmesa_falls_back(tmp_path):
    libs = "\tlibOSMesa.so.8 (libc6,x86-64) => /lib/libOSMesa.so.8\n"
    m = _manifest(tmp_path, f'suite = "x"\npython = "{PY}"\ncheck = "true"\n'
                            '[system]\ngl = "egl-or-osmesa"\n')
    rep = rp.SuiteReport("x", "", "")
    t = steps.target_for(m, tmp_path)
    sy.suite_system(m, t, sy.Facts.read(FakeProbe(libs=libs)), rep)
    assert rep.items[0].status == "ok" and "MUJOCO_GL=osmesa" in rep.items[0].reason


def test_gpu_failure_stops_before_the_env(tmp_path, fake_tools):
    m = _manifest(tmp_path, f'suite = "x"\npython = "{PY}"\ncheck = "true"\n[system]\ngpu = true\n')
    report = su.setup([m], tmp_path / "home", probe=FakeProbe(smi=None), hibench="-e /x")
    steps = _steps(report)
    assert steps["system/gpu"]["status"] == "missing"
    assert steps["env/env"]["status"] == "blocked" and steps["env/env"]["blocked_by"] == ["gpu"]
    assert steps["smoke/smoke"]["status"] == "blocked"
    assert _code(report) == 1
    assert _calls(fake_tools) == []


def test_not_enough_disk(tmp_path, fake_tools):
    m = _reach(tmp_path)
    report = su.setup([m], tmp_path / "home", mode="check", probe=FakeProbe(free_gb=0.5))
    disk = _steps(report)["system/disk"]
    assert disk["status"] == "missing" and "--home" in disk["how"]
    assert _steps(report)["env/env"]["blocked_by"] == ["disk"]


# --------------------------------------------------------------------------- modes


def test_dry_run_on_an_empty_home_writes_nothing(tmp_path, fake_tools):
    home = tmp_path / "home"
    su.setup([_reach(tmp_path, extra='[env]\nX_CONFIG = "{config}"\n')], home,
             mode="dry_run", probe=FakeProbe())
    assert not home.exists()
    assert _calls(fake_tools) == []


def test_check_on_an_empty_home_writes_nothing(tmp_path, fake_tools):
    home = tmp_path / "home"
    report = su.setup([_reach(tmp_path)], home, mode="check", probe=FakeProbe())
    steps = _steps(report)
    assert steps["env/env"]["status"] == "missing" and steps["env/env"]["auto"]
    assert "conda" in steps["env/env"]["how"] and "create" in steps["env/env"]["how"]
    assert steps["env/check"]["status"] == "blocked"
    # --check does not run the smoke episode by default: unknown, not required
    assert steps["smoke/smoke"]["status"] == "unknown" and not steps["smoke/smoke"]["required"]
    assert _code(report) == 1
    assert not home.exists()
    assert _calls(fake_tools) == []


def _tree(root: Path) -> set[str]:
    return {str(p.relative_to(root)) for p in root.rglob("*")} if root.exists() else set()


def _venv(path: Path) -> Path:
    import subprocess
    import sys
    subprocess.run([sys.executable, "-m", "venv", "--without-pip", "--system-site-packages",
                    str(path)], check=True)
    return path


@pytest.mark.parametrize("args", [["--check", "--smoke"], ["--dry-run"]])
def test_check_and_dry_run_write_nothing_and_read_no_input(tmp_path, fake_tools, monkeypatch,
                                                           capsys, args):
    """--check / --dry-run leave HOME and HIBENCH_HOME as they were, with stdin closed.

    The env is a hand-built one (the case that wrote ~/.cache/hibench/config before): its
    [env] has a value pointing into $HIBENCH_HOME, and the suite is reach, so --smoke is a
    real run of `hibench run` in it.
    """
    import io
    home_dir, hb_home = tmp_path / "userhome", tmp_path / "hbhome"
    (home_dir / ".config").mkdir(parents=True)
    (home_dir / ".config" / "keep").write_text("x")
    hb_home.mkdir()
    (hb_home / "keep").write_text("x")
    monkeypatch.setenv("HOME", str(home_dir))
    monkeypatch.setenv("HIBENCH_HOME", str(hb_home))
    monkeypatch.delenv("X_CONFIG", raising=False)
    closed = io.StringIO("")
    closed.close()
    monkeypatch.setattr("sys.stdin", closed)
    manifest = _reach(tmp_path, extra='[env]\nX_CONFIG = "{config}"\n')
    monkeypatch.setattr(mf, "all_manifests", lambda root=None: [manifest])
    monkeypatch.setattr(su, "Probe", FakeProbe)
    prefix = _venv(tmp_path / "byhand")
    before = (_tree(home_dir), _tree(hb_home), _tree(prefix))
    code = main(["setup", "reach", *args, "--prefix", str(prefix), "--json"])
    report = json.loads(capsys.readouterr().out)
    assert (_tree(home_dir), _tree(hb_home), _tree(prefix)) == before
    assert code == 0, [s for s in report["targets"][0]["items"] + report["system"]
                       if s["status"] != "ok"]
    if "--smoke" in args:
        assert _steps(report)["smoke/smoke"]["status"] == "ok"
    assert _calls(fake_tools) == []


def test_check_that_prompts_fails_instead_of_waiting(tmp_path, fake_tools):
    m = _manifest(tmp_path, f"""\
        suite = "x"
        python = "{PY}"
        check = "{{python}} -c 'input(\\"benchmark root? \\")'"
        """)
    prefix = _venv(tmp_path / "byhand")
    report = su.setup([m], tmp_path / "home", mode="check", prefix=str(prefix),
                      probe=FakeProbe())
    check = _steps(report)["env/check"]
    assert check["status"] == "failed" and sh.PROMPTED in check["error"]
    assert _code(report) == 1


def test_smoke_that_prompts_fails_instead_of_waiting(tmp_path, fake_tools, monkeypatch):
    import sys
    monkeypatch.setattr(su, "smoke_command", lambda m, t, out: [
        sys.executable, "-c", "input('dataset path? ')"])
    prefix = _venv(tmp_path / "byhand")
    report = su.setup([_reach(tmp_path)], tmp_path / "home", mode="check", smoke=True,
                      prefix=str(prefix), probe=FakeProbe())
    smoke = _steps(report)["smoke/smoke"]
    assert smoke["status"] == "failed" and sh.PROMPTED in smoke["error"], smoke


def test_dry_run_lists_the_smoke_command_and_exits_0(tmp_path, fake_tools):
    report = su.setup([_reach(tmp_path)], tmp_path / "home", mode="dry_run", probe=FakeProbe(),
                      hibench="-e /src/hibench")
    steps = _steps(report)
    # dry_run: a missing item apply would do itself counts as ready (the shared rule)
    assert _code(report) == 0 and report["ready"]
    assert steps["env/package:hibench"]["status"] == "missing"
    assert steps["env/package:hibench"]["auto"]
    assert "-e /src/hibench" in steps["env/package:hibench"]["how"]
    assert steps["smoke/smoke"]["status"] == "missing"
    assert "--policy idle" in steps["smoke/smoke"]["how"]
    assert "-e /src/hibench" in " ".join(rp.commands(report))
    assert not any("--policy idle" in c for c in rp.commands(report))
    assert _calls(fake_tools) == []


def test_setup_then_check_then_rerun(tmp_path, fake_tools, capsys):
    home = tmp_path / "home"
    m = _reach(tmp_path)
    report = su.setup([m], home, probe=FakeProbe(), hibench="-e /src/hibench")
    steps = _steps(report)
    assert _code(report) == 0, json.dumps(report, indent=1)
    assert report["targets"][0]["ready"] and report["mode"] == "apply"
    assert steps["env/env"]["status"] == "installed"
    assert steps["data/assets:data"]["status"] == "downloaded"
    assert not any(k.startswith("model/") for k in steps)  # reach needs no hiRobot models
    smoke = steps["smoke/smoke"]
    assert smoke["status"] == "ok" and "1 episode(s)" in smoke["reason"], smoke
    assert (home / "smoke" / "reach.json").is_file()

    # --check: everything ok, nothing run
    fake_tools.unlink()
    report = su.setup([m], home, mode="check", probe=FakeProbe(), hibench="-e /src/hibench")
    assert _code(report) == 0, json.dumps(report, indent=1)
    assert _steps(report)["env/env"]["status"] == "ok"
    assert _steps(report)["smoke/smoke"]["status"] == "unknown"
    assert [c for c in _calls(fake_tools) if c[0] != "info"] == []

    # --check --smoke runs it, without leaving a summary behind
    (home / "smoke" / "reach.json").unlink()
    report = su.setup([m], home, mode="check", smoke=True, probe=FakeProbe(),
                      hibench="-e /src/hibench")
    assert _steps(report)["smoke/smoke"]["status"] == "ok"
    assert not (home / "smoke" / "reach.json").exists()


def test_manual_step_left_gives_exit_1(tmp_path, fake_tools):
    extra = textwrap.dedent("""\
        [[manual]]
        name = "tos"
        check = "test -f {home}/accepted"
        instructions = "accept the terms at https://example.invalid, then touch {home}/accepted"
        """)
    home = tmp_path / "home"
    m = _reach(tmp_path, extra)
    report = su.setup([m], home, probe=FakeProbe(), hibench="-e /src/hibench")
    steps = _steps(report)
    tos = steps["data/tos"]
    assert tos["status"] == "missing" and not tos["auto"]
    assert str(home.resolve() / "accepted") in tos["how"]
    assert steps["smoke/smoke"]["status"] == "blocked" and "tos" in steps["smoke/smoke"]["blocked_by"]
    assert _code(report) == 1
    (home / "accepted").touch()
    report = su.setup([m], home, mode="check", probe=FakeProbe(), hibench="-e /src/hibench")
    assert _code(report) == 0


def test_failing_check_is_failed_in_setup(tmp_path, fake_tools):
    m = _manifest(tmp_path, f'suite = "reach"\npython = "{PY}"\ncheck = "false"\n')
    report = su.setup([m], tmp_path / "home", probe=FakeProbe(), hibench="-e /x")
    assert _steps(report)["env/check"]["status"] == "failed"
    assert _steps(report)["smoke/smoke"]["status"] == "blocked"
    assert _code(report) == 1


def test_install_error_becomes_a_failed_step(tmp_path, upstream, fake_tools):
    repo = upstream[0]
    m = _manifest(tmp_path, f"""\
        suite = "reach"
        python = "{PY}"
        check = "true"
        [[sources]]
        name = "up"
        url = "{repo}"
        commit = "{'0' * 40}"
        """)
    report = su.setup([m], tmp_path / "home", probe=FakeProbe(), hibench="-e /x")
    steps = _steps(report)
    assert steps["env/install"]["status"] == "failed"
    assert "source up" in steps["env/install"]["error"]
    assert steps["smoke/smoke"]["blocked_by"] == ["install"]
    assert _code(report) == 1


def test_smoke_failure_is_reported(tmp_path, fake_tools):
    m = _reach(tmp_path)
    m.smoke.tasks = "999"  # reach has no task 999: hibench run exits non-zero
    report = su.setup([m], tmp_path / "home", probe=FakeProbe(), hibench="-e /x")
    smoke = _steps(report)["smoke/smoke"]
    assert smoke["status"] == "failed" and "exit" in smoke["error"]
    assert "--tasks 999" in smoke["how"]


# --------------------------------------------------------------------------- manual suites


def _manual_suite(tmp_path: Path) -> mf.Manifest:
    return _manifest(tmp_path, f"""\
        suite = "reach"
        python = "{PY}"
        auto = false
        docs = "docs/benchmarks/handson.md#environment"
        check = "{{python}} -c 'import hibench'"
        [system]
        vulkan = true
        """)


def test_auto_false_without_env_points_at_docs(tmp_path, fake_tools):
    report = su.setup([_manual_suite(tmp_path)], tmp_path / "home", probe=FakeProbe())
    env = _steps(report)["env/env"]
    assert env["status"] == "missing" and not env["auto"]
    assert "docs/benchmarks/handson.md" in env["how"]
    assert _code(report) == 1
    assert _calls(fake_tools) == []


def test_auto_false_checks_a_hand_built_env(tmp_path, fake_tools):
    import subprocess
    import sys

    prefix = tmp_path / "byhand"
    subprocess.run([sys.executable, "-m", "venv", "--without-pip", "--system-site-packages",
                    str(prefix)], check=True)
    report = su.setup([_manual_suite(tmp_path)], tmp_path / "home", prefix=str(prefix),
                      probe=FakeProbe())
    steps = _steps(report)
    assert steps["env/env"]["status"] == "ok" and "only checked" in steps["env/env"]["reason"]
    assert steps["smoke/smoke"]["status"] == "ok", steps["smoke/smoke"]
    assert _code(report) == 0
    assert not (prefix / ".hibench").exists()
    assert _calls(fake_tools) == []


def test_adopted_env_keeps_the_users_settings(tmp_path, monkeypatch):
    m = _manifest(tmp_path, f"""\
        suite = "x"
        python = "{PY}"
        check = "true"
        [env]
        MUJOCO_GL = "egl"
        X_CONFIG = "{{config}}"
        X_OWN = "{{home}}/own"
        X_SHELL = "{{home}}/shell"
        """)
    prefix = tmp_path / "byhand"
    (prefix / "conda-meta").mkdir(parents=True)
    (prefix / "conda-meta" / "state").write_text(json.dumps(
        {"env_vars": {"X_OWN": "/mine", "OTHER": "1"}}))
    monkeypatch.setenv("X_SHELL", "/from-shell")
    monkeypatch.delenv("X_CONFIG", raising=False)
    env = su.adopted_env(m, steps.target_for(m, tmp_path / "home", str(prefix)))
    assert env["MUJOCO_GL"] == "egl"          # a constant: kept
    assert "X_CONFIG" not in env              # points into $HIBENCH_HOME: dropped
    assert env["X_OWN"] == "/mine"            # the env's own conda var wins
    assert env["X_SHELL"] == "/from-shell"    # then the shell's
    assert env["OTHER"] == "1"


def test_install_refuses_auto_false(tmp_path):
    with pytest.raises(mf.InstallError, match="cannot build"):
        ins.install([_manual_suite(tmp_path)], tmp_path / "home")


def _fake_python(tmp_path: Path, mcp: bool) -> steps.Target:
    """A target whose python only answers ``-c 'import mcp'`` (exit 0 when ``mcp``)."""
    m = _manual_suite(tmp_path)
    py = tmp_path / "env" / "bin" / "python"
    py.parent.mkdir(parents=True)
    py.write_text(f"#!/bin/sh\nexit {0 if mcp else 1}\n")
    py.chmod(0o755)
    return steps.target_for(m, tmp_path / "home", str(tmp_path / "env"))


@pytest.mark.parametrize("mcp", [True, False])
def test_mcp_is_an_optional_item(tmp_path, mcp):
    t = _fake_python(tmp_path, mcp)
    rep = rp.SuiteReport("reach", str(t.prefix), "", "check")
    su._mcp(t, dict(os.environ), rep)
    (item,) = rep.items
    assert (item.kind, item.name, item.required) == ("env", "mcp", False)
    assert item.status == ("ok" if mcp else "missing")
    if not mcp:
        assert "pip install 'mcp>=2.3,<3'" in item.how and "pip check" in item.how
    assert rep.ready  # optional: a missing mcp does not make the suite not ready


class _AssetsBench:
    def __init__(self, have):
        self.have = have

    def tasks(self):
        return list(range(len(self.have)))

    def task_assets(self, task):
        if os.environ.get("X_ROOT") != "/r":
            raise AssertionError("the suite env's variables are not set")
        return self.have[task]


@pytest.mark.parametrize("have, status", [([True, False, False], "ok"),
                                          ([False, False], "missing"),
                                          ([None, None], None)])
def test_task_assets_item(tmp_path, monkeypatch, have, status):
    import hibench.registry as reg

    monkeypatch.setattr(reg, "make_benchmark", lambda name: _AssetsBench(have))
    monkeypatch.delenv("X_ROOT", raising=False)
    m = _manual_suite(tmp_path)
    rep = rp.SuiteReport("reach", "", "", "check")
    su._task_assets(m, {**os.environ, "X_ROOT": "/r"}, rep)
    assert "X_ROOT" not in os.environ  # restored
    if status is None:
        assert rep.items == []
        return
    (item,) = rep.items
    assert (item.kind, item.name, item.status) == ("data", "task-assets", status)
    assert f"{sum(have)}/{len(have)} tasks" in item.reason
    assert rep.ready is (status == "ok")


def test_locomanilab_checks_the_amo_weights():
    m = {m.suite: m for m in mf.all_manifests()}["locomanilab"]
    (amo,) = [s for s in m.manual if s.name == "amo-weights"]
    assert "checkpoints/amo/amo_jit.pt" in amo.check
    assert "download_g1_checkpoints.py --family amo" in amo.instructions


# --------------------------------------------------------------------------- hiRobot


def test_hirobot_models_are_checked_in_the_env(tmp_path, fake_tools):
    m = _reach(tmp_path, '[hirobot]\nassets = ["no_such_model"]\n')
    t = steps.target_for(m, tmp_path / "home")
    rows = su.hirobot_setup(m, t, "check", {})
    assert rows[0].status == "missing" and "assets fetch no_such_model" in rows[0].how
    assert rows[0].kind == "model" and rows[0].source == "hirobot" and rows[0].auto


# --------------------------------------------------------------------------- JSON / CLI


def _check_shape(report: dict) -> None:
    """The fields every hi* setup report has (hiRobot's schema 1)."""
    assert {"tool", "schema", "mode", "ready", "targets"} <= set(report)
    assert report["tool"] == "hibench setup" and report["schema"] == 1
    assert report["mode"] in ("apply", "check", "dry_run")
    for t in report["targets"]:
        assert {"target", "kind", "ready", "items"} <= set(t)
        for it in t["items"] + report.get("system", []):
            assert {"kind", "name", "required", "status"} <= set(it), it
            assert isinstance(it["required"], bool)
            assert it["status"] in rp.STATUSES, it
            assert "fix" not in it and "stage" not in it
            if it["status"] == "failed":
                assert it.get("error"), it
            if it["status"] == "blocked":
                assert it.get("blocked_by"), it
    assert report["ready"] == all(t["ready"] for t in report["targets"])


def test_json_schema_is_shared(tmp_path, fake_tools, capsys, monkeypatch):
    monkeypatch.setattr(su, "Probe", FakeProbe)
    code = main(["setup", "metaworld", "--check", "--json", "--home", str(tmp_path / "h")])
    out = capsys.readouterr().out
    report = json.loads(out)  # stdout is one JSON object, nothing else
    _check_shape(report)
    assert report["mode"] == "check" and not report["ready"]
    assert code == 1
    t = report["targets"][0]
    assert t["target"] == "metaworld" and t["kind"] == "suite"
    names = [s["name"] for s in t["items"]]
    assert names[:3] == ["gl:egl", "disk", "env"]


def test_target_has_env_prefix_and_python(tmp_path, fake_tools):
    """A launcher (hiUI) reads ``path`` and ``python`` to run a suite in its environment."""
    m, home = _reach(tmp_path), tmp_path / "home"
    before = su.setup([m], home, mode="check", probe=FakeProbe())["targets"][0]
    t = ins.target_for(m, home)
    assert before["path"] == str(t.prefix) and before["python"] is None
    after = su.setup([m], home, mode="apply", smoke=False, probe=FakeProbe(),
                     hibench="-e /x")["targets"][0]
    assert after["path"] == str(t.prefix) and after["python"] == str(t.python)
    assert Path(after["python"]).is_file()


def test_statuses_are_the_shared_eight():
    assert rp.STATUSES == ("ok", "missing", "installed", "downloaded", "failed", "blocked",
                           "external", "unknown")
    assert rp.MODES == ("apply", "check", "dry_run")
    with pytest.raises(ValueError):
        rp.Item("env", "x", "manual")
    with pytest.raises(ValueError):
        rp.Item("env", "x", "skipped")


@pytest.mark.parametrize("mode", ["apply", "check", "dry_run"])
def test_every_mode_gives_the_shared_shape(tmp_path, fake_tools, mode):
    extra = textwrap.dedent("""\
        [[manual]]
        name = "tos"
        check = "test -f {home}/accepted"
        instructions = "accept the terms"
        """)
    report = su.setup([_reach(tmp_path, extra)], tmp_path / "home", mode=mode,
                      probe=FakeProbe(smi=None, libs=""), hibench="-e /x")
    _check_shape(report)
    assert report["mode"] == mode


def test_json_error_is_json(capsys):
    assert main(["setup", "no_such_suite", "--json"]) == 2
    out = json.loads(capsys.readouterr().out)
    assert out["tool"] == "hibench setup" and out["ready"] is False
    assert "no install manifest" in out["error"]


def test_exit_codes_0_1_2(tmp_path, fake_tools, capsys, monkeypatch):
    monkeypatch.setattr(su, "Probe", FakeProbe)
    home = str(tmp_path / "h")
    assert main(["setup", "libero", "--dry-run", "--home", home]) == 0
    assert main(["setup", "libero", "--check", "--home", home]) == 1
    assert main(["setup", "libero", "--all", "--check"]) == 2
    assert main(["setup", "--check"]) == 2
    assert main(["setup", "libero", "metaworld", "--check", "--name", "x"]) == 2
    capsys.readouterr()


def test_cli_text_report(tmp_path, fake_tools, capsys, monkeypatch):
    monkeypatch.setattr(su, "Probe", FakeProbe)
    assert main(["setup", "libero", "--dry-run", "--home", str(tmp_path / "h")]) == 0
    out = capsys.readouterr().out
    assert "source:LIBERO" in out and "MISSING" in out and "--policy idle" in out
    assert not (tmp_path / "h").exists()


class _Stdin:
    def __init__(self, tty: bool, answer: str = ""):
        self.tty, self.answer = tty, answer

    def isatty(self):
        return self.tty

    def readline(self):
        return self.answer


def test_apply_without_yes_and_no_terminal_only_checks(tmp_path, fake_tools, capsys,
                                                       monkeypatch):
    monkeypatch.setattr(su, "Probe", FakeProbe)
    monkeypatch.setattr("sys.stdin", _Stdin(tty=False))
    home = tmp_path / "h"
    code = main(["setup", "metaworld", "--json", "--home", str(home)])
    captured = capsys.readouterr()
    report = json.loads(captured.out)
    assert report["mode"] == "check" and code == 1
    assert "--yes" in captured.err
    assert not home.exists()
    assert _calls(fake_tools) == []


def test_apply_asks_first_and_no_means_check(tmp_path, fake_tools, capsys, monkeypatch):
    monkeypatch.setattr(su, "Probe", FakeProbe)
    monkeypatch.setattr("sys.stdin", _Stdin(tty=True))
    asked = []
    monkeypatch.setattr("builtins.input", lambda prompt="": asked.append(prompt) or "n")
    home = tmp_path / "h"
    code = main(["setup", "metaworld", "--json", "--home", str(home), "--hibench", "-e /x"])
    captured = capsys.readouterr()
    assert asked == ["Run these? [y/N] "]
    assert "conda" in captured.err and "-e /x" in captured.err  # the commands are listed
    assert json.loads(captured.out)["mode"] == "check" and code == 1
    assert not home.exists()
    assert _calls(fake_tools) == []


def test_yes_installs_without_asking(tmp_path, fake_tools, capfd, monkeypatch):
    # capfd, not capsys: with --json, install commands' stdout goes to the real stderr fd
    monkeypatch.setattr(su, "Probe", FakeProbe)
    monkeypatch.setattr("sys.stdin", _Stdin(tty=False))
    monkeypatch.setattr("builtins.input", lambda prompt="": pytest.fail("asked"))
    manifest = _reach(tmp_path)
    monkeypatch.setattr(mf, "all_manifests", lambda root=None: [manifest])
    code = main(["setup", "reach", "-y", "--json", "--home", str(tmp_path / "h"),
                 "--hibench", "-e /src/hibench"])
    report = json.loads(capfd.readouterr().out)
    assert report["mode"] == "apply" and code == 0, report
    assert _steps(report)["env/env"]["status"] == "installed"


def test_cli_check_and_dry_run_exclusive(capsys):
    with pytest.raises(SystemExit):
        main(["setup", "metaworld", "--check", "--dry-run"])


# --------------------------------------------------------------------------- named envs


def _fake_env(root: Path, name: str) -> Path:
    """A conda-style env ``root/name`` whose ``bin/python`` is this Python (a venv)."""
    import subprocess
    import sys

    prefix = root / name
    subprocess.run([sys.executable, "-m", "venv", "--without-pip", "--system-site-packages",
                    str(prefix)], check=True)
    return prefix


def test_env_name_and_var():
    assert steps.env_name("libero_mem") == "hibench-libero-mem"
    assert steps.env_name("reach") == "hibench-reach"
    assert steps.env_var("vln_ce") == "HIBENCH_ENV_VLN_CE"


def test_named_env_dirs_order(tmp_path, monkeypatch):
    monkeypatch.undo()  # the real lookup, not the conftest's empty one
    a, b = tmp_path / "a", tmp_path / "b"
    monkeypatch.setenv("CONDA_ENVS_PATH", f"{a}{os.pathsep}{b}")
    monkeypatch.setenv("CONDA_EXE", str(tmp_path / "base" / "bin" / "conda"))
    dirs = steps.named_env_dirs()
    assert dirs[:3] == [a, b, (tmp_path / "base" / "envs").resolve()]
    assert len(dirs) == len(set(dirs))


def test_setup_finds_a_named_conda_env(tmp_path, fake_tools, monkeypatch):
    envs = tmp_path / "envs"
    prefix = _fake_env(envs, "hibench-reach")
    monkeypatch.setattr(steps, "named_env_dirs", lambda: [envs])
    m, home = _reach(tmp_path), tmp_path / "home"
    for mode in ("check", "apply"):
        report = su.setup([m], home, mode=mode, smoke=False, probe=FakeProbe(),
                          hibench="-e /x")
        t = report["targets"][0]
        assert t["path"] == str(prefix) and t["python"] == str(prefix / "bin" / "python")
        assert t["activate"] == "conda activate hibench-reach"
        st = _steps(report)
        assert st["env/env"]["status"] == "ok"
        assert "found as conda env hibench-reach" in st["env/env"]["reason"]
        assert st["env/check"]["status"] == "ok"
        assert st["data/assets"]["status"] == "unknown"  # not fetched into the user's env
    assert _calls(fake_tools) == []  # apply built nothing and installed nothing
    assert not (prefix / ".hibench").exists() and not (home / "conda").exists()


def test_hibench_home_env_wins_over_a_named_one(tmp_path, fake_tools, monkeypatch):
    envs = tmp_path / "envs"
    _fake_env(envs, "hibench-reach")
    monkeypatch.setattr(steps, "named_env_dirs", lambda: [envs])
    m, home = _reach(tmp_path), tmp_path / "home"
    own = _fake_env(home / "conda", "reach")
    t = steps.target_for(m, home, lookup=True)
    assert t.prefix == own and not t.found
    assert steps.target_for(m, home).prefix == own  # install: never looks


def test_env_var_names_the_env(tmp_path, fake_tools, monkeypatch):
    envs = tmp_path / "envs"
    other = _fake_env(envs, "my-reach")
    monkeypatch.setattr(steps, "named_env_dirs", lambda: [envs])
    m, home = _reach(tmp_path), tmp_path / "home"
    _fake_env(home / "conda", "reach")  # the variable wins even over $HIBENCH_HOME's env
    monkeypatch.setenv("HIBENCH_ENV_REACH", "my-reach")
    t = steps.target_for(m, home, lookup=True)
    assert (t.prefix, t.named, t.found) == (other, "my-reach", "$HIBENCH_ENV_REACH")
    monkeypatch.setenv("HIBENCH_ENV_REACH", str(other))  # a path works too
    assert steps.target_for(m, home, lookup=True).prefix == other.resolve()
    monkeypatch.setenv("HIBENCH_ENV_REACH", "nope")
    with pytest.raises(mf.UsageError, match="HIBENCH_ENV_REACH=nope"):
        steps.target_for(m, home, lookup=True)
    # --prefix / --name still win over everything
    assert steps.target_for(m, home, str(tmp_path / "p"), lookup=True).prefix == tmp_path / "p"


def test_install_ignores_named_envs(tmp_path, fake_tools, monkeypatch):
    envs = tmp_path / "envs"
    _fake_env(envs, "hibench-reach")
    monkeypatch.setattr(steps, "named_env_dirs", lambda: [envs])
    m, home = _reach(tmp_path), tmp_path / "home"
    assert steps.target_for(m, home).prefix == home / "conda" / "reach"


def test_status_agrees_with_setup(tmp_path, fake_tools, monkeypatch, capsys):
    envs = tmp_path / "envs"
    prefix = _fake_env(envs, "hibench-reach")
    monkeypatch.setattr(steps, "named_env_dirs", lambda: [envs])
    m, home = _reach(tmp_path), tmp_path / "home"
    lines, good = ins.status_lines(m, home)
    text = "\n".join(lines)
    assert str(prefix) in text and "found as conda env hibench-reach" in text
    assert good and "-> ready" in lines[0] and "conda activate hibench-reach" in text
