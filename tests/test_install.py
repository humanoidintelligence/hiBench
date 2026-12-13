"""``hibench install | fetch | status`` against a fake conda, a fake pip and a local git repo.

No network: conda is a script that makes a venv, pip is replaced by a recorder, the
upstream source is a git repository in the test's temporary directory.
"""

from __future__ import annotations

import json
import os
import sys
import textwrap
from pathlib import Path

import pytest
from conftest import _git

from hibench.cli import main
from hibench.setup import install as ins
from hibench.setup import manifest as mf
from hibench.setup import steps

PY = "{}.{}".format(*sys.version_info[:2])


def _calls(log: Path, tool: str | None = None) -> list[list[str]]:
    if not log.is_file():
        return []
    rows = [json.loads(line) for line in log.read_text().splitlines()]
    return [r[1:] for r in rows if tool is None or r[0] == tool]


def _manifest(tmp_path: Path, body: str) -> mf.Manifest:
    path = tmp_path / "m" / "install.toml"
    path.parent.mkdir(exist_ok=True)
    path.write_text(textwrap.dedent(body))
    return mf.load_manifest(path)


def _full(tmp_path: Path, repo: Path, commit: str) -> mf.Manifest:
    return _manifest(tmp_path, f"""\
        suite = "demo"
        python = "{PY}"
        extra = "demo"
        check = "test -f {{config}}/demo.yaml"

        [[pip]]
        name = "torch"
        args = ["torch==2.1.0", "--index-url", "https://example.invalid/cpu"]

        [[sources]]
        name = "up"
        url = "{repo}"
        commit = "{commit}"
        install = "editable-compat"
        pip_args = ["--no-deps"]
        license = "MIT"

        [[files]]
        path = "demo.yaml"
        content = "root: {{src:up}}\\n"

        [[assets]]
        name = "data"
        size = "1 KB"
        run = "mkdir -p {{home}}/data && echo x > {{home}}/data/a"
        check = "test -f {{home}}/data/a"

        [env]
        DEMO_CONFIG = "{{config}}"
        """)


# --------------------------------------------------------------------------- manifests


def test_shipped_manifests_parse():
    ms = {m.suite: m for m in mf.all_manifests()}
    assert {"metaworld", "libero", "robocasa365"} <= set(ms)
    lib = ms["libero"]
    assert lib.sources[0].commit == "8f1084e3132a39270c3a13ebe37270a43ece2a01"
    assert lib.sources[0].install == "editable-compat"
    assert lib.env["LIBERO_CONFIG_PATH"] == "{config}"
    assert ms["robocasa365"].assets[0].size


@pytest.mark.parametrize("body, msg", [
    ('suite = "x"\npython = "3.11"\ncheck = "true"\nbogus = 1\n', "unknown key"),
    ('suite = "x"\npython = "3.11"\n', "check is required"),
    ('suite = "x"\npython = "py3"\ncheck = "true"\n', "python must look like"),
    (('suite = "x"\npython = "3.11"\ncheck = "true"\n[[sources]]\nname = "a"\nurl = "u"\n'
      'commit = "main"\n'), "40-character"),
    ('suite = "x"\npython = "3.11"\ncheck = "{nope}"\n', "unknown placeholder"),
    ('suite = "x"\npython = "3.11"\ncheck = "{src:a}"\n', "names no [[sources]]"),
    (('suite = "x"\npython = "3.11"\ncheck = "true"\n[[files]]\npath = "../a"\n'
      'content = "x"\n'), "relative to the config"),
])
def test_bad_manifests(tmp_path, body, msg):
    with pytest.raises(mf.InstallError, match=msg.replace("[", r"\[")):
        _manifest(tmp_path, body)


def test_resolve():
    ms = mf.all_manifests()
    assert [m.suite for m in mf.resolve(["libero"], ms)] == ["libero"]
    with pytest.raises(mf.InstallError, match="no install manifest for suite 'reach'"):
        mf.resolve(["reach"], ms)
    with pytest.raises(mf.InstallError, match="not both"):
        mf.resolve(["libero"], ms, all_=True)
    assert len(mf.resolve([], ms, all_=True)) == len(ms)


def test_fill_quotes_for_shell():
    values = {"home": "/a b"}
    assert steps.fill("ls {home}", values, shell=True) == "ls '/a b'"
    assert steps.fill("x: {home}", values) == "x: /a b"


def test_conda_placeholder(tmp_path, monkeypatch):
    m = _manifest(tmp_path, 'suite = "x"\npython = "3.11"\ncheck = "true"\n')
    t = steps.Target(home=tmp_path, prefix=tmp_path / "env")
    monkeypatch.setenv("CONDA_EXE", "/opt/conda/bin/conda")
    assert steps.placeholders(m, t)["conda"] == "/opt/conda/bin/conda"
    monkeypatch.delenv("CONDA_EXE")
    monkeypatch.setattr(steps.shutil, "which", lambda name: None)
    assert steps.placeholders(m, t)["conda"] == "conda"


def test_home_dir(monkeypatch, tmp_path):
    monkeypatch.setenv("HIBENCH_HOME", str(tmp_path))
    assert steps.home_dir() == tmp_path.resolve()
    assert steps.home_dir(tmp_path / "x") == (tmp_path / "x").resolve()


def test_self_specs_adds_extra(tmp_path):
    m = _manifest(tmp_path, f'suite = "s"\npython = "{PY}"\nextra = "e"\ncheck = "true"\n')
    specs = dict(steps.self_specs(m, None, "-e /src/hibench"))
    assert specs["hibench"] == ["-e", "/src/hibench[e]"]
    assert specs["hirobot"] == [steps.HIROBOT_SPEC]  # a direct reference is one argument
    assert steps.pip_args("hibench @ https://example.invalid/h.zip", "e") == [
        "hibench[e] @ https://example.invalid/h.zip"]
    assert steps.pip_args("-e /a") == ["-e", "/a"]
    with pytest.raises(mf.InstallError, match="empty"):
        steps.pip_args("  ")
    root = steps.hibench_checkout()
    if root is not None:  # running from a checkout
        assert dict(steps.self_specs(m, "-e /r", None))["hibench"] == ["-e", f"{root}[e]"]


# --------------------------------------------------------------------------- install


def test_install_then_rerun_skips_everything(tmp_path, upstream, fake_tools, capsys):
    repo, first, _ = upstream
    m = _full(tmp_path, repo, first)
    home = tmp_path / "home"
    assert ins.install([m], home, hibench="-e /src/hibench") == 0

    prefix = home / "conda" / "demo"
    assert (prefix / "bin" / "python").exists()
    assert _git("rev-parse", "HEAD", cwd=home / "src" / "up") == first
    assert (home / "config" / "demo" / "demo.yaml").read_text() == \
        f"root: {home.resolve() / 'src' / 'up'}\n"
    assert (home / "data" / "a").is_file()
    pip = _calls(fake_tools, "pip")
    assert pip[0][:1] == ["torch==2.1.0"]
    assert ["--no-deps", "--config-settings", "editable_mode=compat", "-e",
            str(home.resolve() / "src" / "up")] in pip
    assert ["-e", "/src/hibench[demo]"] in pip
    conda = _calls(fake_tools, "conda")
    assert conda[0][:3] == ["create", "-y", "-q"]
    assert ["env", "config", "vars", "set", "-p", str(prefix.resolve()),
            f"DEMO_CONFIG={home.resolve() / 'config' / 'demo'}"] in conda
    err = capsys.readouterr().err
    assert "license: MIT" in err and "ready. Smoke test" in err
    assert "hibench run demo --policy idle --tasks 0 --trials 1" in err

    # hirobot is not importable from the fake env unless the test env has it; the
    # rerun only re-installs what fails its import check.
    fake_tools.unlink()
    assert ins.install([m], home, hibench="-e /src/hibench") == 0
    redo = _calls(fake_tools)
    assert all(c[0] == "info" or c[:1] == ["-e"] or "hirobot" in " ".join(c) for c in redo), redo
    err = capsys.readouterr().err
    for step in ("Python", "pip torch", "source up: at", "source up (editable-compat)",
                 "demo.yaml: up to date", "assets data (1 KB): check passes", "env vars"):
        assert step in err, step


def test_new_commit_moves_checkout_and_reinstalls(tmp_path, upstream, fake_tools):
    repo, first, second = upstream
    home = tmp_path / "home"
    assert ins.install([_full(tmp_path, repo, first)], home, hibench="-e /x") == 0
    fake_tools.unlink()
    assert ins.install([_full(tmp_path, repo, second)], home, hibench="-e /x") == 0
    assert _git("rev-parse", "HEAD", cwd=home / "src" / "up") == second
    assert any("editable_mode=compat" in c for c in _calls(fake_tools, "pip"))


def test_dirty_checkout_is_not_moved(tmp_path, upstream, fake_tools):
    repo, first, second = upstream
    home = tmp_path / "home"
    ins.install([_full(tmp_path, repo, first)], home, hibench="-e /x")
    (home / "src" / "up" / "up.py").write_text("local edit\n")
    with pytest.raises(mf.InstallError, match="local changes"):
        ins.install([_full(tmp_path, repo, second)], home, hibench="-e /x")


def test_dry_run_runs_nothing(tmp_path, upstream, fake_tools, capsys):
    repo, first, _ = upstream
    home = tmp_path / "home"
    assert ins.install([_full(tmp_path, repo, first)], home, hibench="-e /x",
                       dry_run=True) == 0
    assert not home.exists()
    assert _calls(fake_tools) == []
    err = capsys.readouterr().err
    assert "would run $" in err and "assets data (1 KB)" in err and "would write" in err


def test_python_mismatch_stops(tmp_path, upstream, fake_tools):
    repo, first, _ = upstream
    home = tmp_path / "home"
    ins.install([_full(tmp_path, repo, first)], home, hibench="-e /x")
    other = "3.8" if PY != "3.8" else "3.9"
    m = _manifest(tmp_path, f'suite = "demo"\npython = "{other}"\ncheck = "true"\n')
    with pytest.raises(mf.InstallError, match=f"wants {other}"):
        ins.install([m], home, hibench="-e /x")


def test_failing_check_and_manual_step(tmp_path, fake_tools, capsys):
    home = tmp_path / "home"
    bad = _manifest(tmp_path, f'suite = "demo"\npython = "{PY}"\ncheck = "false"\n')
    with pytest.raises(mf.InstallError, match="the check fails"):
        ins.install([bad], home, hibench="-e /x")
    manual = _manifest(tmp_path, f"""\
        suite = "demo"
        python = "{PY}"
        check = "true"

        [[manual]]
        name = "dataset-tos"
        check = "test -f {{home}}/accepted"
        instructions = "Accept the terms at https://example.org, then put the data in {{home}}."
        """)
    assert ins.install([manual], home, hibench="-e /x") == ins.EXIT_MANUAL == 1
    err = capsys.readouterr().err
    assert "MANUAL STEP dataset-tos" in err and str(home.resolve()) in err
    (home / "accepted").write_text("")
    assert ins.install([manual], home, hibench="-e /x") == 0


def test_asset_check_must_pass_after_run(tmp_path, fake_tools):
    m = _manifest(tmp_path, f"""\
        suite = "demo"
        python = "{PY}"
        check = "true"

        [[assets]]
        name = "data"
        run = "true"
        check = "false"
        """)
    with pytest.raises(mf.InstallError, match="check still fails"):
        ins.install([m], tmp_path / "home", hibench="-e /x")


def test_fetch_needs_install_first_and_runs_only_assets(tmp_path, upstream, fake_tools):
    repo, first, _ = upstream
    home = tmp_path / "home"
    m = _full(tmp_path, repo, first)
    with pytest.raises(mf.InstallError, match="install demo first"):
        ins.fetch([m], home)
    ins.install([m], home, hibench="-e /x")
    (home / "data" / "a").unlink()
    fake_tools.unlink()
    assert ins.fetch([m], home) == 0
    assert (home / "data" / "a").is_file()
    assert _calls(fake_tools) == []


def test_status(tmp_path, upstream, fake_tools, capsys):
    repo, first, _ = upstream
    home = tmp_path / "home"
    m = _full(tmp_path, repo, first)
    assert ins.status([m], home) == 1
    assert "not installed" in capsys.readouterr().out
    ins.install([m], home, hibench="-e /x")
    capsys.readouterr()
    assert ins.status([m], home) == 0
    out = capsys.readouterr().out
    assert "-> ready" in out and "conda activate" in out


def test_prefix_and_name(tmp_path, upstream, fake_tools):
    repo, first, _ = upstream
    m = _full(tmp_path, repo, first)
    prefix = tmp_path / "elsewhere"
    assert ins.install([m], tmp_path / "home", prefix=str(prefix), hibench="-e /x") == 0
    assert (prefix / "bin" / "python").exists()
    with pytest.raises(mf.InstallError, match="not both"):
        steps.target_for(m, tmp_path, prefix="a", name="b")
    t = steps.target_for(m, tmp_path, name="hibench-demo-itest")
    assert t.prefix == tmp_path / "base" / "envs" / "hibench-demo-itest"
    with pytest.raises(mf.InstallError, match="one suite at a time"):
        ins.install([m, m], tmp_path, prefix="p")


# --------------------------------------------------------------------------- cli


def test_cli_errors_are_one_line(capsys):
    """Bad arguments exit 2 (as hirobot setup); a failed step exits 1."""
    assert main(["install", "reach"]) == 2
    assert "no install manifest for suite 'reach'" in capsys.readouterr().err
    assert main(["install"]) == 2
    assert "at least one suite" in capsys.readouterr().err
    assert main(["fetch", "reach"]) == 2


def test_cli_dry_run_libero(tmp_path, capsys, monkeypatch):
    monkeypatch.setenv("CONDA_EXE", "/bin/true")
    code = main(["install", "libero", "--home", str(tmp_path), "--dry-run",
                 "--hibench", "-e /x"])
    assert code == 0
    err = capsys.readouterr().err
    assert "8f1084e3132a" in err or "Lifelong-Robot-Learning" in err
    assert "torch==2.1.0" in err
    assert not any(tmp_path.iterdir())


def test_cli_status_lists_shipped(tmp_path, capsys):
    assert main(["status", "--home", str(tmp_path)]) == 1
    out = capsys.readouterr().out
    for suite in ("metaworld", "libero", "robocasa365"):
        assert f"{suite}  (Python" in out


# --------------------------------------------------------------------------- libero


def test_libero_config_fallback(tmp_path, monkeypatch):
    from hibench.benchmarks.libero.driver import libero_config_path

    monkeypatch.delenv("LIBERO_CONFIG_PATH", raising=False)
    monkeypatch.setenv("HIBENCH_HOME", str(tmp_path))
    assert libero_config_path() is None
    cfg = tmp_path / "config" / "libero"
    cfg.mkdir(parents=True)
    (cfg / "config.yaml").write_text("benchmark_root: x\n")
    assert libero_config_path() == str(cfg)
    monkeypatch.setenv("LIBERO_CONFIG_PATH", "/user/choice")
    assert libero_config_path() is None
    assert os.environ["LIBERO_CONFIG_PATH"] == "/user/choice"
