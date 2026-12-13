"""``--policy path/to/file.py:Class`` and ``pkg.module:Class``: loading and run identity."""

import json
import shutil
import sys

import pytest

from hibench import IdlePolicy, SuiteResult, make_benchmark, run_benchmark
from hibench.cli import main
from hibench.registry import available_policies, get_policy, make_policy, register_policy
from hibench.runner import run_meta, run_spec

GLUE = '''
from hibench.policy import IdlePolicy


class GluePolicy(IdlePolicy):
    name = "glue"


class Unnamed(IdlePolicy):
    name = ""


class Outer:
    class Inner(IdlePolicy):
        name = "inner"


NOT_A_POLICY = 3


class Plain:
    pass
'''


@pytest.fixture
def glue(tmp_path):
    path = tmp_path / "a" / "glue_policy.py"
    path.parent.mkdir()
    path.write_text(GLUE)
    return path


def test_load_by_file(glue):
    cls = get_policy(f"{glue}:GluePolicy")
    assert issubclass(cls, IdlePolicy) and cls.name == "glue"
    assert get_policy(f"{glue}:GluePolicy") is cls  # loaded once
    assert cls.__module__.startswith("_hibench_policy_")
    assert "glue_policy" not in sys.modules  # never under the file's own name
    assert get_policy(f"{glue}:Outer.Inner").name == "inner"
    with pytest.raises(KeyError):
        get_policy("glue")  # loading by path registers nothing


def test_load_by_module():
    assert get_policy("hibench.policy:IdlePolicy") is IdlePolicy
    policy = make_policy("hibench.policy:IdlePolicy", checkpoint="x")
    assert policy.source == "hibench.policy:IdlePolicy"
    assert run_spec(make_benchmark("reach"), policy)["policy"] == "idle"


def test_load_errors(glue, tmp_path):
    with pytest.raises(FileNotFoundError, match="not found"):
        get_policy(f"{tmp_path}/missing.py:GluePolicy")
    with pytest.raises(AttributeError, match="NoSuch"):
        get_policy(f"{glue}:NoSuch")
    with pytest.raises(TypeError, match="not a subclass"):
        get_policy(f"{glue}:NOT_A_POLICY")
    with pytest.raises(TypeError, match="not a subclass"):
        get_policy(f"{glue}:Plain")
    with pytest.raises(ModuleNotFoundError):
        get_policy("no_such_pkg.mod:Cls")
    with pytest.raises(ValueError, match="expected"):
        get_policy(f"{glue}:")


def test_unknown_name_hints_at_paths():
    with pytest.raises(KeyError, match="file.py:ClassName"):
        get_policy("no_such_policy")
    for name, glue in [("hivla", "hibench_policy.py:HiVlaPolicy"),
                       ("hiagent", "hibench_policy.py:HiAgentPolicy")]:
        if name in available_policies():
            continue  # the method's entry point is still installed here
        with pytest.raises(KeyError, match=f"benchmark/{glue}"):
            get_policy(name)


@pytest.mark.parametrize("pkg, client", [("hivla", r"hivla\[client\]"),
                                          ("hiagent", r"hiagent with hirobot\[mcp\]")])
def test_missing_method_client_hint(tmp_path, monkeypatch, pkg, client):
    monkeypatch.setitem(sys.modules, pkg, None)  # import fails as if not installed
    path = tmp_path / "hibench_policy.py"
    path.write_text(f"import {pkg}.client\n")
    with pytest.raises(ModuleNotFoundError, match=f"install {client}") as info:
        get_policy(f"{path}:P")
    assert info.value.name.split(".")[0] == pkg
    other = tmp_path / "other.py"
    other.write_text("import no_such_pkg_xyz\n")
    with pytest.raises(ModuleNotFoundError) as info:
        get_policy(f"{other}:P")
    assert "install" not in str(info.value)  # other missing modules pass through unchanged
    assert not [m for m in sys.modules if m.startswith("_hibench_policy_")
                and getattr(sys.modules[m], "__file__", "") in (str(path), str(other))]


def test_identity_uses_name_or_class_name_never_path(glue):
    bench = make_benchmark("reach")
    named = make_policy(f"{glue}:GluePolicy", checkpoint="c")
    unnamed = make_policy(f"{glue}:Unnamed")
    assert run_spec(bench, named)["policy"] == "glue"
    assert run_spec(bench, unnamed)["policy"] == "Unnamed"
    meta = run_meta(bench, named)
    assert meta["policy_source"] == f"{glue}:GluePolicy"
    assert "policy_source" not in meta["spec"] and str(glue) not in json.dumps(meta["spec"])
    assert "policy_source" not in run_meta(bench, make_policy("idle"))


def test_registered_and_path_loaded_class_share_a_spec(glue):
    cls = get_policy(f"{glue}:GluePolicy")
    sub = type("RegisteredGlue", (cls,), {})
    register_policy("glue_registered_for_test")(sub)
    sub_path = type("PathGlue", (cls,), {"name": "glue_registered_for_test"})
    bench = make_benchmark("reach")
    by_name = make_policy("glue_registered_for_test", checkpoint="c")
    by_path = sub_path(checkpoint="c")
    assert run_spec(bench, by_name) == run_spec(bench, by_path)
    # the built-in idle by name and by module path is the same run
    assert run_spec(bench, make_policy("idle")) == run_spec(
        bench, make_policy("hibench.policy:IdlePolicy"))


def test_same_file_in_two_checkouts_merges(glue, tmp_path):
    other = tmp_path / "b" / "glue_policy.py"
    other.parent.mkdir()
    shutil.copy(glue, other)
    bench = make_benchmark("reach", trials=1, max_steps=3)
    a = make_policy(f"{glue}:GluePolicy")
    b = make_policy(f"{other}:GluePolicy")
    assert type(a) is not type(b)  # two files, two modules
    ra = run_benchmark(bench, a, task_ids=[0])
    rb = run_benchmark(bench, b, task_ids=[1])
    merged = SuiteResult.merge([ra, rb])
    assert merged.meta["policy_sources"] == [f"{glue}:GluePolicy", f"{other}:GluePolicy"]
    assert "policy_source" not in merged.meta


def test_cli_run_and_resume_by_path(glue, tmp_path, capsys):
    other = tmp_path / "b" / "glue_policy.py"
    other.parent.mkdir()
    shutil.copy(glue, other)
    out = tmp_path / "w.json"
    args = ["run", "reach", "-o", "trials=2", "-o", "max_steps=3", "--tasks", "0-1",
            "--out", str(out)]
    assert main([*args, "--policy", f"{glue}:GluePolicy"]) == 0
    summary = json.loads(out.read_text())
    log = tmp_path / "w.episodes.jsonl"
    header = json.loads(log.read_text().splitlines()[0])["header"]
    assert header["spec"]["policy"] == "glue"
    assert header["policy_source"] == f"{glue}:GluePolicy"
    assert summary["episodes"] == 4

    lines = log.read_text().splitlines()
    log.write_text("\n".join(lines[:3]) + "\n")
    capsys.readouterr()
    # resumed from another checkout of the same file
    assert main([*args, "--policy", f"{other}:GluePolicy", "--resume"]) == 0
    assert "2 episodes already done" in capsys.readouterr().out


def test_cli_unknown_policy_hint():
    with pytest.raises(SystemExit, match="path/to/file.py:ClassName"):
        main(["run", "reach", "--policy", "no_such_policy"])
