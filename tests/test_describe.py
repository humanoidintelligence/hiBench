"""``hibench describe`` and ``hibench run --first-trial``: no simulator needed."""

import json

import pytest

from hibench import describe as ds
from hibench import make_benchmark, run_benchmark
from hibench.cli import main
from hibench.policy import IdlePolicy
from hibench.setup import manifest as mf


def _describe_json(capsys, *argv):
    assert main(["describe", *argv, "--json", "--no-check"]) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["tool"] == "hibench describe" and out["schema"] == ds.SCHEMA
    return out["suites"]


def test_describe_libero_robot_tasks_and_variant(capsys):
    (e,) = _describe_json(capsys, "libero")
    assert e["suite"] == "libero" and e["simulator"] == "robosuite"
    r = e["robot"]
    assert (r["name"], r["kind"], r["dofs"]) == ("libero-panda", "arm", 7)
    assert r["end_effectors"] == [{"name": "eef", "gripper": True}]
    assert [c["name"] for c in r["cameras"]] == ["agentview", "wrist"]
    assert r["action_modes"] == ["cartesian_delta", "cartesian"]
    assert e["variants"] == {"option": "suite", "values": list(ds.VARIANTS["libero"][1]),
                             "default": "libero_spatial", "current": "libero_spatial",
                             "changes_tasks": True,
                             "robots": {v: r for v in ds.VARIANTS["libero"][1]}}
    assert len(e["tasks"]) == 10 and e["tasks"][0]["id"] == 0
    assert e["trials"] == 50 and e["tasks"][0]["trials"] == 50 and e["tasks"][0]["max_steps"] == 220
    assert e["one_episode"] == ["--tasks", "{task}", "--trials", "1", "--first-trial", "{trial}"]
    assert e["ready"] is None  # --no-check

    (e90,) = _describe_json(capsys, "libero", "-o", "suite=libero_90")
    assert len(e90["tasks"]) == 90 and e90["variants"]["current"] == "libero_90"
    assert e90["options"] == {"suite": "libero_90"}


def test_describe_robodojo_and_locomanilab(capsys):
    (rd,) = _describe_json(capsys, "robodojo")
    r = rd["robot"]
    assert (r["kind"], r["dofs"], r["action_modes"]) == ("arm", 12, ["position"])
    assert [x["name"] for x in r["end_effectors"]] == ["left", "right"]
    assert rd["trials"] == 25 and {t["trials"] for t in rd["tasks"]} == {25, 50}
    assert len(rd["tasks"]) == 54 and rd["variants"] is None and rd["simulator"] == "isaacsim"

    (lm,) = _describe_json(capsys, "locomanilab")
    r = lm["robot"]
    assert (r["kind"], r["dofs"], r["end_effectors"]) == ("humanoid", 43, [])
    assert r["action_modes"] == ["motion_latent"] and r["floating_base"] is True
    assert lm["variants"]["option"] == "wbc" and not lm["variants"]["changes_tasks"]
    robots = lm["variants"]["robots"]
    assert set(robots) == {"sonic", "heft", "amo"} and robots["sonic"] == r
    assert robots["amo"]["action_modes"] == ["base_velocity", "position"]
    (amo,) = _describe_json(capsys, "locomanilab", "-o", "wbc=amo")
    assert amo["robot"]["action_modes"] == ["base_velocity", "position"]
    assert amo["variants"]["robots"] == robots
    assert len(amo["tasks"]) == len(lm["tasks"]) == 234


def test_describe_all_and_bad_arguments(capsys):
    entries = _describe_json(capsys, "--all")
    names = [e["suite"] for e in entries]
    assert {"libero", "robodojo", "locomanilab", "reach"} <= set(names)
    assert all("tasks" in e or "error" in e for e in entries)
    with pytest.raises(SystemExit, match="name one benchmark or give --all"):
        main(["describe", "--json"])
    with pytest.raises(SystemExit, match="needs one benchmark"):
        main(["describe", "--all", "-o", "suite=x"])
    with pytest.raises(SystemExit, match="unknown LIBERO suite"):
        main(["describe", "libero", "-o", "suite=nope", "--json"])


def test_tasks_text_output_unchanged(capsys):
    assert main(["tasks", "libero"]) == 0
    first = capsys.readouterr().out.splitlines()[0]
    assert first.startswith("   0  pick_up_the_black_bowl_between_the_plate_and_the_ramekin")
    assert "trials=50  max_steps=220" in first


def test_readiness_without_manifest_is_unknown():
    r = ds.readiness("reach")
    assert r["ok"] is None and r["env"] is None and r["python"] is None
    assert "no install manifest" in r["reason"]


def test_readiness_reports_named_env(tmp_path, monkeypatch):
    """The env is found the way ``setup`` / ``status`` find it: a conda env hibench-<suite>."""
    envs = tmp_path / "envs"
    py = envs / "hibench-locomanilab" / "bin" / "python"
    py.parent.mkdir(parents=True)
    py.write_text("")
    from hibench.setup import steps

    monkeypatch.setattr(steps, "named_env_dirs", lambda: [envs])
    monkeypatch.setenv("HIBENCH_HOME", str(tmp_path / "home"))
    calls = []

    def fake_setup(ms, home, **kw):
        calls.append((ms[0].suite, kw["mode"]))
        return {"targets": [{"ready": False, "path": str(py.parent.parent),
                             "python": str(py), "activate": "conda activate hibench-locomanilab",
                             "items": [{"kind": "data", "name": "locomanilab-root",
                                        "required": True, "status": "missing",
                                        "how": "export LOCOMANILAB_ROOT=..."}]}]}

    from hibench.setup import suite as su

    monkeypatch.setattr(su, "setup", fake_setup)
    r = ds.readiness("locomanilab")
    assert calls == [("locomanilab", "check")]
    assert r["ok"] is False and r["env"] == "hibench-locomanilab"
    assert r["python"] == str(py) and r["missing"] == ["locomanilab-root"]
    assert r["reason"] == "locomanilab-root: export LOCOMANILAB_ROOT=..."


def test_locomanilab_manifest_is_check_only():
    m = {m.suite: m for m in mf.all_manifests()}["locomanilab"]
    assert not m.auto and m.docs == "docs/benchmarks/locomanilab.md#environment"
    assert [s.name for s in m.manual] == ["locomanilab-root"]


# ------------------------------------------------------------------ --first-trial


def test_first_trial_runs_that_trial_with_its_seed():
    bench = make_benchmark("reach", trials=10, max_steps=2)
    result = run_benchmark(bench, IdlePolicy(), task_ids=[1], trials=1, first_trial=7)
    (rec,) = result.episodes
    assert (rec.task_id, rec.trial, rec.seed) == (1, 7, bench.episode_seed(bench.task(1), 7))
    assert result.meta["first_trial"] == 7 and result.tasks[0].episodes == 1
    full = run_benchmark(bench, IdlePolicy(), task_ids=[1], trials=8)
    assert "first_trial" not in full.meta
    assert full.episodes[7].seed == rec.seed
    with pytest.raises(ValueError, match="first_trial"):
        run_benchmark(bench, IdlePolicy(), first_trial=-1)


def test_cli_first_trial(tmp_path, capsys):
    out = tmp_path / "one.json"
    assert main(["run", "reach", "--policy", "idle", "--tasks", "2", "--trials", "1",
                 "--first-trial", "4", "-o", "max_steps=2", "--out", str(out)]) == 0
    assert "task 2 trial 4 seed=4" in capsys.readouterr().out
    data = json.loads(out.read_text())
    assert [(e["task_id"], e["trial"]) for e in data["per_episode"]] == [(2, 4)]
    with pytest.raises(SystemExit, match="--first-trial must be 0 or more"):
        main(["run", "reach", "--policy", "idle", "--first-trial", "-1"])
