"""The agent track (``--track agent``): same tasks, seeds and judge; 3x the step budget."""

import json

import pytest

from hibench import describe as ds
from hibench import make_benchmark, run_benchmark
from hibench.cli import main
from hibench.episodes import check_resumable
from hibench.policy import IdlePolicy
from hibench.runner import AGENT_STEP_FACTOR, TRACKS, run_spec, step_budget
from hibench.types import SelfReport, SuiteResult


def test_agent_track_triples_the_budget_and_keeps_the_protocol():
    bench = make_benchmark("reach", trials=2, max_steps=4)
    std = run_benchmark(bench, IdlePolicy(), task_ids=[0])
    agent = run_benchmark(bench, IdlePolicy(), task_ids=[0], track="agent")
    assert AGENT_STEP_FACTOR == 3 and TRACKS == {"standard": 1, "agent": 3}
    assert [e.steps for e in std.episodes] == [4, 4]
    assert [e.steps for e in agent.episodes] == [12, 12]
    assert [e.seed for e in agent.episodes] == [e.seed for e in std.episodes]
    assert all(e.ended == "max_steps" for e in agent.episodes)
    # --max-steps overrides the budget on either track
    fixed = run_benchmark(bench, IdlePolicy(), task_ids=[0], track="agent", max_steps=5)
    assert [e.steps for e in fixed.episodes] == [5, 5]
    assert step_budget(bench, bench.task(0), track="agent") == 12
    with pytest.raises(ValueError, match="unknown track"):
        run_benchmark(bench, IdlePolicy(), track="vla")


def test_ceil_of_factor_times_budget():
    bench = make_benchmark("libero", suite="libero_goal")
    assert step_budget(bench, bench.task(8)) == 300
    assert step_budget(bench, bench.task(8), track="agent") == 900


def test_standard_spec_is_unchanged_and_agent_spec_records_the_track():
    bench = make_benchmark("reach", trials=1, max_steps=2)
    std = run_spec(bench, IdlePolicy())
    assert "track" not in std and "step_factor" not in std
    agent = run_spec(bench, IdlePolicy(), track="agent")
    assert agent == {**std, "track": "agent", "step_factor": 3}
    a = run_benchmark(bench, IdlePolicy(), task_ids=[0])
    b = run_benchmark(bench, IdlePolicy(), task_ids=[1], track="agent")
    assert a.track == "standard" and b.track == "agent"
    assert a.to_dict()["track"] == "standard" and b.to_dict()["track"] == "agent"
    with pytest.raises(ValueError, match=r"spec differs in \['step_factor', 'track'\]"):
        SuiteResult.merge([a, b])
    c = run_benchmark(bench, IdlePolicy(), task_ids=[1], track="agent")
    merged = SuiteResult.merge([b.__class__.from_dict(json.loads(json.dumps(b.to_dict()))),
                                run_benchmark(bench, IdlePolicy(), task_ids=[0], track="agent")])
    assert merged.track == "agent" and c.track == "agent"
    # resume across tracks is refused
    with pytest.raises(ValueError, match="track"):
        check_resumable({"spec": a.meta["spec"]}, b.meta, "x.jsonl")


def test_cli_agent_track_run_report_and_resume(tmp_path, capsys):
    out = tmp_path / "a.json"
    args = ["run", "reach", "--policy", "idle", "--tasks", "0", "-o", "trials=1",
            "-o", "max_steps=2", "--out", str(out)]
    assert main([*args, "--track", "agent"]) == 0
    printed = capsys.readouterr().out
    assert "[agent track, 3x step budget; not comparable to standard runs]" in printed
    data = json.loads(out.read_text())
    assert data["track"] == "agent" and data["meta"]["spec"]["track"] == "agent"
    assert data["per_episode"][0]["steps"] == 6
    task = data["per_task"][0]
    assert (task["steps_mean"], task["steps_max"]) == (6, 6) and task["wall_s_mean"] >= 0
    with pytest.raises(SystemExit, match="spec differs in"):
        main([*args, "--resume"])  # a standard run cannot resume an agent log


def test_effort_numbers_round_trip_and_self_metrics_carry_agent_actions():
    class Counting(IdlePolicy):
        def rollout(self, robot, episode):
            super().rollout(robot, episode)
            return SelfReport(metrics={"agent_actions": 7})

    bench = make_benchmark("reach", trials=2, max_steps=3)
    r = run_benchmark(bench, Counting(), task_ids=[0], track="agent")
    assert [e.self_metrics for e in r.episodes] == [{"agent_actions": 7}] * 2
    d = r.to_dict()
    assert d["per_task"][0]["steps_max"] == 9
    assert SuiteResult.from_dict(json.loads(json.dumps(d))).to_dict() == d
    empty = SuiteResult("x", meta={})
    assert empty.track == "standard"


def test_describe_tracks(capsys):
    e = ds.describe("libero", {"suite": "libero_goal"}, ready=False)
    assert e["tracks"] == {"standard": {"step_factor": 1}, "agent": {"step_factor": 3}}
    assert e["tasks"][8]["max_steps"] == 300 and "track" not in e
    assert "--track" not in e["one_episode"]
    a = ds.describe("libero", {"suite": "libero_goal"}, ready=False, track="agent")
    assert a["tasks"][8]["max_steps"] == 900 and a["track"] == "agent"
    assert a["one_episode"][-2:] == ["--track", "agent"]
    assert main(["describe", "libero", "-o", "suite=libero_goal", "--track", "agent",
                 "--no-check", "--json"]) == 0
    data = json.loads(capsys.readouterr().out)
    assert data["schema"] == 1 and data["suites"][0]["tasks"][8]["max_steps"] == 900
    assert main(["describe", "libero", "--track", "agent", "--no-check"]) == 0
    assert "track agent: step budgets x3" in capsys.readouterr().out


def test_each_record_and_task_carries_the_budget_it_ran_under(tmp_path):
    bench = make_benchmark("reach", trials=2, max_steps=4)
    std = run_benchmark(bench, IdlePolicy(), task_ids=[0])
    agent = run_benchmark(bench, IdlePolicy(), task_ids=[0], track="agent")
    fixed = run_benchmark(bench, IdlePolicy(), task_ids=[0], track="agent", max_steps=5)
    assert [e.max_steps for e in std.episodes] == [4, 4]
    assert [e.max_steps for e in agent.episodes] == [12, 12]
    assert [e.max_steps for e in fixed.episodes] == [5, 5]
    data = agent.to_dict()
    assert data["per_task"][0]["max_steps"] == 12
    assert [e["max_steps"] for e in data["per_episode"]] == [12, 12]
    assert SuiteResult.from_dict(json.loads(json.dumps(data))).tasks[0].max_steps == 12
    # a result written before records carried the budget still loads, with None
    for e in data["per_episode"]:
        del e["max_steps"]
    old = SuiteResult.from_dict(data)
    assert [e.max_steps for e in old.episodes] == [None, None]
    assert old.to_dict()["per_task"][0]["max_steps"] is None
    # the episodes.jsonl stream carries it too
    out = tmp_path / "r.json"
    assert main(["run", "reach", "-o", "trials=1", "-o", "max_steps=3", "--policy", "idle",
                 "--track", "agent", "--out", str(out)]) == 0
    rows = [json.loads(line) for line in (tmp_path / "r.episodes.jsonl").read_text().splitlines()]
    assert len(rows) > 1 and all(r["max_steps"] == 9 for r in rows[1:])
