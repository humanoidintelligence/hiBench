import json
import threading

import numpy as np
import pytest
from hirobot import Action, ControlMode, RobotFaultError

from hibench import (
    Benchmark,
    EpisodeOver,
    Evaluator,
    IdlePolicy,
    Policy,
    ProtocolError,
    SelfReport,
    SuiteResult,
    Task,
    available_benchmarks,
    available_policies,
    make_benchmark,
    parse_task_ids,
    register_benchmark,
    register_policy,
    run_benchmark,
    run_spec,
)
from hibench.benchmarks.reach import ReachRobot
from hibench.cli import main
from hibench.stats import consistent_with, stratified_interval, wilson_interval
from hibench.types import Episode


def goal_act(obs, episode):
    return Action(mode=ControlMode.POSITION, joint_target=obs.extra["goal"])


def GoalPolicy():
    return Policy(act=goal_act)


def episode(seed=0, max_steps=None, max_wall_s=None):
    return Episode("reach", Task(0, "t"), 0, seed, max_steps, max_wall_s)


# ------------------------------------------------------------------ registry


def test_builtins_registered():
    assert "reach" in available_benchmarks()
    assert "idle" in available_policies()
    bench = make_benchmark("reach", trials=2)
    assert [t.task_id for t in bench.tasks()] == [0, 1, 2]
    assert all(t.trials == 2 for t in bench.tasks())


def test_register_rejects_duplicates_and_wrong_types():
    with pytest.raises(ValueError):
        register_benchmark("reach")(type("Other", (Benchmark,), {}))
    with pytest.raises(TypeError):
        register_benchmark("not_a_bench")(object)
    with pytest.raises(TypeError):
        register_policy("not_a_policy")(Benchmark)
    with pytest.raises(KeyError):
        make_benchmark("no_such_benchmark")


def test_core_imports_no_policy_or_model_client():
    import subprocess
    import sys

    code = ("import sys, hibench; bad = [m for m in sys.modules if m.split('.')[0] in "
            "('hiagent', 'hivla', 'httpx', 'websockets', 'msgpack', 'torch')]; print(bad)")
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert out.stdout.strip() == "[]"


# ------------------------------------------------------------------- runner


def test_goal_policy_solves_reach():
    result = run_benchmark(make_benchmark("reach", trials=3), GoalPolicy())
    assert result.num_episodes == 9
    assert result.success_rate == 1.0
    assert all(e.ended == "success" for e in result.episodes)
    assert [e.seed for e in result.episodes[:3]] == [0, 1, 2]
    assert result.meta["spec"]["policy"] == "Policy"  # no name: the class name


def test_idle_policy_fails_at_budget():
    bench = make_benchmark("reach", trials=2, max_steps=7)
    result = run_benchmark(bench, IdlePolicy(), task_ids=[1])
    assert [t.task_id for t in result.tasks] == [1]
    assert result.success_rate == 0.0
    assert all(e.steps == 7 and e.ended == "max_steps" for e in result.episodes)
    assert result.meta["spec"]["policy"] == "idle"


def test_policy_without_act_says_what_to_override():
    with pytest.raises(NotImplementedError, match="pass act=, override Policy.act"):
        run_benchmark(make_benchmark("reach", trials=1), Policy(), task_ids=[0])


def test_one_scene_per_task_and_disconnect_on_policy_thread():
    """The policy connects/disconnects every episode; the env is built and closed once."""
    events = []

    class Counting(ReachRobot):
        def connect(self):
            events.append(("connect", threading.get_ident()))

        def disconnect(self):
            events.append(("disconnect", threading.get_ident()))

    class Bench(Benchmark):
        def tasks(self):
            return [Task(0, "t", trials=3, max_steps=5)]

        def make_robot(self, task):
            return Counting([0.0, 0.0, 0.0], "")

    policy_threads = []

    class Threaded(Policy):
        def rollout(self, robot, ep):
            t = threading.Thread(target=Policy(act=goal_act).rollout, args=(robot, ep))
            t.start()
            t.join()
            policy_threads.append(t.ident)

    run_benchmark(Bench(), Threaded())
    assert [e for e, _ in events] == ["connect", "disconnect"]
    assert events[0][1] == policy_threads[0]
    assert events[1][1] == policy_threads[-1]


def test_robot_closed_when_policy_raises():
    closed = []

    class Bench(Benchmark):
        def tasks(self):
            return [Task(0, "t", trials=2, max_steps=5)]

        def make_robot(self, task):
            robot = ReachRobot([0.0, 0.0, 0.0], "")
            robot.disconnect = lambda: closed.append(True)
            return robot

    class Boom(Policy):
        def rollout(self, robot, ep):
            robot.connect()
            raise RuntimeError("server down")

    with pytest.raises(RuntimeError):
        run_benchmark(Bench(), Boom())
    assert closed == [True]

    result = run_benchmark(Bench(), Boom(), continue_on_error=True)
    assert [e.ended for e in result.episodes] == ["error", "error"]
    assert result.episodes[0].error == "RuntimeError: server down"
    assert result.success_rate == 0.0


def test_self_report_recorded_not_scored():
    class Liar(Policy):
        def rollout(self, robot, ep):
            return SelfReport(success=True, summary="did it")

    result = run_benchmark(make_benchmark("reach", trials=1), Liar(), task_ids=[0])
    ep = result.episodes[0]
    assert ep.success is False and ep.self_success is True and ep.self_summary == "did it"
    assert ep.ended == "policy_returned"
    assert ep.self_metrics == {}


def test_self_metrics_recorded_and_round_trip(tmp_path):
    from hibench.episodes import EpisodeLog, read_episodes

    usage = {"llm_calls": 3, "input_tokens": 1200, "latency_s": [0.5, 1.25],
             "tools": {"get_observation": 2, "send_actions": 1}, "cost": None}

    class Agent(Policy):
        def rollout(self, robot, ep):
            return SelfReport(success=True, summary="ok", metrics=usage)

    bench = make_benchmark("reach", trials=1)
    result = run_benchmark(bench, Agent(), task_ids=[0])
    (ep,) = result.episodes
    assert ep.self_metrics == usage
    assert ep.success is False  # claimed usage changes nothing about the verdict
    assert result.metrics == {}  # nor the benchmark's own metrics

    again = SuiteResult.from_dict(json.loads(json.dumps(result.to_dict())))
    assert again.episodes[0].self_metrics == usage

    path = str(tmp_path / "run.episodes.jsonl")
    with EpisodeLog(path, result.meta) as log:
        log(None, ep)
    _, logged = read_episodes(path)
    assert logged[0].self_metrics == usage


def test_self_metrics_that_are_not_json_still_write(caplog):
    class Odd(Policy):
        def rollout(self, robot, ep):
            return SelfReport(metrics={"t": (1, 2), "obj": object(), "nan": float("nan"),
                                       "ok": 1.5})

    with caplog.at_level("WARNING", logger="hibench.runner"):
        result = run_benchmark(make_benchmark("reach", trials=1), Odd(), task_ids=[0])
    m = result.episodes[0].self_metrics
    assert m["t"] == [1, 2] and m["ok"] == 1.5 and m["nan"] == "nan"
    assert m["obj"].startswith("<object object")
    assert "not plain JSON" in caplog.text
    json.dumps(result.to_dict(), allow_nan=False)


def test_results_without_self_metrics_still_load():
    bench = make_benchmark("reach", trials=1)
    data = run_benchmark(bench, IdlePolicy(), task_ids=[0]).to_dict()
    for e in data["per_episode"]:
        del e["self_metrics"]  # a result written before the field existed
    loaded = SuiteResult.from_dict(data)
    assert loaded.episodes[0].self_metrics == {}


def test_real_robot_suite_uses_policy_robot_and_judge():
    robot = ReachRobot([0.0, 0.0, 0.0], "")
    calls = []
    robot.connect = lambda: calls.append("connect")
    robot.disconnect = lambda: calls.append("disconnect")

    class Real(Benchmark):
        provides_robot = False

        def tasks(self):
            return [Task(0, "wave", trials=2, max_steps=3)]

        def judge(self, robot, task, ended):
            return ended == "max_steps"  # stands in for an operator's answer

    class Own(IdlePolicy):
        def robot(self):
            return robot

    result = run_benchmark(Real(), Own())
    assert result.success_rate == 1.0
    # The policy's own robot: every connect / disconnect reaches it, none are added.
    assert calls == ["connect", "disconnect", "connect", "disconnect"]


def test_merge_split_workers():
    bench = make_benchmark("reach", trials=2)
    a = run_benchmark(bench, GoalPolicy(), task_ids=[0, 1])
    b = run_benchmark(bench, GoalPolicy(), task_ids=[2])
    merged = SuiteResult.merge([a, b])
    assert merged.num_episodes == 6
    assert merged.successes == 6
    assert [t.task_id for t in merged.tasks] == [0, 1, 2]
    assert merged.meta["workers"] == 2
    assert merged.meta["task_ids"] == [0, 1, 2]
    assert merged.meta["spec"] == a.meta["spec"]
    round_trip = SuiteResult.from_dict(json.loads(json.dumps(merged.to_dict())))
    assert round_trip.to_dict() == merged.to_dict()
    with pytest.raises(ValueError):
        SuiteResult.merge([a, a])


def test_result_meta_identifies_the_run():
    bench = make_benchmark("reach", trials=1)
    result = run_benchmark(bench, IdlePolicy(ckpt="a.pt"), task_ids=[1], max_steps=4)
    meta = result.meta
    assert meta["schema_version"] == 1
    assert meta["spec"] == {
        "benchmark": "reach", "benchmark_version": 1, "options": {"trials": 1},
        "policy": "idle", "policy_options": {"ckpt": "a.pt"}, "trials": None, "max_steps": 4,
    }
    assert meta["task_ids"] == [1]
    assert set(meta["versions"]) == {"hibench", "hirobot", "python", "git"}
    assert meta["host"] and meta["started"] <= meta["finished"]
    assert run_spec(bench, IdlePolicy(ckpt="a.pt"), max_steps=4) == meta["spec"]


def test_git_hash_never_fails(tmp_path, monkeypatch):
    from hibench import runner

    assert runner._git_hash(str(tmp_path)) is None  # not a checkout
    monkeypatch.setenv("PATH", str(tmp_path))  # no git binary at all
    assert runner._git_hash(str(tmp_path)) is None


def test_merge_refuses_different_runs():
    bench = make_benchmark("reach", trials=1)
    a = run_benchmark(bench, IdlePolicy(ckpt="a.pt"), task_ids=[0])
    b = run_benchmark(bench, IdlePolicy(ckpt="b.pt"), task_ids=[1])
    with pytest.raises(ValueError, match=r"policy_options"):
        SuiteResult.merge([a, b])

    class V2(type(bench)):
        version = 2

    c = run_benchmark(V2(trials=1, max_steps=5), IdlePolicy(ckpt="a.pt"), task_ids=[1])
    with pytest.raises(ValueError, match=r"\['benchmark_version', 'options'\]"):
        SuiteResult.merge([a, c])

    old = SuiteResult.from_dict({**a.to_dict(), "meta": {"policy": "idle"}})
    assert old.meta == {"policy": "idle"}  # an old file still loads
    with pytest.raises(ValueError, match="no run spec"):
        SuiteResult.merge([a, old])


def test_episode_log_and_resume_skip_done_episodes(tmp_path):
    from hibench.episodes import EpisodeLog, read_episodes

    built, events = [], []

    class Counting(ReachRobot):
        def connect(self):
            events.append("connect")

        def disconnect(self):
            events.append("disconnect")

    class Bench(Benchmark):
        name = "counting"

        def tasks(self):
            return [Task(i, f"t{i}", trials=3, max_steps=5) for i in range(2)]

        def make_robot(self, task):
            built.append(task.task_id)
            return Counting([0.0, 0.0, 0.0], "")

    path = str(tmp_path / "run.episodes.jsonl")
    full = run_benchmark(Bench(), GoalPolicy())
    meta = full.meta
    # A crashed run: task 0 complete, task 1 with trials 0 and 1, then a half-written line.
    with EpisodeLog(path, meta) as log:
        for rec in full.episodes[:5]:
            log(None, rec)
    with open(path, "a") as f:
        f.write('{"task_id": 1, "tri')
    header, done = read_episodes(path)
    assert header["spec"] == meta["spec"]
    assert [(r.task_id, r.trial) for r in done] == [(0, 0), (0, 1), (0, 2), (1, 0), (1, 1)]

    built.clear()
    events.clear()
    with EpisodeLog(path, meta) as log:
        resumed = run_benchmark(Bench(), GoalPolicy(), done=done, on_episode=log)
    assert built == [1]  # task 0 is not built at all
    assert events == ["connect", "disconnect"]  # trial 2 of task 1 was the last to run
    assert [(e.task_id, e.trial) for e in resumed.episodes] == [(t, i) for t in (0, 1)
                                                               for i in range(3)]
    assert [t.episodes for t in resumed.tasks] == [3, 3] and resumed.success_rate == 1.0
    _, logged = read_episodes(path)  # the partial line was cut, the new one appended
    assert len(logged) == 6 and logged[-1].trial == 2


def test_cli_episodes_and_resume(tmp_path, capsys):
    out = tmp_path / "w.json"
    args = ["run", "reach", "--policy", "idle", "-o", "trials=2", "-o", "max_steps=3",
            "--tasks", "0-1", "--out", str(out)]
    assert main(args) == 0
    log = tmp_path / "w.episodes.jsonl"
    lines = log.read_text().splitlines()
    assert "header" in json.loads(lines[0]) and len(lines) == 5
    with pytest.raises(SystemExit, match="--resume"):
        main(args)  # never appends to or clobbers a log without being asked

    log.write_text("\n".join(lines[:3]) + "\n")  # crashed after two episodes
    capsys.readouterr()
    assert main([*args, "--resume"]) == 0
    printed = capsys.readouterr().out
    assert "2 episodes already done" in printed and printed.count("task 1 trial") == 2
    assert json.loads(out.read_text())["episodes"] == 4
    assert len(log.read_text().splitlines()) == 5

    with pytest.raises(SystemExit, match=r"spec differs in \['options'\]"):
        main([*args[:-2], "-o", "max_steps=4", "--out", str(out), "--resume"])


def test_episode_metrics_and_sim_time():
    class Measured(type(make_benchmark("reach"))):
        def metrics(self):
            return {"final_error": False}

        def episode_metrics(self, robot, task, ended):
            return {"final_error": -robot.reward}

    bench = Measured(trials=2, max_steps=6)
    a = run_benchmark(bench, IdlePolicy(), task_ids=[1])
    b = run_benchmark(bench, IdlePolicy(), task_ids=[2])
    for e in a.episodes + b.episodes:
        assert e.metrics["final_error"] > 0.05 and e.sim_s == pytest.approx(0.6)  # 6 steps, 10 Hz
    solved = run_benchmark(bench, GoalPolicy(), task_ids=[2]).episodes
    assert all(e.steps < 6 and e.sim_s == pytest.approx(e.steps / 10) for e in solved)
    task = a.tasks[0]
    assert task.metrics["final_error"] == pytest.approx(
        np.mean([e.metrics["final_error"] for e in a.episodes]))
    merged = SuiteResult.merge([a, b])
    every = [e.metrics["final_error"] for e in a.episodes + b.episodes]
    assert merged.metrics["final_error"] == pytest.approx(np.mean(every))
    assert merged.tasks[1].metrics == b.tasks[0].metrics
    loaded = SuiteResult.from_dict(json.loads(json.dumps(merged.to_dict())))
    assert loaded.to_dict() == merged.to_dict()

    class Undeclared(Measured):
        def metrics(self):
            return {}

    with pytest.raises(ValueError, match="undeclared metrics"):
        run_benchmark(Undeclared(trials=1), IdlePolicy(), task_ids=[0])


def test_sim_s_is_none_off_a_simulator():
    robot = ReachRobot([0.0, 0.0, 0.0], "")
    robot.simulated = False

    class Real(Benchmark):
        provides_robot = False

        def tasks(self):
            return [Task(0, "wave", trials=1, max_steps=3)]

    class Own(IdlePolicy):
        def robot(self):
            return robot

    (ep,) = run_benchmark(Real(), Own()).episodes
    assert ep.sim_s is None and ep.metrics == {}


class Grouped(Benchmark):
    """Four tasks in two suites; task 3 is always solved, the rest never."""

    name = "grouped"
    report_groups = ("suite",)

    def tasks(self):
        trials = int(self.options.get("trials", 2))
        return [Task(i, f"t{i}", max_steps=4, trials=trials if i else 2 * trials,
                     tags={"suite": "a" if i < 2 else "b"}) for i in range(4)]

    def make_robot(self, task):
        return ReachRobot([0.0, 0.0, 0.0], "", tolerance=0.0)

    def judge(self, robot, task, ended):
        return task.task_id == 3


def test_grouped_summary_micro_macro_and_partial():
    full = run_benchmark(Grouped(), IdlePolicy())
    assert full.meta["groups"] == {"suite": {"a": [0, 1], "b": [2, 3]}}
    assert full.complete
    groups = full.groups()["suite"]
    # Suite a: task 0 has 4 episodes, task 1 has 2, none solved.
    ci_a = groups["a"].pop("micro_ci95"), groups["a"].pop("macro_ci95")
    assert groups["a"] == {"complete": True, "tasks": 2, "tasks_complete": 2,
                           "tasks_expected": 2, "episodes": 6,
                           "micro_success_rate": 0.0, "macro_success_rate": 0.0}
    assert ci_a[0] == pytest.approx(list(wilson_interval(0, 6)))
    assert ci_a[1] == pytest.approx(list(stratified_interval([(0, 4), (0, 2)])))
    assert groups["b"]["micro_success_rate"] == 0.5 and groups["b"]["macro_success_rate"] == 0.5
    summary = full.summary()
    assert summary["micro_success_rate"] == pytest.approx(2 / 10)
    assert summary["macro_success_rate"] == pytest.approx(1 / 4)  # micro and macro differ

    part = run_benchmark(Grouped(), IdlePolicy(), task_ids=[2, 3, 0])
    assert not part.complete
    assert part.summary()["micro_success_rate"] is None
    a, b = part.groups()["suite"]["a"], part.groups()["suite"]["b"]
    assert not a["complete"] and a["micro_success_rate"] is None and a["macro_success_rate"] is None
    assert b["complete"] and b["macro_success_rate"] == 0.5
    rest = run_benchmark(Grouped(), IdlePolicy(), task_ids=[1])
    merged = SuiteResult.merge([part, rest])
    assert merged.complete and merged.to_dict()["summary"] == full.to_dict()["summary"]
    loaded = SuiteResult.from_dict(json.loads(json.dumps(merged.to_dict())))
    assert loaded.groups() == full.groups()


def test_cli_prints_groups_micro_macro_and_partial(capsys):
    register_benchmark("grouped_cli")(Grouped)
    assert main(["run", "grouped_cli", "--policy", "idle", "--tasks", "2-3"]) == 0
    out = capsys.readouterr().out
    assert "suite=b: micro 50.0% [15.0%, 85.0%] / macro 50.0% [" in out
    assert "(95% CI; 2 tasks, 4 episodes)" in out
    assert "task   3 100.0% (2/2, 95% CI 34.2%-100.0%)" in out
    assert "suite=a: partial (0/2 tasks complete), no micro / macro average" in out
    assert "grouped_cli: partial (2/4 tasks complete)" in out


def test_wilson_interval_known_values():
    assert wilson_interval(0, 10) == pytest.approx((0.0, 0.2775), abs=1e-4)
    assert wilson_interval(5, 10) == pytest.approx((0.2366, 0.7634), abs=1e-4)
    assert wilson_interval(10, 10) == pytest.approx((0.7225, 1.0), abs=1e-4)
    assert wilson_interval(0, 0) == (0.0, 1.0)
    low90, high90 = wilson_interval(5, 10, confidence=0.90)
    assert 0.2366 < low90 and high90 < 0.7634  # narrower at lower confidence
    with pytest.raises(ValueError):
        wilson_interval(11, 10)


def test_stratified_interval_has_width_at_the_extremes():
    # All tasks at 0/n or n/n: the raw plug-in variance would be zero.
    low, high = stratified_interval([(0, 20), (20, 20)])
    assert low < 0.5 < high and high - low > 0.1
    # One task equals a Wilson-like interval around its rate, centred on the raw mean.
    low, high = stratified_interval([(10, 20)])
    assert (low + high) / 2 == pytest.approx(0.5)
    z2 = 1.959964 ** 2
    p = (10 + z2 / 2) / (20 + z2)
    assert high - 0.5 == pytest.approx(1.959964 * (p * (1 - p) / (20 + z2)) ** 0.5, rel=1e-5)
    # More tasks: narrower than any single task's interval.
    many = stratified_interval([(10, 20)] * 4)
    assert many[1] - many[0] == pytest.approx((high - low) / 2, rel=1e-6)
    with pytest.raises(ValueError):
        stratified_interval([(1, 0)])


def test_consistent_with_published_baseline():
    assert consistent_with(45, 50, 0.95)  # 90% observed, 95% published: within noise
    assert not consistent_with(30, 50, 0.95)
    assert consistent_with(0, 10, 0.25) and not consistent_with(0, 10, 0.30)


def test_parse_task_ids():
    assert parse_task_ids("") is None
    assert parse_task_ids("0,3,5-7") == [0, 3, 5, 6, 7]


# ------------------------------------------------------------------ evaluator


def armed(body=None, **kw):
    ep = kw.pop("ep", None) or episode(seed=3, max_steps=4)
    ref = Evaluator(body or ReachRobot([0.0, 0.0, 0.0], ""), **kw)
    ref.begin(ep)
    return ref


def test_evaluator_forces_protocol_seed():
    ref = armed()
    ref.reset(99)
    other = ReachRobot([0.0, 0.0, 0.0], "")
    other.reset(3)
    np.testing.assert_array_equal(ref.get_observation().joint_pos,
                                  other.get_observation().joint_pos)
    ref.reset(5)  # again before any action: a no-op
    ref.send_action(Action(mode=ControlMode.POSITION, joint_target=np.ones(3)))
    with pytest.raises(ProtocolError):
        ref.reset()


def test_evaluator_refuses_after_budget_and_before_reset():
    ref = armed()
    hold = Action(mode=ControlMode.POSITION, joint_target=np.ones(3))
    with pytest.raises(ProtocolError):
        ref.send_action(hold)
    ref.reset()
    for _ in range(4):
        assert not ref.done
        ref.send_action(hold)
    assert ref.done
    with pytest.raises(EpisodeOver, match="max_steps"):
        ref.send_action(hold)
    ref.hold()  # settling the robot is still allowed
    assert ref.finish() == "max_steps" and ref.steps == 4


def test_evaluator_refuses_skills_after_end():
    ref = Evaluator(ReachRobot([0.0, 0.0, 0.0], ""))
    ref.begin(episode(max_steps=1))
    ref.reset()
    ref.send_action(Action(mode=ControlMode.POSITION, joint_target=np.ones(3)))
    assert ref.done
    for run in (ref.run_onboard_skill, ref.run_layer_skill, ref.run_robot_skill):
        with pytest.raises(EpisodeOver, match="max_steps"):
            run("walk")
    ref.stop_onboard_skill()  # stopping is still allowed, like hold
    ref.stop_layer_skill()


class NeverDone(ReachRobot):
    """Reports success but never ``done``, so only the evaluator can end an episode."""

    def _judge(self):
        super()._judge()
        self.done = False


def test_evaluator_latches_success():
    body = NeverDone([0.0, 0.0, 0.0], "", max_delta=10.0)
    ref = Evaluator(body, stop_on_success=False)
    ref.begin(episode(max_steps=10))
    ref.reset()
    ref.send_action(Action(mode=ControlMode.POSITION, joint_target=np.zeros(3)))
    assert ref.success and not ref.done
    ref.send_action(Action(mode=ControlMode.POSITION, joint_target=np.ones(3)))
    assert body.success is False and ref.success is True


def test_evaluator_wall_clock_budget():
    now = [0.0]
    ref = Evaluator(ReachRobot([0.0, 0.0, 0.0], ""), clock=lambda: now[0])
    ref.begin(episode(max_wall_s=2.0))
    ref.reset()
    now[0] = 2.5
    assert ref.done and ref.finish() == "max_wall_s"


def test_evaluator_forwards_driver_extras():
    ref = armed(ReachRobot([0.0, 0.0, 0.0], "lift it"))
    assert ref.instruction == "lift it" and ref.simulated
    assert ref.embodiment.num_dofs == 3


class RichReach(ReachRobot):
    """A reach body that declares the newer hiRobot API, so forwarding gaps show."""

    motion_spaces = ("joint",)
    direct_joints = ("joint0",)
    accepts_parts = True
    command_timeout_s = 0.5

    def __init__(self, *args, **kw):
        super().__init__(*args, **kw)
        self.cameras = {"head": object()}
        self.microphones = {"mic": object()}
        self.speakers = {"spk": object()}
        self.sim_time = 12.5
        self.idle_steps = 0
        self.damped = 0

    def now(self):
        return self.sim_time

    def _idle_step(self):
        self.idle_steps += 1

    def damp(self):
        self.damped += 1


def test_evaluator_forwards_robot_api():
    from hirobot import testing
    body = RichReach([0.0, 0.0, 0.0], "")
    ref = armed(body)
    # success is latched, done is the episode's and reward is hidden: the three it changes.
    testing.assert_forwards(ref, body, changes=["success", "done", "reward"])
    ref.reset()
    testing.assert_forwards(ref, body, changes=["success", "done", "reward"])
    assert ref.now() == 12.5


class ScoredReach(ReachRobot):
    """A reach body that also reports scoring data, as benchmark drivers do."""

    def __init__(self, *args, **kw):
        super().__init__(*args, **kw)
        self.progress = 0.0
        self.instruction = "reach the goal"

    def _judge(self):
        super()._judge()
        self.progress = 0.5

    def episode_score(self):
        return 42.0


def test_evaluator_hides_scoring_data_from_the_policy():
    from hibench.evaluator import SCORING_ATTRS
    body = ScoredReach([0.0, 0.0, 0.0], "")
    ref = armed(body)
    ref.reset()
    ref.send_action(Action(mode=ControlMode.POSITION, joint_target=np.ones(3)))
    assert body.reward is not None and body.progress == 0.5
    # How hiRobot's MCP tools read it: getattr with a default, and hasattr.
    assert ref.reward is None and getattr(ref, "reward", None) is None
    for name in ("progress", "episode_score"):
        assert name in SCORING_ATTRS
        assert not hasattr(ref, name)
        assert getattr(ref, name, None) is None
    # The Robot contract and driver extras that are not scoring data still pass.
    assert ref.success is not None and ref.done is not None
    assert ref.instruction == "reach the goal"


def test_judge_and_metrics_still_read_scoring_data():
    seen = {}

    class Scored(Benchmark):
        def tasks(self):
            return [Task(0, "t", trials=1, max_steps=2)]

        def make_robot(self, task):
            return ScoredReach([0.0, 0.0, 0.0], "", tolerance=0.0)

        def metrics(self):
            return {"score": True, "progress": True}

        def judge(self, robot, task, ended):
            seen["judge_reward"] = robot.reward
            return robot.progress > 0

        def episode_metrics(self, robot, task, ended):
            return {"score": robot.episode_score(), "progress": robot.progress}

    class Peek(Policy):
        def rollout(self, robot, episode):
            robot.connect()
            robot.reset()
            robot.send_action(Action(mode=ControlMode.POSITION, joint_target=np.ones(3)))
            seen["policy"] = (robot.reward, hasattr(robot, "progress"),
                              hasattr(robot, "episode_score"))
            robot.disconnect()

    result = run_benchmark(Scored(), Peek())
    ep = result.episodes[0]
    assert seen["policy"] == (None, False, False)
    assert seen["judge_reward"] is not None and ep.reward == seen["judge_reward"]
    assert ep.success and ep.metrics == {"score": 42.0, "progress": 0.5}


def test_evaluator_idle_step_counts_against_budget():
    body = RichReach([0.0, 0.0, 0.0], "")
    ref = armed(body, ep=episode(max_steps=3))
    with pytest.raises(ProtocolError):
        ref.idle_step()
    ref.reset()
    ref.send_action(Action(mode=ControlMode.POSITION, joint_target=np.ones(3)))
    ref.idle_step()
    assert ref.steps == 2 and body.idle_steps == 1 and not ref.done
    ref.idle_step()
    assert ref.done and body.idle_steps == 2
    with pytest.raises(EpisodeOver, match="max_steps"):
        ref.idle_step()
    assert body.idle_steps == 2
    assert ref.finish() == "max_steps" and ref.steps == 3


def test_evaluator_estop_reaches_body():
    body = RichReach([0.0, 0.0, 0.0], "")
    ref = armed(body)
    ref.reset()
    ref.estop()
    assert body.damped == 1 and body.fault is not None and ref.fault is not None
    with pytest.raises(RobotFaultError):
        ref.send_action(Action(mode=ControlMode.POSITION, joint_target=np.ones(3)))
    assert ref.steps == 0
    ref.reset()  # same protocol seed, before any action: clears the fault
    assert body.fault is None and ref.fault is None
    ref.send_action(Action(mode=ControlMode.POSITION, joint_target=np.ones(3)))
    assert ref.steps == 1


# ---------------------------------------------------------------------- cli


def test_cli(tmp_path, capsys):
    assert main(["list"]) == 0
    assert "reach" in capsys.readouterr().out.split()
    assert main(["policies"]) == 0
    assert "idle" in capsys.readouterr().out.split()
    assert main(["tasks", "reach", "-o", "trials=4"]) == 0
    assert "trials=4" in capsys.readouterr().out

    paths = []
    for i, ids in enumerate(("0", "1-2")):
        path = tmp_path / f"w{i}.json"
        assert main(["run", "reach", "--policy", "idle", "-o", "trials=1", "-o", "max_steps=3",
                     "--tasks", ids, "--out", str(path)]) == 0
        paths.append(str(path))
    assert "ended=max_steps" in capsys.readouterr().out
    out = tmp_path / "merged.json"
    assert main(["merge", *paths, "--wall-s", "10", "--out", str(out)]) == 0
    merged = json.loads(out.read_text())
    assert merged["episodes"] == 3 and merged["success_rate"] == 0.0
    assert merged["meta"]["spec"]["policy"] == "idle"
    assert merged["meta"]["episodes_per_hour"] == 1080.0


# ------------------------------------------------------------ gripper option


@pytest.mark.parametrize("suite", ["libero", "vla_arena", "metaworld", "vla_eval",
                                   "libero_plus"])
def test_gripper_option_accepts_only_its_modes(suite):
    assert make_benchmark(suite, gripper="raw").gripper == "raw"
    assert make_benchmark(suite).gripper == "openness"
    for bad in ("legacy", "closed"):
        with pytest.raises(ValueError, match="gripper"):
            make_benchmark(suite, gripper=bad)


# vln_ce needs its dataset to list tasks; tests/test_vln_ce.py checks its tags.
@pytest.mark.parametrize("suite", ["reach", "libero", "vla_arena", "metaworld", "vla_eval",
                                   "robocasa", "adroit", "robotwin", "domino", "egobench",
                                   "simple", "libero_plus"])
def test_every_suite_tags_scale_and_interface(suite):
    modes = {m.value for m in ControlMode} | {"skill"}
    for t in make_benchmark(suite).tasks():
        assert t.tags["scale"] in {"L1", "L2", "L3", "L4", "L5"}
        assert set(t.tags["interface"].split("+")) <= modes, t.tags["interface"]
