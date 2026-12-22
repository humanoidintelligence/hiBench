"""``hibench run --monitor`` and the runner hooks it uses, against a fake ``hirobot.record.live``.

The real channel is hiRobot's (``hirobot[live]``); these tests check only what hiBench adds:
binding each task's evaluator, the four run events, that the run's identity is unchanged, and
clean exits (missing extra, bad path, Ctrl-C / SIGTERM).
"""

from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
import types
from pathlib import Path
from typing import ClassVar

import pytest

from hibench import Benchmark, IdlePolicy, Task, make_benchmark, run_benchmark
from hibench.cli import EXIT_INTERRUPTED, main
from hibench.episodes import read_episodes
from hibench.evaluator import Evaluator

RESERVED = {"type", "kind", "t"}


class FakeLiveMonitor:
    """Records calls; checks fields like the real one (JSON-only, reserved names)."""

    instances: ClassVar[list[FakeLiveMonitor]] = []
    fail: ClassVar[Exception | None] = None

    def __init__(self, path, **opts):
        if FakeLiveMonitor.fail is not None:
            raise FakeLiveMonitor.fail
        self.path, self.opts, self.calls, self.closed = path, opts, [], False
        FakeLiveMonitor.instances.append(self)

    def bind(self, robot):
        assert isinstance(robot, Evaluator)
        self.calls.append(("bind", robot))

    def event(self, kind, **fields):
        bad = RESERVED & set(fields)
        if bad:
            raise ValueError(f"reserved field names {sorted(bad)}")
        json.dumps(fields, allow_nan=False)  # TypeError / ValueError like the real one
        self.calls.append((kind, fields))

    def close(self):
        self.closed = True
        self.calls.append(("close", None))


@pytest.fixture
def live(monkeypatch):
    """A fake ``hirobot.record.live`` (the real one needs ``hirobot[live]``)."""
    FakeLiveMonitor.instances, FakeLiveMonitor.fail = [], None
    mod = types.ModuleType("hirobot.record.live")
    mod.LiveMonitor = FakeLiveMonitor
    monkeypatch.setitem(sys.modules, "hirobot.record.live", mod)
    return FakeLiveMonitor


def _kinds(mon):
    return [k for k, _ in mon.calls]


def _run_args(tmp_path, name="w", *extra):
    return ["run", "reach", "--policy", "idle", "-o", "trials=2", "-o", "max_steps=3",
            "--tasks", "0-1", "--out", str(tmp_path / f"{name}.json"), *extra]


def test_monitor_events_in_order(tmp_path, live):
    sock = str(tmp_path / "r.sock")
    assert main(_run_args(tmp_path, "w", "--monitor", sock)) == 0
    (mon,) = live.instances
    assert mon.path == sock and mon.closed
    ep = ["episode_start", "episode_end"]
    assert _kinds(mon) == ["run_start", "bind", *ep, *ep, "bind", *ep, *ep, "run_end", "close"]
    start = dict(mon.calls)["run_start"]
    assert start["benchmark"] == "reach" and start["policy"] == "idle"
    assert start["tasks"] == [0, 1] and start["run_id"]
    first = mon.calls[2][1]
    assert {"task_id", "trial", "seed", "instruction", "max_steps", "max_wall_s"} == set(first)
    assert (first["task_id"], first["trial"], first["max_steps"]) == (0, 0, 3)
    end = mon.calls[3][1]["record"]
    assert end["task_id"] == 0 and end["ended"] == "max_steps" and end["steps"] == 3
    run_end = mon.calls[-2][1]
    assert run_end["interrupted"] is False and run_end["summary"]["episodes"] == 4
    # the two evaluators are distinct: one per task
    binds = [r for k, r in mon.calls if k == "bind"]
    assert binds[0] is not binds[1]


def test_monitor_does_not_change_the_run(tmp_path, live):
    assert main(_run_args(tmp_path, "a")) == 0
    assert main(_run_args(tmp_path, "b", "--monitor", str(tmp_path / "b.sock"))) == 0
    a, b = (json.loads((tmp_path / f"{n}.json").read_text()) for n in "ab")
    vary = {"started", "finished", "host"}
    assert {k: v for k, v in a["meta"].items() if k not in vary} == \
        {k: v for k, v in b["meta"].items() if k not in vary}
    ha, _ = read_episodes(tmp_path / "a.episodes.jsonl")
    hb, _ = read_episodes(tmp_path / "b.episodes.jsonl")
    assert ha["spec"] == hb["spec"]


def test_monitor_needs_the_extra(tmp_path, monkeypatch):
    monkeypatch.setitem(sys.modules, "hirobot.record.live", None)  # import raises ImportError
    with pytest.raises(SystemExit, match=r"hirobot\[live\]"):
        main(_run_args(tmp_path, "w", "--monitor", str(tmp_path / "r.sock")))
    assert not (tmp_path / "w.episodes.jsonl").exists()  # failed before the run started


def test_monitor_path_too_long(tmp_path, live):
    long = "/tmp/" + "x" * 120 + ".sock"
    with pytest.raises(SystemExit, match="shorter"):
        main(_run_args(tmp_path, "w", "--monitor", long))
    assert not live.instances


def test_monitor_path_taken(tmp_path, live):
    live.fail = FileExistsError("another process is listening on it")
    with pytest.raises(SystemExit, match="another process is listening"):
        main(_run_args(tmp_path, "w", "--monitor", str(tmp_path / "r.sock")))


def test_monitor_max_side_reaches_the_live_monitor(tmp_path, live):
    sock = str(tmp_path / "r.sock")
    assert main(_run_args(tmp_path, "a", "--monitor", sock)) == 0
    assert main(_run_args(tmp_path, "b", "--monitor", sock, "--monitor-max-side", "640")) == 0
    default, wide = live.instances
    assert "max_side" not in default.opts  # hiRobot's default stays in hiRobot
    assert wide.opts == {"max_side": 640}


@pytest.mark.parametrize("extra, match", [
    (["--monitor-max-side", "640"], "needs --monitor"),
    (["--monitor", "SOCK", "--monitor-max-side", "0"], "1 or more"),
    (["--monitor", "SOCK", "--monitor-max-side", "-5"], "1 or more"),
])
def test_monitor_max_side_refused(tmp_path, live, extra, match):
    extra = [str(tmp_path / "r.sock") if a == "SOCK" else a for a in extra]
    with pytest.raises(SystemExit, match=match):
        main(_run_args(tmp_path, "w", *extra))
    assert not live.instances
    assert not (tmp_path / "w.episodes.jsonl").exists()  # refused before the run started


def test_monitor_max_side_not_an_int(tmp_path, live, capsys):
    with pytest.raises(SystemExit) as exc:
        main(_run_args(tmp_path, "w", "--monitor", str(tmp_path / "r.sock"),
                       "--monitor-max-side", "big"))
    assert exc.value.code == 2  # argparse
    assert "--monitor-max-side" in capsys.readouterr().err


def test_monitor_interrupted(tmp_path, live, monkeypatch, capsys):
    from hibench import cli

    real = cli.run_benchmark

    def stop_after_first(*args, on_episode=None, **kw):
        def cb(task, rec):
            on_episode(task, rec)
            raise KeyboardInterrupt
        return real(*args, on_episode=cb, **kw)

    monkeypatch.setattr(cli, "run_benchmark", stop_after_first)
    assert main(_run_args(tmp_path, "w", "--monitor", str(tmp_path / "r.sock"))) == \
        EXIT_INTERRUPTED
    (mon,) = live.instances
    assert _kinds(mon)[-2:] == ["run_end", "close"]
    assert mon.calls[-2][1] == {"summary": None, "interrupted": True}
    assert "interrupted" in capsys.readouterr().err
    _, done = read_episodes(tmp_path / "w.episodes.jsonl")
    assert len(done) == 1 and not (tmp_path / "w.json").exists()


def test_runner_hooks_once_per_task_and_episode():
    bench = make_benchmark("reach", trials=2, max_steps=2)
    evals, starts = [], []
    full = run_benchmark(bench, IdlePolicy(), task_ids=[0, 1],
                         on_evaluator=lambda e, t: evals.append((t.task_id, e)),
                         on_episode_start=lambda t, ep: starts.append((t.task_id, ep.trial)))
    assert [t for t, _ in evals] == [0, 1] and evals[0][1] is not evals[1][1]
    assert starts == [(0, 0), (0, 1), (1, 0), (1, 1)]

    evals.clear()
    starts.clear()
    done = full.episodes[:3]  # task 0 complete, task 1 trial 0
    run_benchmark(bench, IdlePolicy(), task_ids=[0, 1], done=done,
                  on_evaluator=lambda e, t: evals.append((t.task_id, e)),
                  on_episode_start=lambda t, ep: starts.append((t.task_id, ep.trial)))
    assert [t for t, _ in evals] == [1]  # task 0 is not built, so not bound
    assert starts == [(1, 1)]


def test_hooks_see_the_armed_episode():
    class Bench(Benchmark):
        name = "one"

        def tasks(self):
            return [Task(0, "t", trials=1, max_steps=2)]

        def make_robot(self, task):
            from hibench.benchmarks.reach import ReachRobot
            return ReachRobot([0.0, 0.0, 0.0], "")

    seen = []

    def on_start(task, episode):
        seen.append(episode.seed)

    run_benchmark(Bench(), IdlePolicy(), on_episode_start=on_start)
    assert seen == [Bench().episode_seed(Bench().tasks()[0], 0)]


def test_sigterm_closes_cleanly(tmp_path):
    out = tmp_path / "s.json"
    src = Path(__file__).resolve().parents[1] / "src"
    env = {**os.environ, "PYTHONPATH": f"{src}{os.pathsep}{os.environ.get('PYTHONPATH', '')}"}
    proc = subprocess.Popen(
        [sys.executable, "-m", "hibench.cli", "run", "reach", "--policy", "idle",
         "-o", "trials=50", "-o", "max_steps=200", "--out", str(out)],
        stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, env=env)
    try:
        line = proc.stdout.readline()  # the first episode ended
        assert line.startswith("task 0 trial 0"), line
        proc.send_signal(signal.SIGTERM)
        _, err = proc.communicate(timeout=60)
    finally:
        if proc.poll() is None:
            proc.kill()
    assert proc.returncode == EXIT_INTERRUPTED, err
    assert "interrupted" in err and "Traceback" not in err
    header, done = read_episodes(tmp_path / "s.episodes.jsonl")
    assert header["spec"]["benchmark"] == "reach" and len(done) >= 1
    assert not out.exists()


def test_sigterm_handler_restored(tmp_path):
    before = signal.getsignal(signal.SIGTERM)
    assert main(["run", "reach", "--policy", "idle", "-o", "trials=1", "-o", "max_steps=1",
                 "--tasks", "0"]) == 0
    assert signal.getsignal(signal.SIGTERM) is before
