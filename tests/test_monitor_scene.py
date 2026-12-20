"""``scene`` / ``scene_state`` monitor events: a driver's whole world, for a viewer only.

Uses a reach robot with fake ``_scene_mjcf`` / ``_scene_qpos`` hooks and a fake monitor;
the real robosuite hooks need the suite envs and are checked by hand.
"""

from __future__ import annotations

import json
import types

import pytest

from hibench import Benchmark, IdlePolicy, Policy, Task, run_benchmark
from hibench.benchmarks._scene import find_sim, scene_mjcf, scene_qpos
from hibench.benchmarks.reach import ReachRobot
from hibench.evaluator import Evaluator
from hibench.monitor import SceneStream, find_scene_driver

XML = '<mujoco><worldbody><body><joint/><geom size="1"/></body></worldbody></mujoco>'


class SceneRobot(ReachRobot):
    """A reach robot with a world: ``nq`` is the joint count, plus one when ``grow``."""

    def __init__(self, *a, grow_at: int | None = None, **kw):
        super().__init__(*a, **kw)
        self.grow_at, self.qpos_calls, self.xml_calls = grow_at, 0, 0

    def _scene_mjcf(self):
        self.xml_calls += 1
        return XML

    def _scene_qpos(self):
        self.qpos_calls += 1
        extra = [9.0] if self.grow_at is not None and self.qpos_calls > self.grow_at else []
        return [*self._q.tolist(), *extra]


class Bench(Benchmark):
    name = "scene"

    def __init__(self, robot_cls=SceneRobot, trials=2, max_steps=4, **kw):
        super().__init__()
        self.robot_cls, self.n_trials, self.n_steps, self.kw = robot_cls, trials, max_steps, kw

    def tasks(self):
        return [Task(i, f"t{i}", "reach", trials=self.n_trials, max_steps=self.n_steps)
                for i in range(2)]

    def make_robot(self, task):
        return self.robot_cls([0.0, 0.0, 0.0], task.instruction, **self.kw)


class Mon:
    """Records events; ``clients`` and ``state_hz`` like hiRobot's LiveMonitor."""

    def __init__(self, clients=1, state_hz=5.0):
        self.clients, self.state_hz, self.events = clients, state_hz, []

    def event(self, kind, **fields):
        json.dumps(fields, allow_nan=False)
        self.events.append((kind, fields))

    def kinds(self):
        return [k for k, _ in self.events]


class Clock:
    def __init__(self):
        self.t = 0.0

    def __call__(self):
        return self.t


def _run(bench, mon, clock=None, policy=None, tick=0.0):
    stream = SceneStream(mon, clock=clock or Clock())

    class Ticking(IdlePolicy):
        def step(self, robot, episode):
            if clock is not None:
                clock.t += tick
            super().step(robot, episode)

    run_benchmark(bench, policy or Ticking(), on_evaluator=lambda e, t: stream.bind(e))
    stream.unbind()
    return stream


def test_scene_then_state_once_per_reset_and_rate_limited():
    mon, clock = Mon(state_hz=5.0), Clock()
    _run(Bench(trials=2, max_steps=4), mon, clock, tick=0.1)  # 10 steps/s, 5 states/s
    kinds = mon.kinds()
    assert kinds.count("scene") == 4  # 2 tasks x 2 episodes
    # every episode: scene first, then states; a state never comes before its scene
    starts = [i for i, k in enumerate(kinds) if k == "scene"]
    assert starts[0] == 0
    for a, b in zip(starts, [*starts[1:], len(kinds)]):
        assert set(kinds[a + 1:b]) == {"scene_state"}
        assert 1 <= b - a - 1 <= 3  # 5 notifies (reset + 4 steps) at 0.1 s, limited to 0.2 s
    scene = mon.events[0][1]
    assert scene == {"task_id": 0, "trial": 0, "format": "mjcf", "xml": XML, "nq": 3}
    assert [f["trial"] for k, f in mon.events if k == "scene"] == [0, 1, 0, 1]
    assert all(len(f["qpos"]) == 3 for k, f in mon.events if k == "scene_state")


def test_no_hook_no_events_and_no_viewer_no_work():
    mon = Mon()
    stream = _run(Bench(robot_cls=ReachRobot), mon)
    assert mon.events == [] and stream._evaluator is None

    mon = Mon(clients=0)
    bench = Bench()
    robots = []
    real = bench.make_robot
    bench.make_robot = lambda t: robots.append(real(t)) or robots[-1]
    _run(bench, mon)
    assert mon.events == [] and all(r.qpos_calls == r.xml_calls == 0 for r in robots)


def test_world_that_changes_size_is_resent_and_late_client_gets_it():
    mon = Mon()
    _run(Bench(trials=1, max_steps=3, grow_at=2), mon, Clock(), tick=1.0)
    # reset: scene + state (nq 3); step 1: state (3); step 2: qpos grows -> scene (4) + state
    assert mon.kinds()[:5] == ["scene", "scene_state", "scene_state", "scene", "scene_state"]
    sizes = [f["nq"] if k == "scene" else len(f["qpos"]) for k, f in mon.events[:5]]
    assert sizes == [3, 3, 3, 4, 4]

    mon, clock = Mon(clients=1), Clock()
    stream = SceneStream(mon, clock=clock)

    class Join(IdlePolicy):
        def step(self, robot, episode):
            clock.t += 1.0
            if robot.steps == 2:
                mon.clients = 2  # a second viewer connects mid-episode
            super().step(robot, episode)

    run_benchmark(Bench(trials=1, max_steps=4), Join(), task_ids=[0],
                  on_evaluator=lambda e, t: stream.bind(e))
    assert mon.kinds().count("scene") == 2


def test_hook_failure_never_fails_the_episode():
    class Broken(SceneRobot):
        def _scene_mjcf(self):
            raise RuntimeError("no GL")

    mon = Mon()
    stream = SceneStream(mon, clock=Clock())
    result = run_benchmark(Bench(robot_cls=Broken, trials=1), IdlePolicy(),
                           on_evaluator=lambda e, t: stream.bind(e))
    assert mon.events == [] and len(result.episodes) == 2
    assert all(r.ended == "max_steps" for r in result.episodes)


def test_a_policy_cannot_reach_the_scene():
    seen = {}

    class Snoop(Policy):
        def rollout(self, robot, episode):
            robot.reset()
            # The evaluator does not forward the driver's private hooks. (Python cannot
            # hide ``robot._inner`` itself; reaching into privates is outside the contract,
            # like reading ``_inner._env.sim`` already would be.)
            for name in ("_scene_mjcf", "_scene_qpos"):
                with pytest.raises(AttributeError):
                    getattr(robot, name)
            with pytest.raises(AttributeError):
                robot.inner._scene_mjcf  # noqa: B018 - the layer proxy refuses it too
            seen["public"] = [n for n in ("scene_mjcf", "scene_qpos", "scene_model")
                              if hasattr(robot, n)]

    run_benchmark(Bench(trials=1), Snoop(), task_ids=[0])
    assert seen["public"] == []


def test_find_scene_driver_through_layers():
    robot = SceneRobot([0.0], "")
    ev = Evaluator(robot)
    assert find_scene_driver(ev) is robot
    assert find_scene_driver(Evaluator(ReachRobot([0.0], ""))) is None


def test_robosuite_helpers_find_sim_under_wrappers(tmp_path):
    model = types.SimpleNamespace(
        get_xml=lambda: f'<mujoco><asset><mesh file="{tmp_path}/a.stl"/>'
                        '<mesh file="rel/b.stl"/></asset></mujoco>')
    sim = types.SimpleNamespace(model=model, data=types.SimpleNamespace(qpos=[1, 2.5]))
    inner = types.SimpleNamespace(sim=sim)
    gym_like = types.SimpleNamespace(env=types.SimpleNamespace(unwrapped=inner))
    assert find_sim(gym_like) is sim and find_sim(object()) is None
    xml = scene_mjcf(gym_like)
    assert f'file="{tmp_path}/a.stl"' in xml and 'file="rel/' not in xml
    assert scene_qpos(gym_like) == [1.0, 2.5]
    assert scene_mjcf(object()) is None and scene_qpos(object()) is None
