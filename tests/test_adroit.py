"""Adroit benchmark and driver against a fake sim (no gymnasium needed), plus a real-sim smoke test."""

from __future__ import annotations

import importlib.util

import numpy as np
import pytest
from hirobot import Action, ControlMode

from hibench import IdlePolicy, Policy, make_benchmark, run_benchmark
from hibench.benchmarks.adroit import PROTOCOLS, AdroitBenchmark, AdroitRobot
from hibench.benchmarks.adroit.tables import (
    PEN_DROP_Z,
    door_goal,
    euler_xyz_quat,
    joint_rows,
    optical_quat_xyzw,
    pen_goal,
)


class FakeSim:
    """GymAdroit's interface: seeded start pose, scripted goal measures."""

    def __init__(self, task, n_obj=6):
        self.task = task
        self.nu = len(joint_rows(task))
        lo = np.array([r[1][0] for r in joint_rows(task)])
        hi = np.array([r[1][1] for r in joint_rows(task)])
        self.act_mean, self.act_rng = (lo + hi) / 2, (hi - lo) / 2
        self._q = np.zeros(self.nu + n_obj)
        self.actions = []
        self.seeds = []
        self.success_at = None  # env step from which Gymnasium's success holds
        self.door = 0.0
        self.pen = (0.2, 0.0, 0.2)  # dist, orientation similarity, height
        self.closed = False

    def reset(self, seed):
        self.seeds.append(seed)
        self.actions.clear()
        rng = np.random.default_rng(seed)
        self._q = rng.uniform(-0.1, 0.1, size=self._q.shape)

    def step(self, action):
        a = np.asarray(action, dtype=float)
        self.actions.append(a.copy())
        self._q[:self.nu] = self.act_mean + a * self.act_rng
        n = len(self.actions)
        return 1.0, self.success_at is not None and n >= self.success_at

    @property
    def qpos(self):
        return self._q.copy()

    @property
    def qvel(self):
        return np.zeros_like(self._q)

    def state_obs(self):
        return np.concatenate([self._q, [1.0]])

    def pen_measures(self):
        return self.pen

    def door_angle(self):
        return self.door

    def render(self, camera, width, height, depth):
        img = np.full((height, width, 3), 7, dtype=np.uint8)
        return img, (np.ones((height, width), np.float32) if depth else None)

    def close(self):
        self.closed = True


def _robot(task="door", protocol="dp3", **kw):
    robot = AdroitRobot(task, protocol, **kw)
    sim = FakeSim(task)
    robot._create_sim = lambda: sim
    robot.connect()
    return robot, sim


def test_joint_tables_and_embodiment():
    for task, n in [("pen", 24), ("hammer", 26), ("door", 28), ("relocate", 30)]:
        r = AdroitRobot(task)
        assert r.nu == n and len(r.embodiment.joints) == n
        assert r.embodiment.end_effectors[0].joints == [x[0] for x in joint_rows(task)[n - 24:]]
    assert AdroitRobot("door").embodiment.control_hz == 50
    assert AdroitRobot("door", "d4rl").embodiment.control_hz == 100
    assert AdroitRobot("door").camera_names == ["top"]
    assert AdroitRobot("pen").camera_names == ["vil_camera"]
    assert AdroitRobot("door", "d4rl").camera_names == ["vil_camera"]
    assert AdroitRobot("door", cameras=[]).camera_names == []
    with pytest.raises(ValueError, match="no camera"):
        AdroitRobot("door", "d4rl", cameras=["top"])
    with pytest.raises(ValueError):
        AdroitRobot("cube")


def test_camera_quaternions():
    # MuJoCo's identity camera looks down -z; its optical frame is a half turn about x.
    assert np.allclose(optical_quat_xyzw((1.0, 0.0, 0.0, 0.0)), (1.0, 0.0, 0.0, 0.0))
    w, x, y, z = euler_xyz_quat((0.0, 0.0, np.pi))
    assert np.allclose((w, x, y, z), (0.0, 0.0, 0.0, 1.0), atol=1e-12)
    info = AdroitRobot("door").camera_info("top")
    assert info.mount.body == "world" and info.intrinsics.width == 84


def test_connect_without_gymnasium_fails_cleanly(monkeypatch):
    import builtins

    real = builtins.__import__

    def no_sim(name, *args, **kwargs):
        if name.endswith("adroit.sim") or name.startswith(("gymnasium", "mujoco")):
            raise ImportError(name)
        return real(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", no_sim)
    with pytest.raises(ImportError, match="hibench\\[adroit\\]"):
        AdroitRobot("door").connect()


def test_reset_seed_and_observation():
    robot, sim = _robot("door")
    robot.reset(5)
    a = robot.get_observation()
    robot.reset(5)
    b = robot.get_observation()
    robot.reset(6)
    c = robot.get_observation()
    assert sim.seeds == [5, 5, 6]
    assert np.array_equal(a.extra["qpos"], b.extra["qpos"])
    assert not np.array_equal(a.extra["qpos"], c.extra["qpos"])
    assert a.joint_pos.shape == (28,) and a.extra["qpos"].shape == (34,)
    assert a.images["top"].shape == (84, 84, 3) and a.depth["top"].shape == (84, 84)
    assert a.extra["state"].shape == (35,)
    assert a.instruction and a.extra["n_goal_achieved"] == 0
    assert robot.now() == 0.0


def test_reset_before_connect_raises():
    with pytest.raises(RuntimeError, match="connect"):
        AdroitRobot("door").reset(0)


def test_action_mapping_repeats_and_clipping():
    robot, sim = _robot("hammer")
    robot.reset(0)
    target = sim.act_mean + 0.5 * sim.act_rng
    target[0] = 99.0  # beyond ctrlrange: clipped to +1
    robot.send_action(Action(mode=ControlMode.POSITION, joint_target=target))
    assert len(sim.actions) == 2  # dp3 repeats each action twice
    assert np.allclose(sim.actions[0][1:], 0.5) and sim.actions[0][0] == 1.0
    assert np.allclose(sim.actions[0], sim.actions[1])
    assert robot.now() == pytest.approx(0.02)
    with pytest.raises(ValueError, match="joint targets"):
        robot.send_action(Action(mode=ControlMode.POSITION, joint_target=np.zeros(3)))
    d4rl, sim1 = _robot("hammer", "d4rl")
    d4rl.reset(0)
    d4rl.send_action(Action(mode=ControlMode.POSITION, joint_target=sim1.act_mean))
    assert len(sim1.actions) == 1 and np.allclose(sim1.actions[0], 0.0)


def test_hold_and_idle_step_keep_the_pose():
    robot, sim = _robot("door")
    robot.reset(1)
    q0 = robot.get_observation().joint_pos
    robot.hold()
    assert sim.actions == []  # hold steps nothing
    robot.idle_step()
    assert len(sim.actions) == 2
    expected = np.clip((q0 - sim.act_mean) / sim.act_rng, -1, 1)
    assert np.allclose(sim.actions[0], expected, atol=1e-6)


def test_goal_checks():
    dp3, d4rl = PROTOCOLS["dp3"], PROTOCOLS["d4rl"]
    assert pen_goal(0.5, 0.96, dp3) and not pen_goal(0.5, 0.96, d4rl)
    assert pen_goal(0.05, 0.96, d4rl) and not pen_goal(0.05, 0.9, dp3)
    assert door_goal(1.41, dp3) and not door_goal(1.4, dp3)
    assert door_goal(1.35, d4rl) and not door_goal(1.34, d4rl)


def test_dp3_success_is_last_goal_and_door_threshold():
    robot, sim = _robot("door")
    robot.reset(0)
    sim.door = 1.5
    robot.idle_step()
    assert robot.success and robot.episode_success() and robot.n_goal_achieved == 2
    sim.door = 1.0
    robot.idle_step()
    assert not robot.success and not robot.episode_success()
    assert robot.final_goal_mean() == 0.5


def test_d4rl_success_needs_held_goal():
    robot, sim = _robot("hammer", "d4rl")
    robot.reset(0)
    sim.success_at = 1
    for _ in range(25):
        robot.idle_step()
    assert robot.n_goal_achieved == 25 and not robot.episode_success()
    robot.idle_step()
    assert robot.episode_success()


def test_pen_drop_ends_the_episode():
    robot, sim = _robot("pen")
    robot.reset(0)
    robot.idle_step()
    assert not robot.done
    sim.pen = (0.2, 0.99, PEN_DROP_Z - 0.01)
    robot.idle_step()
    assert robot.done and len(sim.actions) == 3  # stopped after the first repeat
    assert robot.success  # dp3: orientation only


def test_disconnect_closes_sim():
    robot, sim = _robot("door")
    robot.disconnect()
    assert sim.closed and robot._sim is None


def test_benchmark_tasks_and_options():
    b = make_benchmark("adroit")
    assert isinstance(b, AdroitBenchmark) and b.options["protocol"] == "dp3"
    tasks = b.tasks()
    assert [(t.task_id, t.name, t.max_steps, t.trials) for t in tasks] == [
        (0, "pen", 50, 20), (1, "door", 100, 20), (2, "hammer", 100, 20)]
    d4rl = make_benchmark("adroit", protocol="d4rl", task_names=["relocate", "pen"])
    assert [(t.task_id, t.name, t.max_steps, t.trials) for t in d4rl.tasks()] == [
        (0, "pen", 100, 25), (3, "relocate", 200, 25)]
    assert [t.name for t in make_benchmark("adroit", task_names="door,hammer").tasks()] == [
        "door", "hammer"]
    assert make_benchmark("adroit", max_steps=7).tasks()[0].max_steps == 7
    with pytest.raises(ValueError):
        make_benchmark("adroit", protocol="dp4")
    with pytest.raises(ValueError):
        make_benchmark("adroit", task_names=["cube"])
    r = b.make_robot(tasks[1])
    assert r.task_name == "door" and r.protocol_name == "dp3"


def _patched(benchmark, setup=None):
    make = benchmark.make_robot

    def make_robot(task):
        robot = make(task)
        sim = FakeSim(task.name)
        if setup:
            setup(sim)
        robot._create_sim = lambda: sim
        return robot

    benchmark.make_robot = make_robot
    return benchmark


def test_idle_run_hits_budget():
    b = _patched(make_benchmark("adroit", trials=2))
    result = run_benchmark(b, IdlePolicy())
    assert [len(t.records) for t in result.tasks] == [2, 2, 2]
    budgets = {t.task_id: t.max_steps for t in b.tasks()}
    for t in result.tasks:
        assert all(r.ended == "max_steps" and not r.success for r in t.records)
        assert all(r.steps == budgets[t.task_id] for r in t.records)
        assert all(r.metrics == {"goal_steps": 0.0} for r in t.records)
    assert result.meta["spec"]["options"]["protocol"] == "dp3"


def test_run_scores_the_last_step_not_the_latch():
    def door_opens_then_closes(sim):
        sim.door_angle = lambda: 1.5 if len(sim.actions) <= 4 else 1.0

    b = _patched(make_benchmark("adroit", task_names=["door"], trials=1, max_steps=5),
                 door_opens_then_closes)
    hold = Policy(act=lambda obs, ep: Action(mode=ControlMode.POSITION,
                                                 joint_target=obs.joint_pos))
    rec = run_benchmark(b, hold).tasks[0].records[0]
    # Goal met on env steps 1-4, then lost: the evaluator ran on (no stop on success)
    # and the verdict is the last step's.
    assert rec.ended == "max_steps" and not rec.success
    assert rec.metrics["goal_steps"] == 4.0


@pytest.mark.skipif(importlib.util.find_spec("gymnasium_robotics") is None,
                    reason="gymnasium-robotics not installed")
def test_real_sim_smoke(monkeypatch):
    monkeypatch.setenv("MUJOCO_GL", "egl")
    b = make_benchmark("adroit", trials=1, max_steps=5)
    result = run_benchmark(b, IdlePolicy())
    for t in result.tasks:
        rec = t.records[0]
        assert rec.ended == "max_steps" and rec.steps == 5
        assert rec.sim_s == pytest.approx(0.1)


@pytest.mark.skipif(importlib.util.find_spec("gymnasium_robotics") is None,
                    reason="gymnasium-robotics not installed")
@pytest.mark.parametrize("task", ["pen", "door", "hammer", "relocate"])
def test_real_joint_table_matches_model(task, monkeypatch):
    import mujoco

    monkeypatch.setenv("MUJOCO_GL", "egl")
    robot = AdroitRobot(task, cameras=[])
    robot.connect()
    try:
        m = robot._sim.model
        for a, (name, lim, axis, _) in enumerate(joint_rows(task)):
            j = int(m.actuator_trnid[a, 0])
            assert mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_JOINT, j) == name
            assert np.allclose(m.actuator_ctrlrange[a], lim, atol=1e-3)
            assert np.allclose(m.jnt_axis[j], axis, atol=1e-3)
            assert int(m.jnt_qposadr[j]) == a
    finally:
        robot.disconnect()
