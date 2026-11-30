"""Meta-World benchmark and driver, against a fake env (no Meta-World needed), plus a real-sim smoke test."""

from __future__ import annotations

import importlib.util
import os

import numpy as np
import pytest
from hirobot import Action, ControlMode

from hibench import IdlePolicy, Policy, make_benchmark, run_benchmark
from hibench.benchmarks.metaworld import (
    BUCKETS,
    MT50_TASKS,
    MetaWorldBenchmark,
    MetaWorldRobot,
    goal_index,
    to_metaworld_gripper,
)


class _Data:
    """The bits of MjData the driver reads."""

    class _J:
        def __init__(self, i):
            self.qpos = np.array([0.1 * i])
            self.qvel = np.array([0.0])

    class _B:
        xquat = np.array([1.0, 0.0, 0.0, 0.0])  # wxyz identity

    def joint(self, name):
        return self._J(int(name[-1]))

    def body(self, name):
        return self._B()


class FakeEnv:
    """Meta-World-style env: 39-D obs, ``info["success"]`` after ``success_at`` steps."""

    def __init__(self, success_at=None, truncate_at=500):
        self.success_at = success_at
        self.truncate_at = truncate_at
        self.actions = []
        self.tasks = []
        self.closed = False
        self.data = _Data()

    def _obs(self):
        obs = np.zeros(39)
        obs[:3] = [0.0, 0.6, 0.2]
        obs[3] = 1.0
        obs[36:39] = len(self.tasks)
        return obs

    def set_task(self, task):
        self.tasks.append(task)

    def reset(self):
        self.actions.clear()
        return self._obs(), {}

    def step(self, action):
        self.actions.append(np.asarray(action).tolist())
        n = len(self.actions)
        success = self.success_at is not None and n >= self.success_at
        return self._obs(), 0.5, False, n >= self.truncate_at, {"success": float(success)}

    def render(self):
        return np.arange(4 * 4 * 3, dtype=np.uint8).reshape(4, 4, 3)

    def close(self):
        self.closed = True


def _fake(robot, env, n_goals=50):
    robot._create_env = lambda: (env, [f"goal{i}" for i in range(n_goals)])
    return robot


def _robot(env, **kwargs):
    robot = _fake(MetaWorldRobot(**kwargs), env)
    robot.connect()
    return robot


def _delta(d=(0.5, 0.0, 0.0), grip=1.0, key="hand"):
    return Action(mode=ControlMode.CARTESIAN_DELTA,
                  ee_targets={"hand": np.array(d, dtype=float)}, gripper={key: grip})


class FakeMetaWorld(MetaWorldBenchmark):
    """The real benchmark with every task's env replaced by a fake."""

    def __init__(self, success_at=None, **options):
        super().__init__(**options)
        self.success_at = success_at
        self.envs = []

    def make_robot(self, task):
        env = FakeEnv(self.success_at)
        self.envs.append(env)
        return _fake(super().make_robot(task), env)


# ------------------------------------------------------------------ driver


def test_embodiment_and_names():
    robot = MetaWorldRobot(task="pick-place-v3")
    assert robot.embodiment.num_dofs == 7 and robot.embodiment.control_hz == 80
    assert [c.name for c in robot.embodiment.cameras] == ["corner2"]
    assert robot.simulated and robot.action_modes == (ControlMode.CARTESIAN_DELTA,)
    assert robot.task_id == 30 and robot.instruction == "Pick and place a puck to a goal"
    assert MetaWorldRobot(task=43).task_name == "reach-v3"
    with pytest.raises(ValueError):
        MetaWorldRobot(task="no-such-v3")
    with pytest.raises(ValueError):
        MetaWorldRobot(gripper="binary")


def test_registered_as_hirobot_body():
    from hirobot.loading.registry import get_body

    assert get_body("metaworld") is MetaWorldRobot


def test_connect_without_metaworld_fails_cleanly(monkeypatch):
    import builtins

    real_import = builtins.__import__

    def no_metaworld(name, *args, **kwargs):
        if name.startswith("metaworld"):
            raise ImportError("no metaworld")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", no_metaworld)
    with pytest.raises(ImportError, match="hibench\\[metaworld\\]"):
        MetaWorldRobot().connect()


def test_gripper_conversion():
    assert to_metaworld_gripper(1.0, "openness") == -1.0  # open
    assert to_metaworld_gripper(0.0, "openness") == 1.0   # closed
    assert to_metaworld_gripper(0.3, "raw") == 0.3
    with pytest.raises(ValueError):
        to_metaworld_gripper(0.5, "binary")


def test_goal_index_replays_make_vec_draws():
    rng = np.random.default_rng(4042)
    draws = [int(rng.choice(50)) for _ in range(12)]
    assert [goal_index(k) for k in range(12)] == draws
    assert goal_index(3, goal_seed=7) != goal_index(3) or goal_index(4, goal_seed=7) != goal_index(4)


def test_reset_sets_goal_and_settles():
    env = FakeEnv()
    robot = _robot(env)
    robot.reset(5)
    assert env.tasks == [f"goal{goal_index(5)}"] and robot.goal == goal_index(5)
    assert env.actions == [[0.0, 0.0, 0.0, 0.0]]  # one settle step, starVLA's zero action
    assert robot.now() == pytest.approx(1 / 80)
    robot.reset(5)
    assert env.tasks[-1] == env.tasks[0]  # same seed, same goal
    robot2 = _robot(FakeEnv(), settle_steps=0)
    robot2.reset(None)
    assert robot2.goal == goal_index(0) and robot2.now() == 0.0


def test_reset_before_connect_raises():
    with pytest.raises(RuntimeError):
        MetaWorldRobot().reset(0)


def test_observation_mapping():
    robot = _robot(FakeEnv())
    robot.reset(0)
    obs = robot.get_observation()
    assert obs.joint_pos.shape == (7,) and obs.joint_pos[3] == pytest.approx(0.3)
    assert obs.ee_poses["hand"].tolist() == pytest.approx([0.0, 0.6, 0.2, 0.0, 0.0, 0.0, 1.0])
    assert obs.gripper["hand"] == 1.0
    raw = FakeEnv().render()
    assert np.array_equal(obs.images["corner2"], raw[::-1, ::-1])  # rotated 180 degrees
    assert obs.extra["state"].shape == (39,) and obs.instruction == "Reach a goal position"


def test_other_camera_is_not_rotated():
    robot = _robot(FakeEnv(), camera="corner4")
    robot.reset(0)
    assert np.array_equal(robot.get_observation().images["corner4"], FakeEnv().render())


def test_action_mapping_and_gripper_modes():
    env = FakeEnv()
    robot = _robot(env)
    robot.reset(0)
    robot.send_action(_delta((0.5, -0.2, 2.0), grip=0.0))  # closed, z clipped
    assert env.actions[-1] == pytest.approx([0.5, -0.2, 1.0, 1.0])
    robot.send_action(_delta((0.1, 0, 0, 0, 0, 0), grip=1.0))  # 6-D with zero rotation
    assert env.actions[-1] == pytest.approx([0.1, 0.0, 0.0, -1.0])
    with pytest.raises(ValueError, match="cannot rotate"):
        robot.send_action(_delta((0, 0, 0, 0, 0, 0.1)))
    with pytest.raises(ValueError, match="gripper"):
        robot.send_action(Action(mode=ControlMode.CARTESIAN_DELTA,
                                 ee_targets={"hand": np.zeros(3)}))
    with pytest.raises(ValueError, match="CARTESIAN_DELTA"):
        robot.send_action(Action(mode=ControlMode.POSITION, joint_target=np.zeros(7)))

    raw_env = FakeEnv()
    raw = _robot(raw_env, gripper="raw")
    raw.reset(0)
    raw.send_action(_delta(grip=0.7))
    assert raw_env.actions[-1][3] == pytest.approx(0.7)


def test_gripper_key_is_not_the_end_effector():
    env = FakeEnv()
    robot = _robot(env)
    robot.reset(0)
    sent = len(env.actions)
    with pytest.raises(ValueError, match=r"gripper\['hand'\]"):
        robot.send_action(_delta(grip=0.0, key="gripper"))
    assert len(env.actions) == sent


def test_success_latches_and_done_is_truncation():
    env = FakeEnv(success_at=3)
    robot = _robot(env)
    robot.reset(0)  # settle step 1 does not judge
    assert not robot.success
    robot.send_action(_delta())
    assert not robot.success and robot.reward == 0.5
    robot.send_action(_delta())
    assert robot.success
    env.success_at = None
    robot.send_action(_delta())
    assert robot.success and not robot.done
    env.truncate_at = 0
    robot.send_action(_delta())
    assert robot.done
    robot.reset(1)
    assert not robot.success and not robot.done


def test_hold_sends_nothing_and_idle_step_keeps_gripper():
    env = FakeEnv()
    robot = _robot(env)
    robot.reset(0)
    robot.send_action(_delta(grip=0.0))
    n = len(env.actions)
    robot.hold()
    assert len(env.actions) == n
    robot.idle_step()
    assert env.actions[-1] == [0.0, 0.0, 0.0, 1.0] and robot.now() == pytest.approx(3 / 80)


def test_disconnect_closes_env():
    env = FakeEnv()
    robot = _robot(env)
    robot.disconnect()
    assert env.closed and robot._env is None


# --------------------------------------------------------------- benchmark


def test_task_table_and_buckets():
    bench = make_benchmark("metaworld")
    tasks = bench.tasks()
    assert len(tasks) == 50 and [t.task_id for t in tasks] == list(range(50))
    assert all(t.trials == 10 and t.max_steps == 400 for t in tasks)
    counts = {b: sum(t.tags["bucket"] == b for t in tasks) for b in BUCKETS}
    assert counts == {"easy": 28, "medium": 11, "hard": 6, "very_hard": 5}
    assert tasks[0].name == "assembly-v3" and tasks[49].name == "window-close-v3"
    hard = make_benchmark("metaworld", bucket="hard", trials=2, max_steps=50).tasks()
    assert [t.task_id for t in hard] == [0, 17, 29, 30, 40, 42]
    assert all(t.trials == 2 and t.max_steps == 50 for t in hard)
    with pytest.raises(ValueError):
        make_benchmark("metaworld", bucket="extreme")
    with pytest.raises(ValueError):
        make_benchmark("metaworld", gripper="binary")


def test_task_order_matches_metaworld():
    if importlib.util.find_spec("metaworld") is None:
        pytest.skip("Meta-World not installed")
    from metaworld.env_dict import MT50_V3

    assert [name for name, _, _ in MT50_TASKS] == list(MT50_V3)


def test_make_robot_passes_options():
    bench = make_benchmark("metaworld", gripper="raw", camera="corner4",
                           camera_pos=[0.75, 0.075, 0.7], goal_seed=1, settle_steps=0)
    robot = bench.make_robot(bench.task(17))
    assert robot.task_name == "hand-insert-v3" and robot.gripper_mode == "raw"
    assert robot.camera == "corner4" and robot.camera_pos == [0.75, 0.075, 0.7]
    assert robot.goal_seed == 1 and robot.settle_steps == 0


def test_idle_run_hits_budget():
    bench = FakeMetaWorld(trials=2, max_steps=6)
    result = run_benchmark(bench, IdlePolicy(), task_ids=[43, 44])
    assert result.success_rate == 0.0
    assert all(e.steps == 6 and e.ended == "max_steps" for e in result.episodes)
    assert [e.seed for e in result.episodes] == [0, 1, 0, 1]
    env = bench.envs[0]
    assert env.tasks == [f"goal{goal_index(0)}", f"goal{goal_index(1)}"]
    assert len(env.actions) == 1 + 6  # settle step + idle steps
    assert result.episodes[0].sim_s == pytest.approx(6 / 80)  # the settle step precedes the reset


def test_policy_run_stops_on_success_and_groups_by_bucket():
    bench = FakeMetaWorld(success_at=4, trials=1, max_steps=50)
    policy = Policy(act=lambda obs, ep: _delta(grip=1.0))
    result = run_benchmark(bench, policy)
    assert result.success_rate == 1.0
    assert all(e.steps == 3 and e.ended == "success" for e in result.episodes)
    groups = result.groups()["bucket"]
    assert set(groups) == set(BUCKETS)
    assert groups["very_hard"]["tasks"] == 5 and groups["very_hard"]["micro_success_rate"] == 1.0


# ------------------------------------------------------------------ real sim


@pytest.mark.skipif(importlib.util.find_spec("metaworld") is None, reason="Meta-World not installed")
def test_real_sim_smoke():
    os.environ.setdefault("MUJOCO_GL", "egl")
    bench = make_benchmark("metaworld", trials=2, max_steps=5)
    result = run_benchmark(bench, IdlePolicy(), task_ids=[43])
    assert [e.ended for e in result.episodes] == ["max_steps", "max_steps"]
    robot = bench.make_robot(bench.task(43))
    robot.connect()
    try:
        robot.reset(3)
        a = robot.get_observation()
        robot.send_action(_delta((1.0, 0, 0), grip=0.0))
        robot.reset(3)
        b = robot.get_observation()
        assert np.array_equal(a.extra["state"], b.extra["state"])
        assert np.array_equal(a.images["corner2"], b.images["corner2"])
        assert a.images["corner2"].shape == (480, 480, 3)
    finally:
        robot.disconnect()
