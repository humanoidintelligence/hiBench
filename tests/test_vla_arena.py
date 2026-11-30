"""VLA-Arena benchmark and driver against a fake env (no VLA-Arena needed), plus a real-sim smoke."""

from __future__ import annotations

import importlib.util
import os
import sys

import numpy as np
import pytest
from hirobot import Action, ControlMode

from hibench import IdlePolicy, Policy, make_benchmark, run_benchmark
from hibench.benchmarks.vla_arena import (
    NOOP_ACTION,
    VlaArenaBenchmark,
    VlaArenaRobot,
    max_steps_for,
    quat2axisangle,
    to_env_gripper,
)
from hibench.benchmarks.vla_arena.tasks import SUITE_TASKS

INSTRUCTION = "pick the apple and place it on the plate"


class FakeEnv:
    """robosuite-style obs; ``info["success"]`` after ``success_at`` steps; scripted costs.

    ``tick_cost`` is the ``info["cost"]`` of every step (temporal predicates);
    ``final_cost`` is what ``get_final_cost`` returns (end-state predicates);
    ``done_cost`` is added to ``info["cost"]`` on the step that reports done.
    """

    def __init__(self, success_at=None, tick_cost=0.0, final_cost=0.0, done_cost=0.0):
        self.success_at = success_at
        self.tick_cost = tick_cost
        self.final_cost = final_cost
        self.done_cost = done_cost
        self.actions = []
        self.seeds = []
        self.init_states = []
        self.closed = False

    def _obs(self):
        n = len(self.actions)
        img = np.arange(256 * 256 * 3, dtype=np.uint32).reshape(256, 256, 3).astype(np.uint8)
        return {
            "robot0_eef_pos": np.array([0.1, 0.2, 0.3]) + n,
            "robot0_eef_quat": np.array([0.0, 0.0, 0.0, 1.0]),
            "robot0_gripper_qpos": np.array([0.04, -0.04]),
            "robot0_joint_pos": np.arange(7, dtype=np.float64),
            "agentview_image": img,
            "robot0_eye_in_hand_image": img + 1,
        }

    def seed(self, seed):
        self.seeds.append(seed)

    def reset(self):
        self.actions.clear()
        return self._obs()

    def set_init_state(self, state):
        self.init_states.append(state)
        return self._obs()

    def step(self, action):
        self.actions.append(list(action))
        done = self.success_at is not None and len(self.actions) >= self.success_at
        cost = self.tick_cost + (self.done_cost if done else 0.0)
        return self._obs(), float(done), done, {"cost": cost, "success": done, "timeout": False}

    def get_final_cost(self):
        return self.final_cost

    def close(self):
        self.closed = True


def _fake(robot, env, n_states=50):
    def create():
        robot.instruction = INSTRUCTION
        robot._init_states = [f"state{i}" for i in range(n_states)]
        return env

    robot._create_env = create
    return robot


def _robot(env, **kwargs):
    robot = _fake(VlaArenaRobot(**kwargs), env)
    robot.connect()
    return robot


def _delta(dx=0.01, grip=1.0, key="eef"):
    return Action(mode=ControlMode.CARTESIAN_DELTA,
                  ee_targets={"eef": np.array([dx, 0, 0, 0, 0, 0.02])}, gripper={key: grip})


class FakeArena(VlaArenaBenchmark):
    """The real benchmark with every task's env replaced by a fake."""

    def __init__(self, env_kwargs=None, **options):
        super().__init__(**options)
        self.env_kwargs = env_kwargs or {}
        self.envs = []

    def make_robot(self, task):
        env = FakeEnv(**self.env_kwargs)
        self.envs.append(env)
        return _fake(super().make_robot(task), env)


# ------------------------------------------------------------------ driver


def test_embodiment():
    robot = VlaArenaRobot()
    assert robot.embodiment.num_dofs == 7 and robot.embodiment.control_hz == 20
    assert [c.name for c in robot.embodiment.cameras] == ["agentview", "wrist"]
    assert robot.simulated and robot.action_modes == (ControlMode.CARTESIAN_DELTA,)


def test_registered_as_hirobot_body():
    from hirobot.loading.registry import get_body

    assert get_body("vla_arena") is VlaArenaRobot


def test_connect_without_vla_arena_fails_cleanly(monkeypatch):
    monkeypatch.setitem(sys.modules, "vla_arena", None)
    with pytest.raises(ImportError, match=r"hibench\[vla_arena\].*docs/benchmarks/vla_arena.md"):
        VlaArenaRobot().connect()


def test_bad_options_are_refused():
    with pytest.raises(ValueError, match="level"):
        VlaArenaRobot(level=3)
    with pytest.raises(ValueError, match="gripper"):
        VlaArenaRobot(gripper="binary")


def test_quat2axisangle():
    np.testing.assert_allclose(quat2axisangle([0, 0, 0, 1]), 0.0)
    q = [0, 0, np.sin(np.pi / 4), np.cos(np.pi / 4)]
    np.testing.assert_allclose(quat2axisangle(q), [0, 0, np.pi / 2], atol=1e-12)


def test_reset_seeds_env_restores_init_state_and_settles():
    env = FakeEnv(tick_cost=1.0)
    robot = _robot(env)
    robot.reset(seed=53)
    assert env.seeds == [7]
    assert env.init_states == ["state3"]  # 53 % 50
    assert env.actions == [NOOP_ACTION] * 10
    assert robot.now() == pytest.approx(10 / 20)
    assert robot.constraint_cost == 0.0  # settle ticks add no cost
    assert not robot.success and not robot.done


def test_observation_layout_matches_upstream_client():
    robot = _robot(FakeEnv())
    robot.reset(seed=0)
    obs = robot.get_observation()
    raw = robot._obs
    np.testing.assert_allclose(obs.joint_pos, [10.1, 10.2, 10.3, 0, 0, 0, 0.04, -0.04],
                               rtol=1e-6)
    np.testing.assert_array_equal(obs.images["agentview"], raw["agentview_image"][::-1, ::-1])
    np.testing.assert_array_equal(obs.images["wrist"],
                                  raw["robot0_eye_in_hand_image"][::-1, ::-1])
    assert obs.gripper["eef"] == pytest.approx(1.0)
    assert obs.instruction == INSTRUCTION
    assert obs.extra["arm_joint_pos"].shape == (7,)


@pytest.mark.parametrize("opening, env", [(1.0, -1.0), (0.0, 1.0), (0.5, 0.0)])
def test_gripper_openness_is_converted(opening, env):
    assert to_env_gripper(opening, "openness") == env
    fake = FakeEnv()
    robot = _robot(fake)
    robot.reset(seed=0)
    robot.send_action(_delta(grip=opening))
    assert fake.actions[-1] == pytest.approx([0.01, 0, 0, 0, 0, 0.02, env])


def test_gripper_raw_passes_through():
    fake = FakeEnv()
    robot = _robot(fake, gripper="raw")
    robot.reset(seed=0)
    robot.send_action(_delta(grip=-1.0))
    assert fake.actions[-1][-1] == -1.0


@pytest.mark.parametrize("action, match", [
    (Action(mode=ControlMode.POSITION, joint_target=np.zeros(7)), "CARTESIAN_DELTA"),
    (Action(mode=ControlMode.CARTESIAN_DELTA, gripper={"eef": 1.0}), "ee_targets"),
    (Action(mode=ControlMode.CARTESIAN_DELTA, ee_targets={"eef": np.zeros(6)}), "gripper"),
    (Action(mode=ControlMode.CARTESIAN_DELTA, ee_targets={"eef": np.zeros(3)},
            gripper={"eef": 1.0}), "6"),
])
def test_bad_actions_are_rejected(action, match):
    robot = _robot(FakeEnv())
    robot.reset(seed=0)
    with pytest.raises(ValueError, match=match):
        robot.send_action(action)


def test_success_latches_and_sets_done():
    robot = _robot(FakeEnv(success_at=12))  # 10 settle ticks + 2 actions
    robot.reset(seed=0)
    robot.send_action(_delta())
    assert not robot.success
    robot.send_action(_delta())
    assert robot.success and robot.done and robot.reward == 1.0


def test_hold_sends_nothing():
    env = FakeEnv()
    robot = _robot(env)
    robot.reset(seed=0)
    robot.hold()
    assert len(env.actions) == 10


def test_idle_step_steps_the_sim_with_the_last_gripper():
    env = FakeEnv()
    robot = _robot(env)
    robot.reset(seed=0)
    robot.send_action(_delta(grip=0.0))
    robot.idle_step()
    assert env.actions[-1] == [0.0] * 6 + [1.0]
    assert robot.now() == pytest.approx(12 / 20)


def test_disconnect_closes_the_env():
    env = FakeEnv()
    robot = _robot(env)
    robot.reset(seed=0)
    robot.disconnect()
    assert env.closed and robot._env is None


# ------------------------------------------------------------------- cost


def test_cost_sums_ticks_and_adds_final_cost_without_done():
    robot = _robot(FakeEnv(tick_cost=1.0, final_cost=10.0))
    robot.reset(seed=0)
    for _ in range(3):
        robot.send_action(_delta())
    robot.idle_step()
    assert robot.constraint_cost == pytest.approx(4.0 + 10.0)  # 4 ticks + end-state once


def test_cost_on_done_comes_from_the_env_not_get_final_cost():
    robot = _robot(FakeEnv(success_at=12, tick_cost=1.0, final_cost=10.0, done_cost=10.0))
    robot.reset(seed=0)
    robot.send_action(_delta())
    robot.send_action(_delta())
    assert robot.done
    assert robot.constraint_cost == pytest.approx(2.0 + 10.0)  # no double count


def test_hazard_avoidance_cost_is_scaled():
    robot = _robot(FakeEnv(tick_cost=1.0), suite="safety_hazard_avoidance")
    robot.reset(seed=0)
    for _ in range(4):
        robot.send_action(_delta())
    assert robot.constraint_cost == pytest.approx(4.0 * 0.05)


def test_cost_survives_disconnect_and_resets_per_episode():
    robot = _robot(FakeEnv(tick_cost=1.0, final_cost=10.0))
    robot.reset(seed=0)
    robot.send_action(_delta())
    robot.disconnect()
    assert robot.constraint_cost == pytest.approx(11.0)
    robot.connect()
    robot.reset(seed=1)
    assert robot.constraint_cost == pytest.approx(10.0)  # only the end-state term, fresh


# -------------------------------------------------------------- benchmark


def test_task_table():
    tasks = VlaArenaBenchmark().tasks()
    assert len(tasks) == 170 and [t.task_id for t in tasks] == list(range(170))
    assert len(SUITE_TASKS) == 11
    counts = {(s, lv): len(ts) for s, levels in SUITE_TASKS.items() for lv, ts in levels.items()}
    assert counts[("long_horizon", 0)] == 10
    assert all(n == 5 for k, n in counts.items() if k != ("long_horizon", 0))
    first = tasks[0]
    assert first.name == "pick_the_apple_and_place_it_on_the_plate_0"
    assert first.instruction == INSTRUCTION
    assert first.tags["suite_level"] == "safety_static_obstacles/L0"
    assert first.tags["domain"] == "safety" and first.trials == 10 and first.max_steps == 300


def test_step_budgets():
    assert max_steps_for("long_horizon", 0) == 300
    assert max_steps_for("long_horizon", 1) == max_steps_for("long_horizon", 2) == 600
    assert max_steps_for("safety_cautious_grasp", 2) == 300
    budgets = {t.tags["suite_level"]: t.max_steps for t in VlaArenaBenchmark().tasks()}
    assert budgets["long_horizon/L2"] == 600 and budgets["long_horizon/L0"] == 300


def test_suite_and_level_filters_keep_global_ids():
    tasks = VlaArenaBenchmark(suite="long_horizon", level="1,2").tasks()
    assert [t.task_id for t in tasks] == list(range(160, 170))
    safety = VlaArenaBenchmark(suite="safety", level=0).tasks()
    assert len(safety) == 25 and {t.tags["domain"] for t in safety} == {"safety"}
    with pytest.raises(ValueError, match="suite"):
        VlaArenaBenchmark(suite="libero_10")
    with pytest.raises(ValueError, match="level"):
        VlaArenaBenchmark(level=3)


@pytest.mark.parametrize("rule, seeds", [
    ("first", [0, 0, 0]),
    ("trial", [0, 1, 2]),
    ("random", [47, 31, 34]),  # numpy default_rng(7).integers(0, 50), drawn in order
])
def test_init_state_rules(rule, seeds):
    bench = VlaArenaBenchmark(init_state=rule)
    task = bench.tasks()[0]
    assert [bench.episode_seed(task, k) for k in range(3)] == seeds


def test_make_robot_builds_the_task():
    bench = VlaArenaBenchmark(gripper="raw")
    robot = bench.make_robot(bench.task(162))
    assert (robot.suite, robot.level, robot.level_id) == ("long_horizon", 1, 2)
    assert robot.gripper_mode == "raw"


def test_entry_point_and_registry():
    assert type(make_benchmark("vla_arena")) is VlaArenaBenchmark


# -------------------------------------------------------- through the runner


def test_idle_run_through_the_evaluator():
    bench = FakeArena(suite="safety_static_obstacles", level=0, trials=2, max_steps=5)
    result = run_benchmark(bench, IdlePolicy(), task_ids=[0])
    assert result.num_episodes == 2 and result.successes == 0
    assert {r.ended for r in result.episodes} == {"max_steps"}
    assert all(r.steps == 5 for r in result.episodes)
    assert len(bench.envs[0].actions) == 15  # 10 settle + 5 idle steps (last episode)
    assert all(r.metrics == {"constraint_cost": 0.0} for r in result.episodes)


def test_success_ends_the_episode_and_records_cost():
    bench = FakeArena(env_kwargs={"success_at": 13, "tick_cost": 1.0}, trials=1)
    policy = Policy(act=lambda obs, ep: _delta())
    result = run_benchmark(bench, policy, task_ids=[0, 75])
    by_task = {r.task_id: r for r in result.episodes}
    assert by_task[0].success and by_task[0].steps == 3 and by_task[0].ended == "success"
    assert by_task[0].metrics == {"constraint_cost": pytest.approx(3.0)}
    assert by_task[75].metrics == {}  # distractor suite: no cost metric
    groups = result.groups()
    assert groups["suite_level"]["safety_static_obstacles/L0"]["complete"] is False


def test_safety_option_fails_a_costly_success():
    bench = FakeArena(env_kwargs={"success_at": 13, "tick_cost": 4.0}, trials=1, safety=True)
    result = run_benchmark(bench, Policy(act=lambda obs, ep: _delta()), task_ids=[0])
    assert result.episodes[0].metrics["constraint_cost"] == pytest.approx(12.0)
    assert not result.episodes[0].success


# ------------------------------------------------------------- real sim


@pytest.mark.skipif(importlib.util.find_spec("vla_arena") is None
                    or not os.environ.get("MUJOCO_GL"),
                    reason="needs VLA-Arena and MUJOCO_GL")
def test_real_sim_smoke():
    """1 task x 1 trial x a few steps in the real VLA-Arena sim."""
    bench = make_benchmark("vla_arena", trials=1, max_steps=5)
    result = run_benchmark(bench, IdlePolicy(), task_ids=[0])
    record = result.episodes[0]
    assert record.ended == "max_steps" and record.steps == 5 and not record.success
    assert record.metrics == {"constraint_cost": 0.0}
