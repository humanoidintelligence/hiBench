"""LIBERO benchmark and driver, against a fake env (no LIBERO needed), plus one real-sim smoke test."""

from __future__ import annotations

import os
import sys

import numpy as np
import pytest
from hirobot import Action, ControlMode

from hibench import IdlePolicy, Policy, make_benchmark, run_benchmark
from hibench.benchmarks.libero import (
    MAX_STEPS,
    NOOP_ACTION,
    LiberoBenchmark,
    LiberoRobot,
    quat2axisangle,
    to_libero_gripper,
)
from hibench.benchmarks.libero.tasks import SUITE_TASKS

INSTRUCTION = "put the black bowl on the plate"


class FakeEnv:
    """robosuite-style obs dict; ``done`` (= success in LIBERO) after ``success_at`` steps."""

    def __init__(self, success_at=None):
        self.success_at = success_at
        self.actions = []
        self.seeds = []
        self.init_states = []
        self.closed = False

    def _obs(self):
        n = len(self.actions)
        img = np.arange(256 * 256 * 3, dtype=np.uint32).reshape(256, 256, 3).astype(np.uint8)
        return {
            "robot0_eef_pos": np.array([0.1, 0.2, 0.3]) + n,
            "robot0_eef_quat": np.array([0.0, 0.0, 0.0, 1.0]),  # identity -> zero axis-angle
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
        return self._obs(), float(done), done, {}

    def close(self):
        self.closed = True


def _fake(robot, env, n_states=50):
    def create():
        robot.instruction = INSTRUCTION
        robot._init_states = [f"state{i}" for i in range(n_states)]
        return env

    robot._create_env = create
    return robot


def _robot(env, n_states=50, **kwargs):
    robot = _fake(LiberoRobot(**kwargs), env, n_states)
    robot.connect()
    return robot


def _delta(dx=0.01, grip=1.0, key="eef"):
    return Action(mode=ControlMode.CARTESIAN_DELTA,
                  ee_targets={"eef": np.array([dx, 0, 0, 0, 0, 0.02])}, gripper={key: grip})


class FakeLibero(LiberoBenchmark):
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


def test_embodiment_and_budget():
    robot = LiberoRobot(suite="libero_10", task_id=3)
    assert robot.embodiment.num_dofs == 7 and robot.embodiment.control_hz == 20
    assert [c.name for c in robot.embodiment.cameras] == ["agentview", "wrist"]
    assert robot.simulated and robot.action_modes == (ControlMode.CARTESIAN_DELTA,)
    assert MAX_STEPS["libero_10"] == 520


@pytest.mark.parametrize("gripper, convention", [("openness", "0 to 1, 0 closed and 1 open"),
                                                 ("raw", "-1 to 1, -1 open and +1 closed")])
def test_cartesian_delta_units_reach_describe_robot(gripper, convention):
    """The agent is told the delta is normalised and clipped, and in which units."""
    from hirobot.mcp import McpSettings
    from hirobot.mcp.tools import RobotTools

    robot = LiberoRobot(gripper=gripper)
    info = robot.embodiment.action_mode_info["cartesian_delta"]
    assert info.range == (-1.0, 1.0) and info.clipped is True
    assert "0.0126 m" in info.units and "rad" in info.units and "not metres" in info.units
    assert "+z up" in info.frame
    assert "clipped" in info.notes and convention in info.notes
    assert "Every action must carry gripper['eef']" in info.notes
    with RobotTools(robot, McpSettings(tools=("observe", "act"))) as tools:
        described = tools.call("describe_robot").data
    assert described["action_mode_info"]["cartesian_delta"]["range"] == [-1.0, 1.0]
    assert described["action_mode_info"]["cartesian_delta"]["notes"] == info.notes


def test_registered_as_hirobot_body():
    from hirobot.loading.registry import get_body

    assert get_body("libero") is LiberoRobot


def test_connect_without_libero_fails_cleanly(monkeypatch):
    monkeypatch.setitem(sys.modules, "libero", None)
    with pytest.raises(ImportError, match=r"hibench\[libero\].*docs/benchmarks/libero.md"):
        LiberoRobot().connect()


def test_quat2axisangle_matches_robosuite():
    np.testing.assert_allclose(quat2axisangle([0, 0, 0, 1]), 0.0)
    q = [0, 0, np.sin(np.pi / 4), np.cos(np.pi / 4)]  # 90 degrees about z
    np.testing.assert_allclose(quat2axisangle(q), [0, 0, np.pi / 2], atol=1e-12)
    quat = np.array([0, 0, 0, 1.5])
    quat2axisangle(quat)
    assert quat[3] == 1.5  # input not clipped in place


def test_reset_seeds_env_restores_init_state_and_settles():
    env = FakeEnv()
    robot = _robot(env)
    robot.reset(seed=53)
    assert env.seeds == [7]
    assert env.init_states == ["state3"]  # episode 53 -> init state 53 % 50
    assert env.actions == [NOOP_ACTION] * 10
    assert not robot.success and not robot.done and robot.reward == 0.0
    assert robot.now() == pytest.approx(10 / 20)  # settle ticks are simulated time


@pytest.mark.parametrize("seed, state", [(None, "state0"), (0, "state0"), (49, "state49"),
                                         (50, "state0"), (107, "state7")])
def test_seed_maps_to_init_state(seed, state):
    env = FakeEnv()
    robot = _robot(env)
    robot.reset(seed)
    assert env.init_states == [state]


def test_observation_layout_matches_openpi_client():
    env = FakeEnv()
    robot = _robot(env)
    robot.reset(seed=0)
    obs = robot.get_observation()
    # The 10 settle steps moved the fake eef by +10.
    np.testing.assert_allclose(obs.joint_pos, [10.1, 10.2, 10.3, 0, 0, 0, 0.04, -0.04], rtol=1e-6)
    assert obs.joint_pos.dtype == np.float32
    np.testing.assert_allclose(obs.ee_poses["eef"], [10.1, 10.2, 10.3, 0, 0, 0, 1], rtol=1e-6)
    assert obs.gripper["eef"] == pytest.approx(1.0)  # fingers at 0.04 m: fully open
    raw = env._obs()["agentview_image"]
    np.testing.assert_array_equal(obs.images["agentview"], raw[::-1, ::-1])
    np.testing.assert_array_equal(obs.images["wrist"], (raw + 1)[::-1, ::-1])
    assert obs.images["agentview"].flags["C_CONTIGUOUS"]
    assert obs.instruction == INSTRUCTION
    np.testing.assert_array_equal(obs.extra["arm_joint_pos"], np.arange(7))


@pytest.mark.parametrize("opening, libero", [(1.0, -1.0), (0.0, 1.0), (0.5, 0.0), (0.25, 0.5)])
def test_gripper_openness_is_converted(opening, libero):
    assert to_libero_gripper(opening, "openness") == pytest.approx(libero)
    env = FakeEnv()
    robot = _robot(env)
    robot.reset(seed=0)
    robot.send_action(_delta(dx=0.5, grip=opening))
    assert env.actions[-1] == pytest.approx([0.5, 0, 0, 0, 0, 0.02, libero])


@pytest.mark.parametrize("value", [-1.0, 1.0, 0.3])
def test_gripper_raw_passes_through(value):
    assert to_libero_gripper(value, "raw") == value
    env = FakeEnv()
    robot = _robot(env, gripper="raw")
    robot.reset(seed=0)
    robot.send_action(_delta(grip=value))
    assert env.actions[-1][-1] == pytest.approx(value)


def test_gripper_key_is_not_the_end_effector():
    env = FakeEnv()
    robot = _robot(env)
    robot.reset(seed=0)
    with pytest.raises(ValueError, match=r"gripper\['eef'\]"):
        robot.send_action(_delta(grip=0.0, key="gripper"))
    assert len(env.actions) == 10  # only the settle steps


def test_unknown_gripper_mode_is_refused():
    with pytest.raises(ValueError, match="gripper"):
        LiberoRobot(gripper="inverted")
    with pytest.raises(ValueError, match="gripper"):
        LiberoBenchmark(gripper="inverted")
    with pytest.raises(ValueError, match="gripper"):
        LiberoRobot(gripper="legacy")


@pytest.mark.parametrize("action, match", [
    (Action(mode=ControlMode.POSITION, joint_target=np.zeros(7)), "CARTESIAN_DELTA"),
    (Action(mode=ControlMode.CARTESIAN_DELTA, ee_targets={"eef": np.zeros(6)}), "gripper"),
    (Action(mode=ControlMode.CARTESIAN_DELTA, gripper={"eef": 1.0}), "ee_targets"),
    (Action(mode=ControlMode.CARTESIAN_DELTA, ee_targets={"eef": np.zeros(7)},
            gripper={"eef": 0.0}), "expected 6"),
])
def test_bad_actions_are_rejected(action, match):
    env = FakeEnv()
    robot = _robot(env)
    robot.reset(seed=0)
    with pytest.raises(ValueError, match=match):
        robot.send_action(action)
    assert len(env.actions) == 10  # only the settle steps


def test_success_latches_and_sets_done():
    env = FakeEnv(success_at=12)  # 10 settle steps + 2 actions
    robot = _robot(env)
    robot.reset(seed=0)
    robot.send_action(_delta())
    assert not robot.success and not robot.done
    robot.send_action(_delta())
    assert robot.success and robot.done and robot.reward == 1.0
    robot.reset(seed=1)
    assert not robot.success and not robot.done


def test_hold_sends_nothing():
    env = FakeEnv()
    robot = _robot(env)
    robot.reset(seed=0)
    robot.hold()
    assert len(env.actions) == 10
    LiberoRobot().hold()  # nor needs an env


def test_idle_step_steps_the_sim_with_the_last_gripper():
    env = FakeEnv()
    robot = _robot(env)
    robot.reset(seed=0)
    robot.idle_step()
    assert env.actions[-1] == [0.0] * 6 + [-1.0]  # still open after the settle steps
    robot.send_action(_delta(grip=0.0))  # close
    robot.idle_step()
    assert env.actions[-1] == [0.0] * 6 + [1.0]
    assert len(env.actions) == 13
    assert robot.now() == pytest.approx(13 / 20)


def test_disconnect_closes_the_env():
    env = FakeEnv()
    robot = _robot(env)
    robot.reset(seed=0)
    robot.disconnect()
    assert env.closed


# --------------------------------------------------------------- benchmark


@pytest.mark.parametrize("suite, n", [("libero_spatial", 10), ("libero_object", 10),
                                      ("libero_goal", 10), ("libero_10", 10),
                                      ("libero_90", 90)])
def test_tasks_per_suite(suite, n):
    tasks = make_benchmark("libero", suite=suite).tasks()
    assert len(tasks) == n and [t.task_id for t in tasks] == list(range(n))
    assert all(t.trials == 50 and t.max_steps == MAX_STEPS[suite] for t in tasks)
    assert all(t.tags == {"suite": suite, "scale": "L2", "interface": "cartesian_delta"} and t.instruction for t in tasks)


def test_task_instructions_and_defaults():
    bench = make_benchmark("libero")
    assert isinstance(bench, LiberoBenchmark) and bench.suite == "libero_spatial"
    t0 = bench.task(0)
    assert t0.instruction == ("pick up the black bowl between the plate and the ramekin and "
                              "place it on the plate")
    t = make_benchmark("libero", suite="libero_90").task(0)
    assert t.name == "KITCHEN_SCENE10_close_the_top_drawer_of_the_cabinet"
    assert t.instruction == "close the top drawer of the cabinet"  # SCENE prefix stripped
    assert sum(len(v) for v in SUITE_TASKS.values()) == 130


def test_options_override_protocol():
    bench = make_benchmark("libero", suite="libero_goal", trials=3, max_steps=17)
    assert {(t.trials, t.max_steps) for t in bench.tasks()} == {(3, 17)}
    with pytest.raises(ValueError, match="suite"):
        make_benchmark("libero", suite="libero_100")


def test_episode_seed_is_the_trial_index():
    bench = make_benchmark("libero")
    assert [bench.episode_seed(bench.task(4), k) for k in (0, 1, 49, 50)] == [0, 1, 49, 50]


def test_make_robot_builds_the_task():
    robot = make_benchmark("libero", suite="libero_object", gripper="raw").make_robot(
        LiberoBenchmark(suite="libero_object").task(6))
    assert (robot.suite, robot.task_id, robot.gripper_mode) == ("libero_object", 6, "raw")
    assert robot._env is None  # nothing built until connect


def test_idle_run_through_the_evaluator():
    bench = FakeLibero(trials=3, max_steps=5)
    result = run_benchmark(bench, IdlePolicy(), task_ids=[0, 2])
    assert result.benchmark == "libero" and result.num_episodes == 6
    assert result.success_rate == 0.0
    assert all(e.ended == "max_steps" and e.steps == 5 for e in result.episodes)
    assert [e.seed for e in result.episodes] == [0, 1, 2, 0, 1, 2]
    env = bench.envs[0]  # one env per task, reused across its trials
    assert env.seeds == [7, 7, 7] and env.init_states == ["state0", "state1", "state2"]
    assert env.actions == [NOOP_ACTION] * 10 + [[0.0] * 6 + [-1.0]] * 5  # last trial
    assert all(e.closed for e in bench.envs)  # the evaluator disconnects at the end of a task


def test_success_ends_the_episode_through_the_evaluator():
    bench = FakeLibero(success_at=13, trials=2)  # third action of each trial succeeds

    def act(obs, episode):
        return _delta(grip=1.0)

    result = run_benchmark(bench, Policy(act), task_ids=[1])
    assert result.success_rate == 1.0
    assert [(e.ended, e.steps) for e in result.episodes] == [("success", 3), ("success", 3)]


# --------------------------------------------------------------- real sim


def _have_libero():
    try:
        import libero.libero  # noqa: F401
    except ImportError:
        return False
    return True


@pytest.mark.skipif(not os.environ.get("LIBERO_CONFIG_PATH") and
                    not os.path.exists(os.path.expanduser("~/.libero/config.yaml")),
                    reason="LIBERO not configured (no LIBERO_CONFIG_PATH or ~/.libero)")
def test_real_sim_smoke():
    """1 task x 1 trial x a few steps in the real LIBERO sim (MUJOCO_GL=egl)."""
    if not _have_libero():
        pytest.skip("LIBERO is not installed")
    bench = make_benchmark("libero", suite="libero_spatial", trials=1, max_steps=4)
    seen = []

    def act(obs, episode):
        seen.append(obs)
        return _delta(dx=0.0, grip=1.0)  # stay put, gripper open

    result = run_benchmark(bench, Policy(act), task_ids=[0])
    assert [(e.ended, e.steps, e.seed) for e in result.episodes] == [("max_steps", 4, 0)]
    obs = seen[0]
    assert obs.images["agentview"].shape == (256, 256, 3) and obs.images["agentview"].any()
    assert obs.joint_pos.shape == (8,) and obs.instruction == bench.task(0).instruction
    assert 0.0 <= obs.gripper["eef"] <= 1.0
