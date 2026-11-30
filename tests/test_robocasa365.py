"""RoboCasa365 benchmark and driver, against a fake env (no robocasa needed).

The last test runs the real simulator and is skipped when robocasa is missing.
"""

import importlib.util
import os
import subprocess
import sys

import numpy as np
import pytest
from hirobot import Action, ControlMode

from hibench import IdlePolicy, Policy, run_benchmark
from hibench.benchmarks.robocasa365 import (
    CAMERAS,
    TASKS,
    TRIALS,
    RoboCasa365Benchmark,
    RoboCasa365Robot,
)

STATE_DIMS = {
    "state.end_effector_position_relative": 3,
    "state.end_effector_rotation_relative": 4,
    "state.base_position": 3,
    "state.base_rotation": 4,
    "state.gripper_qpos": 2,
}
LANG = "Open the drawer."


class FakeEnv:
    """RoboCasaGymEnv's interface: grouped state, three ego images, an instruction.

    The scene (here the base position) is drawn at construction from ``seed``, so a
    fresh env built with the same seed reproduces it, like robocasa. ``step`` moves
    the gripper-qpos toward ``goal`` to let a policy reach success; success latches
    once ``gripper_qpos[0] >= goal``.
    """

    def __init__(self, seed=None, goal=10.0, fail_at=None):
        self.seed = seed
        self.goal = goal
        self.fail_at = fail_at
        self.steps = 0
        self.actions = []
        self.resets = []
        self.closed = False
        rng = np.random.default_rng(0 if seed is None else seed)
        self._base = rng.uniform(-1, 1, 3)
        self.unwrapped = self
        self.env = self  # unwrapped.env chain, unused by the driver here

    def _obs(self):
        obs = {}
        obs["state.end_effector_position_relative"] = np.zeros(3, np.float32)
        obs["state.end_effector_rotation_relative"] = np.array([0, 0, 0, 1], np.float32)
        obs["state.base_position"] = self._base.astype(np.float32)
        obs["state.base_rotation"] = np.array([0, 0, 0, 1], np.float32)
        obs["state.gripper_qpos"] = self._grip.astype(np.float32)
        for _name, key in CAMERAS:
            obs[key] = np.full((256, 256, 3), 7, np.uint8)
        obs["annotation.human.task_description"] = LANG
        return obs

    def reset(self, seed=None, options=None):
        self.resets.append(seed)
        self.steps = 0
        self._grip = np.array([0.02, -0.02])
        return self._obs(), {"success": False}

    def step(self, action):
        self.steps += 1
        if self.fail_at is not None and self.steps >= self.fail_at:
            raise RuntimeError("MuJoCo Warning: Nan, Inf or huge value in QACC")
        assert sorted(action) == sorted(
            ["action.end_effector_position", "action.end_effector_rotation",
             "action.gripper_close", "action.base_motion", "action.control_mode"])
        assert action["action.end_effector_position"].shape == (3,)
        assert action["action.end_effector_rotation"].shape == (3,)
        assert action["action.base_motion"].shape == (4,)
        self.actions.append({k: np.array(v) for k, v in action.items()})
        # gripper_close drives finger 0 toward goal, so a policy can latch success.
        self._grip = np.array([float(action["action.gripper_close"][0]), -0.02])
        reward = float(self._grip[0] >= self.goal)
        return self._obs(), reward, False, False, {"success": reward > 0}

    def close(self):
        self.closed = True


def make_driver(split="pretrain", gripper="openness", **env_kw):
    """A driver from the benchmark's config, with ``_make_env`` replaced by FakeEnv."""
    bench = RoboCasa365Benchmark(split=split, gripper=gripper)
    robot = bench.make_robot(bench.tasks()[6])  # OpenDrawer
    envs = []

    def make(seed):
        envs.append(FakeEnv(seed=seed, **env_kw))
        return envs[-1]

    robot._make_env = make
    return robot, envs


class FakeBenchmark(RoboCasa365Benchmark):
    """The real protocol, but every robot it builds drives a FakeEnv."""

    def make_robot(self, task):
        robot = super().make_robot(task)
        robot._make_env = lambda seed: FakeEnv(seed=seed, goal=10.0)
        return robot


# ------------------------------------------------------------------ protocol


def test_tasks_and_defaults():
    bench = RoboCasa365Benchmark()
    tasks = bench.tasks()
    assert len(tasks) == 50 == len(TASKS)
    assert [t.task_id for t in tasks] == list(range(50))
    assert all(t.trials == TRIALS == 50 for t in tasks)
    splits = [t.tags["split"] for t in tasks]
    assert splits.count("atomic_seen") == 18
    assert splits.count("composite_seen") == 16
    assert splits.count("composite_unseen") == 16
    assert all(t.tags["scale"] == "L4" for t in tasks)
    assert tasks[0].tags["interface"] == "cartesian_delta+base_velocity"
    assert tasks[6].name == "OpenDrawer" and tasks[6].max_steps == 750
    assert bench.episode_seed(tasks[3], 7) == 7
    assert bench.stop_on_success and bench.version == 1
    assert bench.report_groups == ("split",)


def test_task_subset_by_name_keeps_ids():
    bench = RoboCasa365Benchmark(task_names="OpenDrawer, WeighIngredients")
    assert [(t.task_id, t.name) for t in bench.tasks()] == [
        (6, "OpenDrawer"), (49, "WeighIngredients")]
    with pytest.raises(ValueError, match="unknown RoboCasa365 task"):
        RoboCasa365Benchmark(task_names="NoSuchTask")
    with pytest.raises(ValueError, match="split"):
        RoboCasa365Benchmark(split="bogus")
    with pytest.raises(ValueError, match="gripper"):
        RoboCasa365Benchmark(gripper="bogus")


def test_max_steps_override():
    bench = RoboCasa365Benchmark(max_steps=42, trials=3)
    tasks = bench.tasks()
    assert all(t.max_steps == 42 and t.trials == 3 for t in tasks)


def test_make_robot_from_config():
    bench = RoboCasa365Benchmark()
    robot = bench.make_robot(bench.tasks()[6])
    assert isinstance(robot, RoboCasa365Robot)
    assert robot.task_name == "OpenDrawer" and robot.split == "pretrain"
    emb = robot.embodiment
    assert emb.num_dofs == 0 and emb.control_hz == 20 and emb.floating_base
    assert [c.name for c in emb.cameras] == ["agentview_left", "agentview_right", "wrist"]
    assert emb.end_effectors[0].name == "eef" and emb.end_effectors[0].has_gripper
    assert robot.simulated and robot.action_modes == (ControlMode.CARTESIAN_DELTA,)


# -------------------------------------------------------------------- driver


def test_observation_mapping():
    robot, _envs = make_driver()
    robot.connect()
    robot.reset(3)
    obs = robot.get_observation()
    # 15-D proprioception = concatenated state keys, in the openpi order.
    assert obs.joint_pos.shape == (sum(STATE_DIMS.values()),) == (16,)
    np.testing.assert_allclose(obs.joint_pos, obs.extra["state"])
    np.testing.assert_allclose(obs.ee_poses["eef"], [0, 0, 0, 0, 0, 0, 1], atol=1e-6)
    np.testing.assert_allclose(obs.base_orientation, [0, 0, 0, 1], atol=1e-6)
    # gripper_qpos [0.02, -0.02] -> opening = mean(|.|)/0.04 = 0.5
    assert obs.gripper["eef"] == pytest.approx(0.5)
    assert set(obs.images) == {"agentview_left", "agentview_right", "wrist"}
    assert obs.images["agentview_left"].shape == (256, 256, 3)
    assert obs.images["agentview_left"].dtype == np.uint8
    assert obs.instruction == robot.instruction == LANG == obs.extra["lang"]
    assert robot.now() == 0.0


def test_action_mapping_splits_arm_base_gripper():
    robot, envs = make_driver()
    robot.connect()
    robot.reset(0)
    delta = np.arange(6, dtype=float) / 10
    robot.send_action(Action(
        mode=ControlMode.CARTESIAN_DELTA,
        ee_targets={"eef": delta},
        gripper={"eef": 1.0},  # fully open -> gripper_close 0.0
        base_velocity=np.array([0.1, -0.2, 0.3]),
        extra={"torso": 0.5, "control_mode": 1.0},
    ))
    sent = envs[0].actions[-1]
    np.testing.assert_allclose(sent["action.end_effector_position"], delta[:3])
    np.testing.assert_allclose(sent["action.end_effector_rotation"], delta[3:6])
    np.testing.assert_allclose(sent["action.gripper_close"], [0.0])  # open
    np.testing.assert_allclose(sent["action.base_motion"], [0.1, -0.2, 0.3, 0.5])
    np.testing.assert_allclose(sent["action.control_mode"], [1.0])
    assert robot.now() == pytest.approx(1 / 20)
    # A closed gripper maps to gripper_close 1.0.
    robot.send_action(Action(mode=ControlMode.CARTESIAN_DELTA,
                             ee_targets={"eef": np.zeros(6)}, gripper={"eef": 0.0}))
    np.testing.assert_allclose(envs[0].actions[-1]["action.gripper_close"], [1.0])


def test_action_validation():
    robot, _ = make_driver()
    robot.connect()
    robot.reset(0)
    with pytest.raises(ValueError, match="CARTESIAN_DELTA"):
        robot._send_action(Action(mode=ControlMode.POSITION, joint_target=np.zeros(0)))
    with pytest.raises(ValueError, match="ee_targets"):
        robot._send_action(Action(mode=ControlMode.CARTESIAN_DELTA, gripper={"eef": 1.0}))
    with pytest.raises(ValueError, match="gripper"):
        robot._send_action(Action(mode=ControlMode.CARTESIAN_DELTA,
                                  ee_targets={"eef": np.zeros(6)}))
    with pytest.raises(ValueError, match="7 dims, expected 6"):
        robot._send_action(Action(mode=ControlMode.CARTESIAN_DELTA,
                                  ee_targets={"eef": np.zeros(7)}, gripper={"eef": 1.0}))


def test_seed_fixes_the_scene():
    robot, envs = make_driver()
    robot.connect()
    robot.reset(5)
    a = robot.get_observation().base_position
    robot.reset(9)
    b = robot.get_observation().base_position
    robot.reset(5)
    c = robot.get_observation().base_position
    np.testing.assert_array_equal(a, c)
    assert not np.allclose(a, b)
    # One fresh env per episode, each seeded with the trial seed.
    assert [e.seed for e in envs] == [5, 9, 5]
    assert len(envs) == 3 and envs[0].closed
    # A fresh driver (another worker, a resumed run) draws the same scene.
    other, _ = make_driver()
    other.connect()
    other.reset(5)
    np.testing.assert_array_equal(other.get_observation().base_position, a)


def test_success_latches_and_reward():
    robot, _ = make_driver(goal=0.5)
    robot.connect()
    robot.reset(0)
    assert not robot.success and not robot.done
    close = Action(mode=ControlMode.CARTESIAN_DELTA,
                   ee_targets={"eef": np.zeros(6)}, gripper={"eef": 0.0})  # close -> 1.0 >= 0.5
    robot.send_action(close)
    assert robot.success and robot.reward == 1.0 and not robot.done
    robot.send_action(Action(mode=ControlMode.CARTESIAN_DELTA,
                             ee_targets={"eef": np.zeros(6)}, gripper={"eef": 1.0}))  # open
    assert robot.success and robot.reward == 0.0  # latched
    robot.reset(0)
    assert not robot.success


def test_hold_and_idle_step():
    robot, envs = make_driver()
    robot.connect()
    robot.reset(1)
    robot.idle_step()  # zero delta, gripper open
    assert robot.now() == pytest.approx(1 / 20)
    last = envs[0].actions[-1]
    np.testing.assert_allclose(last["action.end_effector_position"], np.zeros(3))
    np.testing.assert_allclose(last["action.gripper_close"], [0.0])  # default open
    # After a close command, hold()/idle repeat the last gripper command.
    robot.send_action(Action(mode=ControlMode.CARTESIAN_DELTA,
                             ee_targets={"eef": np.zeros(6)}, gripper={"eef": 0.0}))
    robot.hold()
    robot.idle_step()
    np.testing.assert_allclose(envs[0].actions[-1]["action.gripper_close"], [1.0])
    np.testing.assert_allclose(envs[0].actions[-1]["action.end_effector_position"], np.zeros(3))
    assert robot.now() == pytest.approx(4 / 20)  # one action + hold + two idle ticks


def test_sim_fault_ends_the_episode_and_rebuilds():
    robot, envs = make_driver(fail_at=2)
    robot.connect()
    robot.reset(0)
    act = Action(mode=ControlMode.CARTESIAN_DELTA,
                 ee_targets={"eef": np.zeros(6)}, gripper={"eef": 1.0})
    robot.send_action(act)
    robot.send_action(act)
    assert robot.done and not robot.success and "QACC" in robot.sim_fault
    assert robot.fault is not None
    robot.reset(0)
    assert len(envs) == 2 and envs[0].closed and robot.sim_fault is None
    assert robot.fault is None and not robot.done


def test_disconnect_closes_env():
    robot, envs = make_driver()
    robot.connect()
    robot.reset(0)
    robot.disconnect()
    assert envs[0].closed
    with pytest.raises(RuntimeError):
        robot.get_observation()


# ---------------------------------------------------------------- end to end


def test_run_benchmark_idle_through_evaluator():
    bench = FakeBenchmark(trials=2, max_steps=5, task_names="OpenDrawer,CloseFridge")
    result = run_benchmark(bench, IdlePolicy())
    assert [t.task_id for t in result.tasks] == [1, 6]  # CloseFridge=1, OpenDrawer=6
    assert len(result.episodes) == 4
    for rec in result.episodes:
        assert rec.ended == "max_steps" and rec.steps == 5 and not rec.success
        assert rec.seed == rec.trial and rec.sim_s == pytest.approx(5 / 20)
        assert rec.metrics == {"sim_fault": 0.0}


def test_run_benchmark_stops_on_success():
    def act(obs, episode):
        return Action(mode=ControlMode.CARTESIAN_DELTA,
                      ee_targets={"eef": np.zeros(6)}, gripper={"eef": 0.0})

    class Reach(FakeBenchmark):
        def make_robot(self, task):
            robot = RoboCasa365Benchmark.make_robot(self, task)
            robot._make_env = lambda seed: FakeEnv(seed=seed, goal=0.5)
            return robot

    result = run_benchmark(Reach(trials=1, task_names="OpenDrawer"), Policy(act=act))
    rec = result.episodes[0]
    assert rec.success and rec.ended == "success" and rec.steps == 1


def test_create_env_without_robocasa_fails_cleanly(monkeypatch):
    monkeypatch.setitem(sys.modules, "robocasa", None)
    with pytest.raises(ImportError, match=r"hibench\[robocasa365\].*docs/benchmarks/robocasa365.md"):
        RoboCasa365Robot("OpenDrawer")._make_env(0)


def test_import_needs_no_simulator():
    code = ("import sys, hibench.benchmarks.robocasa365 as m; m.RoboCasa365Benchmark().tasks(); "
            "bad = [x for x in ('robocasa', 'robosuite', 'gymnasium', 'mujoco', 'torch') "
            "if x in sys.modules]; assert not bad, bad")
    subprocess.run([sys.executable, "-c", code], check=True,
                   env={**os.environ, "PYTHONPATH": os.pathsep.join(sys.path)})


# ------------------------------------------------------------------ real sim


@pytest.mark.skipif(importlib.util.find_spec("robocasa") is None,
                    reason="robocasa not installed")
def test_real_sim_smoke():
    os.environ.setdefault("MUJOCO_GL", "egl")
    bench = RoboCasa365Benchmark(trials=2, max_steps=3, task_names="OpenDrawer")
    result = run_benchmark(bench, IdlePolicy())
    assert [r.ended for r in result.episodes] == ["max_steps", "max_steps"]
    robot = bench.make_robot(bench.tasks()[0])
    robot.connect()
    try:
        robot.reset(4)
        a = robot.get_observation()
        robot.reset(4)
        b = robot.get_observation()
        np.testing.assert_array_equal(a.base_position, b.base_position)
        assert a.instruction
        assert a.images["agentview_left"].shape == (256, 256, 3)
        assert a.joint_pos.shape == (16,)
    finally:
        robot.disconnect()
