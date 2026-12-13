"""BEHAVIOR benchmark and driver against a fake BatchedEvaluator backend (no OmniGibson needed)."""

from __future__ import annotations

import numpy as np
import pytest
from hirobot import Action, ControlMode

from hibench import IdlePolicy, Policy, run_benchmark
from hibench.benchmarks.behavior import (
    ACTION_DIM,
    DEFAULT_INSTANCES,
    JOINTS,
    PROPRIO_DIM,
    TASKS,
    BehaviorBenchmark,
    BehaviorRobot,
    behavior_embodiment,
    gripper_opening,
    instance_id,
    parse_instances,
    to_env_gripper,
)
from hibench.benchmarks.behavior.driver import A_BASE, A_GRIPPER, BASE_LIMITS, P


def _proprio() -> np.ndarray:
    p = np.zeros(PROPRIO_DIM)
    p[P["trunk_qpos"]] = [0.1, 0.2, 0.3, 0.4]
    p[P["arm_left_qpos"]] = np.arange(7) * 0.1
    p[P["arm_right_qpos"]] = -np.arange(7) * 0.1
    p[P["eef_left_pos"]] = [0.5, 0.2, 1.0]
    p[P["eef_left_quat"]] = [0, 0, 0, 1]
    p[P["eef_right_pos"]] = [0.5, -0.2, 1.0]
    p[P["eef_right_quat"]] = [0, 0, 0, 1]
    p[P["gripper_left_qpos"]] = [0.05, 0.05]   # open
    p[P["gripper_right_qpos"]] = [0.0, 0.0]    # closed
    return p


class FakeBackend:
    """Records 23-D commands; succeeds after ``success_at`` steps, truncates at ``limit``."""

    def __init__(self, robot, success_at=None, limit=1000):
        self.robot = robot
        self.success_at = success_at
        self.limit = limit
        self.resets: list[int] = []
        self.commands: list[np.ndarray] = []
        self.closed = False

    def connect(self):
        pass

    def _pack(self):
        n = len(self.commands)
        success = self.success_at is not None and n >= self.success_at
        return {"proprio": _proprio(), "base_position": np.array([1.0, 2.0, 0.0]),
                "base_orientation": np.array([0.0, 0.0, 0.0, 1.0]),
                "images": {"head": np.zeros((4, 4, 3), np.uint8)}, "depth": {},
                "obs": {"robot_r1::proprio": _proprio()}, "success": success,
                "terminated": success, "truncated": n >= self.limit}

    def reset(self, instance):
        self.resets.append(int(instance))
        self.commands.clear()
        return self._pack()

    def step(self, command):
        self.commands.append(np.asarray(command, np.float64).copy())
        return self._pack()

    def episode_metrics(self):
        done = self.success_at is not None and len(self.commands) >= self.success_at
        return {"q_score": {"final": 1.0 if done else 0.25},
                "time": {"normalized_time": 0.5},
                "normalized_agent_distance": {"base": 0.8, "left": 1.0, "right": 1.0}}

    def close(self):
        self.closed = True


def _robot(**kw) -> tuple[BehaviorRobot, dict]:
    made = {}

    def factory(robot):
        made["backend"] = FakeBackend(robot, **kw)
        return made["backend"]

    robot = BehaviorRobot("turning_on_radio", backend=factory)
    robot.connect()
    robot.reset(301)
    return robot, made


def test_task_table():
    assert len(TASKS) == 100 and len({t.name for t in TASKS}) == 100
    assert TASKS[0].name == "turning_on_radio"
    assert all(t.instruction for t in TASKS)
    assert sum(t.instruction_source == "instruction" for t in TASKS) == 50


def test_instance_ids():
    assert instance_id("public_test", 0) == 301
    assert instance_id("public_test", 19) == 320
    assert instance_id("hidden_test", 0) == 321
    assert instance_id("hidden_test", 19) == 340
    assert instance_id("train", 7) == 7
    with pytest.raises(ValueError):
        instance_id("public_test", 20)
    with pytest.raises(ValueError):
        instance_id("val", 0)


def test_parse_instances():
    assert parse_instances("0-9") == tuple(range(10))
    assert parse_instances("3,1,5-6,1") == (1, 3, 5, 6)
    assert parse_instances(4) == (4,)
    with pytest.raises(ValueError):
        parse_instances("5-2")


def test_embodiment():
    e = behavior_embodiment()
    assert [j.name for j in e.joints] == list(JOINTS) and len(JOINTS) == 18
    assert {c.name: (c.height, c.depth) for c in e.cameras} == {
        "head": (720, True), "left_wrist": (480, True), "right_wrist": (480, True)}
    assert all(c.height == 224 and not c.depth for c in behavior_embodiment("default").cameras)
    with pytest.raises(ValueError):
        behavior_embodiment("lowres")


def test_gripper_conversions():
    assert to_env_gripper(0.0, "openness") == -1.0
    assert to_env_gripper(1.0, "openness") == 1.0
    assert to_env_gripper(0.3, "raw") == 0.3
    assert gripper_opening(np.array([0.05, 0.05])) == 1.0
    assert gripper_opening(np.array([0.0, 0.0])) == 0.0


def test_observation():
    robot, made = _robot()
    assert made["backend"].resets == [301]
    obs = robot.get_observation()
    assert obs.joint_pos.shape == (18,)
    np.testing.assert_allclose(obs.joint_pos[:4], [0.1, 0.2, 0.3, 0.4], atol=1e-6)
    np.testing.assert_allclose(obs.joint_pos[4:11], np.arange(7) * 0.1, atol=1e-6)
    assert obs.gripper == {"left": 1.0, "right": 0.0}
    assert obs.ee_poses["left"].shape == (7,)
    assert obs.base_frame == "world"
    assert "robot_r1::proprio" in obs.extra["obs"]
    assert obs.instruction == "turning_on_radio"


def test_base_velocity_action_holds_unnamed_joints():
    robot, made = _robot()
    hold = robot._last.copy()
    robot.send_action(Action(mode=ControlMode.BASE_VELOCITY,
                             base_velocity=np.array([0.375, 0.0, -0.5]),
                             joint_names=["left_arm_joint2"], joint_target=np.array([0.9]),
                             gripper={"right": 1.0}))
    cmd = made["backend"].commands[-1]
    assert cmd.shape == (ACTION_DIM,)
    np.testing.assert_allclose(cmd[A_BASE], np.array([0.375, 0.0, -0.5]) / BASE_LIMITS)
    assert cmd[8] == pytest.approx(0.9)            # left_arm_joint2 -> action index 8
    assert cmd[A_GRIPPER["right"]] == 1.0          # openness 1 -> env +1 (open)
    assert cmd[A_GRIPPER["left"]] == hold[A_GRIPPER["left"]]
    unchanged = [i for i in range(3, ACTION_DIM) if i not in (8, A_GRIPPER["right"])]
    np.testing.assert_allclose(cmd[unchanged], hold[unchanged], atol=1e-6)
    # The base stops on the next action that does not move it.
    robot.send_action(Action(mode=ControlMode.BASE_VELOCITY, base_velocity=None))
    assert not np.any(made["backend"].commands[-1][A_BASE])
    assert made["backend"].commands[-1][8] == pytest.approx(0.9)


def test_position_action():
    robot, made = _robot()
    q = np.linspace(-1, 1, 18)
    robot.send_action(Action(mode=ControlMode.POSITION, joint_target=q))
    cmd = made["backend"].commands[-1]
    np.testing.assert_allclose(cmd[3:14], q[:11], atol=1e-6)
    np.testing.assert_allclose(cmd[15:22], q[11:], atol=1e-6)
    with pytest.raises(ValueError):
        robot.to_env_action(Action(mode=ControlMode.POSITION, joint_target=np.zeros(5)))
    with pytest.raises(ValueError):
        robot.to_env_action(Action(mode=ControlMode.CARTESIAN))


def test_success_and_done_latch():
    robot, _ = _robot(success_at=2)
    robot.idle_step()
    assert not robot.success and not robot.done
    robot.idle_step()
    assert robot.success and robot.done and robot.reward == 1.0
    assert robot.now() == pytest.approx(2 / 30)


def test_truncation_ends_episode():
    robot, _ = _robot(limit=3)
    for _ in range(3):
        robot.idle_step()
    assert robot.done and not robot.success


def test_reset_needs_instance():
    robot = BehaviorRobot("turning_on_radio", backend=lambda r: FakeBackend(r))
    robot.connect()
    with pytest.raises(ValueError):
        robot.reset(None)


def test_benchmark_protocol():
    b = BehaviorBenchmark()
    tasks = b.tasks()
    assert len(tasks) == 100
    t = tasks[0]
    assert t.trials == len(DEFAULT_INSTANCES) == 10 and t.max_steps == 0
    assert t.tags["scale"] == "L5" and t.tags["scene"] == "house_double_floor_lower"
    assert [b.episode_seed(t, k) for k in range(3)] == [301, 302, 303]
    hidden = BehaviorBenchmark(mode="hidden_test", instances="0,19")
    assert [hidden.episode_seed(t, k) for k in range(2)] == [321, 340]
    sub = BehaviorBenchmark(task_names="picking_up_trash", max_steps=50)
    assert [(x.name, x.max_steps) for x in sub.tasks()] == [("picking_up_trash", 50)]
    for bad in ({"mode": "val"}, {"instances": "25"}, {"wrapper": "x"},
                {"task_names": "nope"}, {"max_steps": 0}):
        with pytest.raises(ValueError):
            BehaviorBenchmark(**bad)


class _Patched(BehaviorBenchmark):
    def __init__(self, success_at=None, **options):
        super().__init__(**options)
        self.success_at = success_at
        self.backends = []

    def make_robot(self, task):
        def factory(robot):
            self.backends.append(FakeBackend(robot, success_at=self.success_at, limit=20))
            return self.backends[-1]
        return BehaviorRobot(task.name, instruction=task.instruction, backend=factory)


class _Mover(Policy):
    name = "mover"

    def rollout(self, robot, episode):
        robot.connect()
        robot.reset(episode.seed)
        while not robot.done:
            robot.send_action(Action(mode=ControlMode.BASE_VELOCITY,
                                     base_velocity=np.array([0.1, 0.0, 0.0])))
        robot.disconnect()


def test_run_benchmark_success_and_metrics():
    b = _Patched(success_at=3, task_names="turning_on_radio", instances="0-1")
    result = run_benchmark(b, _Mover())
    eps = result.tasks[0].records
    assert [e.seed for e in eps] == [301, 302]
    assert all(e.success and e.steps == 3 and e.ended == "success" for e in eps)
    # The last episode too: it is scored after the policy disconnects the body.
    for e in eps:
        assert e.metrics == {"q_score": 1.0, "normalized_time": 0.5,
                             "normalized_distance": 0.8}
    assert len(b.backends) == 1 and b.backends[0].resets == [301, 302]


def test_run_benchmark_env_truncation():
    b = _Patched(task_names="turning_on_radio", instances="3")
    result = run_benchmark(b, IdlePolicy())
    ep = result.tasks[0].records[0]
    assert not ep.success and ep.seed == 304
