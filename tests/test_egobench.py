"""EgoBench benchmark and driver against a fake Isaac backend (no Isaac Sim needed)."""

from __future__ import annotations

import random

import numpy as np
import pytest
from hirobot import Action, ControlMode

from hibench import IdlePolicy, Policy, run_benchmark
from hibench.benchmarks.egobench import (
    JOINTS,
    EgoBenchBenchmark,
    EgoBenchRobot,
    init_poses,
    schedule,
)
from hibench.benchmarks.egobench.driver import to_base, to_env
from hibench.benchmarks.egobench.tasks import MAX_STEPS, SUBTASKS, TASKS, WARMUP_STEPS


class FakeBackend:
    """Records commands; reports success once ``success_at`` policy ticks have run."""

    def __init__(self, robot, success_at=None):
        self.success_at = success_at
        self.resets, self.ik, self.joints = [], [], []
        self.closed = False
        self.root = np.array([0.0, 0.0, 1.05, 1.0, 0.0, 0.0, 0.0])

    def _obs(self):
        ticks = len(self.ik) + len(self.joints) - WARMUP_STEPS
        done = self.success_at is not None and ticks >= self.success_at
        img = np.zeros((720, 1280, 3), np.uint8)
        return {
            "root_pose": self.root,
            "joint_pos": np.arange(38, dtype=np.float64) * 0.01,
            "joint_vel": np.zeros(38),
            "left_ee_pose": np.array([0.3, 0.2, 1.2, 1.0, 0.0, 0.0, 0.0]),
            "right_ee_pose": np.array([0.3, -0.2, 1.2, 1.0, 0.0, 0.0, 0.0]),
            "left_finger_tips": np.zeros((5, 3)),
            "right_finger_tips": np.zeros((5, 3)),
            "images": {"main": img},
            "depth": {"main": np.ones((720, 1280), np.float32)},
            "flags": {"success": float(done), "reach_success": 1.0},
        }

    def reset(self, randomize_idx):
        self.resets.append(randomize_idx)
        self.ik.clear()
        self.joints.clear()
        return self._obs()

    def step_ik(self, left, right, hands):
        self.ik.append((np.array(left), np.array(right), np.array(hands)))
        return self._obs()

    def step_joints(self, target):
        self.joints.append(np.array(target))
        return self._obs()

    def close(self):
        self.closed = True


def _robot(task="Push-Box", success_at=None, **kw):
    fakes = []

    def factory(robot):
        fakes.append(FakeBackend(robot, success_at))
        return fakes[-1]

    robot = EgoBenchRobot(task=task, backend=factory, **kw)
    robot.connect()
    return robot, fakes[0]


def test_schedule_matches_egovla_indexing():
    seen = schedule("Push-Box", "seen")
    assert len(seen) == 27 and len(schedule("Push-Box", "unseen")) == 66
    rng = random.Random(5)  # Push-Box's seed_map entry
    order = list(range(10000))
    rng.shuffle(order)
    # Room 1, table 1, 3 episodes x 3 trials: start 100 + 6 * 9, +1 before each reset.
    assert [s.randomize_idx for s in seen[:9]] == order[155:164]
    assert [(s.init_episode, s.repeat) for s in seen[:4]] == [(0, 0), (0, 1), (0, 2), (1, 0)]
    unseen_bg = {(s.room, s.table) for s in schedule("Flip-Mug", "unseen")}
    assert len(unseen_bg) == 22 and (1, 1) not in unseen_bg


def test_benchmark_tasks_and_tags():
    seen = EgoBenchBenchmark().tasks()
    assert len(seen) == 36 and all(t.trials == 9 for t in seen)
    assert seen[0].name == "Push-Box/room1-table1" and seen[0].max_steps == 400
    assert {t.tags["horizon"] for t in seen if t.tags["task"] == "Sort-Cans"} == {"long"}
    unseen = EgoBenchBenchmark(split="unseen", trials=2).tasks()
    assert len(unseen) == 264 and unseen[0].trials == 2
    with pytest.raises(ValueError):
        EgoBenchBenchmark(split="seen", trials=10).tasks()
    assert EgoBenchBenchmark.report_groups == ("task", "horizon")
    assert set(MAX_STEPS) == set(TASKS) == set(SUBTASKS) == set(init_poses.INIT_EPISODES)


def test_reset_warms_up_to_demo_start_pose():
    robot, fake = _robot(room=2, table=1)
    robot.reset(4)
    spec = robot.rollouts[4]
    assert fake.resets == [spec.randomize_idx] and (spec.room, spec.init_episode) == (2, 1)
    assert len(fake.ik) == WARMUP_STEPS
    name = init_poses.INIT_EPISODES["Push-Box"][1]
    left_dof, right_dof, left_ee, _ = init_poses.INIT_POSES["Push-Box"][name]
    np.testing.assert_allclose(fake.ik[0][0], left_ee, rtol=1e-6)
    np.testing.assert_allclose(fake.ik[0][2], np.concatenate([left_dof, right_dof]), rtol=1e-6)
    assert robot.now() == pytest.approx(WARMUP_STEPS / 30)
    with pytest.raises(ValueError):
        robot.reset(9)


def test_observation_frames():
    robot, _ = _robot()
    robot.reset(0)
    obs = robot.get_observation()
    assert obs.joint_pos.shape == (38,) and obs.images["main"].shape == (720, 1280, 3)
    assert obs.depth["main"].shape == (720, 1280)
    # Root at z = 1.05 with identity rotation: base-frame pose is the env pose minus that.
    np.testing.assert_allclose(obs.ee_poses["left_hand"], [0.3, 0.2, 0.15, 0, 0, 0, 1], atol=1e-6)
    assert obs.instruction == "push box to the marker"
    assert obs.extra["subtasks"] == {"reach_success": 1.0}
    info = robot.camera_info("main")
    assert info.intrinsics.fx == pytest.approx(488.6662) and info.depth


def test_pose_frame_round_trip():
    root = np.array([0.1, -0.2, 1.0, np.cos(0.3), 0.0, 0.0, np.sin(0.3)])
    pose = np.array([0.4, 0.1, 0.2, np.cos(0.1), np.sin(0.1), 0.0, 0.0])
    np.testing.assert_allclose(to_base(root, to_env(root, pose)), pose, atol=1e-12)


def test_cartesian_action_goes_to_ik_in_env_frame():
    robot, fake = _robot()
    robot.reset(0)
    hands = np.full(24, 0.5)
    robot.send_action(Action(
        mode=ControlMode.CARTESIAN,
        ee_targets={"left_hand": np.array([0.3, 0.2, 0.15, 0, 0, 0, 1.0]),
                    "right_hand": np.array([0.3, -0.2, 0.15, 0, 0, 0, 1.0])},
        joint_names=list(JOINTS[14:]), joint_target=hands,
    ))
    left, _right, sent_hands = fake.ik[-1]
    np.testing.assert_allclose(left, [0.3, 0.2, 1.2, 1, 0, 0, 0], atol=1e-6)
    np.testing.assert_allclose(sent_hands, hands)
    # Hands omitted: the last hand targets are kept.
    robot.send_action(Action(mode=ControlMode.CARTESIAN, ee_targets={
        "left_hand": np.array([0.3, 0.2, 0.15, 0, 0, 0, 1.0]),
        "right_hand": np.array([0.3, -0.2, 0.15, 0, 0, 0, 1.0])}))
    np.testing.assert_allclose(fake.ik[-1][2], hands)


def test_position_action_and_hold():
    robot, fake = _robot()
    robot.reset(0)
    robot.send_action(Action(mode=ControlMode.POSITION, joint_target=np.zeros(38)))
    assert len(fake.joints) == 1 and fake.joints[0].shape == (38,)
    robot.hold()
    assert len(fake.joints) == 2
    with pytest.raises(ValueError):
        robot.send_action(Action(mode=ControlMode.POSITION, joint_target=np.zeros(14)))


def _bench_with_fake(success_at=None, **options):
    bench = EgoBenchBenchmark(**options)
    make = bench.make_robot

    def make_robot(task):
        robot = make(task)
        robot._backend_factory = lambda r: FakeBackend(r, success_at)
        return robot

    bench.make_robot = make_robot
    return bench


def test_idle_run_hits_budget():
    result = run_benchmark(_bench_with_fake(trials=2, max_steps=5), IdlePolicy(), task_ids=[0])
    assert result.num_episodes == 2 and result.success_rate == 0.0
    assert [e.ended for e in result.episodes] == ["max_steps", "max_steps"]
    assert [e.steps for e in result.episodes] == [5, 5]


def test_success_ends_episode():
    def act(obs, episode):
        return Action(mode=ControlMode.POSITION, joint_target=obs.joint_pos)

    result = run_benchmark(_bench_with_fake(success_at=3, trials=1), Policy(act=act),
                           task_ids=[7])
    assert result.success_rate == 1.0 and result.episodes[0].steps == 3
