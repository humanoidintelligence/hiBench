"""RoboDojo benchmark and driver against a fake env (no Isaac Sim needed), plus a real-sim smoke test."""

from __future__ import annotations

import os
from pathlib import Path
from typing import ClassVar

import numpy as np
import pytest
from hirobot import Action, ControlMode

from hibench import IdlePolicy, Policy, run_benchmark
from hibench.benchmarks.robodojo import (
    ARM_JOINTS,
    CAMERAS,
    PHYSICS_DT,
    RoboDojoBenchmark,
    RoboDojoRobot,
    layout_files,
    wxyz_to_xyzw,
)
from hibench.benchmarks.robodojo.driver import apply_delta, xyzw_to_wxyz
from hibench.benchmarks.robodojo.tasks import TASKS

HOME = [0.0, 0.5, -0.5, 0.0, 0.0, 0.0]


class Unstable(Exception):
    pass


class FakeArm:
    def __init__(self, name):
        self.type, self.arm_name, self.joints = "target", name, list(HOME)


class FakeRobotManager:
    """Toy kinematics: link6 position = joints[:3] + base offset, orientation fixed (wxyz)."""

    BASE: ClassVar[dict] = {"left_arm": np.array([-0.3, -0.35, 0.9]),
                            "right_arm": np.array([0.3, -0.35, 0.9])}
    QUAT = (np.sqrt(0.5), 0.0, 0.0, np.sqrt(0.5))

    def __init__(self):
        self.robot_list = [FakeArm("left_arm"), FakeArm("right_arm")]
        self.ik_calls = []
        self.reach = 1.0  # IK fails beyond this distance from the base

    def get_joint(self, robot, env_idx_list=None):
        return {0: np.array(robot.joints)}

    def get_real_endpose(self, robot, env_idx_list=None, is_relative=True):
        pos = self.BASE[robot.arm_name] + np.array(robot.joints[:3])
        return {0: np.concatenate([pos, self.QUAT])}

    def solve_ik(self, target_pose, env_idx, robot, trans="world"):
        self.ik_calls.append((robot.arm_name, list(target_pose), trans))
        rel = np.asarray(target_pose[:3]) - self.BASE[robot.arm_name]
        if np.linalg.norm(rel) > self.reach:
            return {"status": "Fail", "joint_names": []}
        return {"status": "Success", "joint_names": [],
                "joint_value": np.concatenate([rel, robot.joints[3:]])}


class FakeObsManager:
    def __init__(self, env):
        self.env, self.instruction, self.renders = env, ["Stack the three bowls together."], 0

    def render_for_capture(self):
        self.renders += 1

    def get_obs(self, env_idx_list=None):
        arms = self.env.robot_manager.robot_list
        img = np.zeros((480, 640, 3), np.uint8)
        state = {
            "left_arm_joint_state": arms[0].joints, "right_arm_joint_state": arms[1].joints,
            "left_ee_joint_state": [self.env.grip[0]], "right_ee_joint_state": [self.env.grip[1]],
            "left_ee_pose": [0.1, 0.2, 0.3, 1.0, 0.0, 0.0, 0.0],
            "right_ee_pose": [0.4, 0.5, 0.6, 0.0, 1.0, 0.0, 0.0],
        }
        return [{"vision": {c: {"color": img} for c in CAMERAS}, "state": state,
                 "instruction": self.instruction[0],
                 "extra_info": {"detailed_instruction": "## Description\n\n## Scoring\n- 20: ..."}}]


class FakeRewardManager:
    def __init__(self):
        self.score = 15.0

    def get_score(self):
        return [self.score]


class FakeEnv:
    """RoboDojo EvalEnv surface: ``take_action`` runs 10 physics steps then the end check."""

    def __init__(self, success_at=None, step_lim=800, unstable=(), invalid=()):
        self.success_at, self.step_lim = success_at, step_lim
        self.unstable, self.invalid = set(unstable), set(invalid)
        self.robot_manager = FakeRobotManager()
        self.obs_manager = FakeObsManager(self)
        self.reward_manager = FakeRewardManager()
        self.resets, self.closes, self.actions, self.rewards_run = [], 0, [], 0
        self.grip = [1.0, 1.0]

    def sim_step(self, render=True):
        pass

    def reset(self, seed=None, options=None):
        layout = seed[0]
        self.resets.append(layout)
        self.take_action_cnt = 0
        self.success, self.end_flag = [True], [False]
        if layout in self.unstable:
            raise Unstable()
        if layout in self.invalid:
            self.success, self.end_flag = [False], [True]
        for _ in range(500):  # settling: not episode time
            self.sim_step()

    def run_reward(self):
        self.rewards_run += 1

    def get_score(self):
        pass

    def take_action(self, action):
        assert set(action) == {"left_arm_joint_state", "left_ee_joint_state",
                               "right_arm_joint_state", "right_ee_joint_state"}
        self.actions.append(action)
        self.take_action_cnt += 1
        self.robot_manager.robot_list[0].joints = list(action["left_arm_joint_state"])
        self.robot_manager.robot_list[1].joints = list(action["right_arm_joint_state"])
        self.grip = [action["left_ee_joint_state"][0], action["right_ee_joint_state"][0]]
        for _ in range(10):
            self.sim_step(render=False)
        if self.success_at is not None and self.take_action_cnt >= self.success_at:
            self.success, self.end_flag = [True], [True]
        elif self.take_action_cnt >= self.step_lim:
            self.success, self.end_flag = [False], [True]

    def close(self):
        self.closes += 1


class FakeRobot(RoboDojoRobot):
    def __init__(self, env=None, n_layouts=55, **kwargs):
        super().__init__("stack_bowls", **kwargs)
        self.fake = env or FakeEnv()
        self.n_layouts = n_layouts

    def connect(self):
        if self._env is not None:
            return
        self._layouts = [Path(f"stack_bowls_{i}.json") for i in range(self.n_layouts)]
        self._unstable = (Unstable,)
        env = self.fake
        step = env.sim_step

        def counted(*a, **kw):
            self._physics_steps += 1
            return step(*a, **kw)

        env.sim_step = counted
        self._env = env


def connected(**kwargs):
    robot = FakeRobot(**kwargs)
    robot.connect()
    return robot


def test_reset_plays_layout_of_trial_and_closes_before_the_next():
    robot = connected()
    robot.reset(seed=3)
    env = robot.fake
    assert env.resets == [3] and robot.layout_id == 3 and env.closes == 0
    assert env.rewards_run == 1  # run_eval's run_reward before the policy
    assert robot.instruction == "Stack the three bowls together."
    assert robot.now() == 0.0  # settling steps are not episode time
    robot.reset(seed=4)
    assert env.resets == [3, 4] and env.closes == 1


def test_unstable_and_invalid_layouts_are_skipped_for_later_trials():
    env = FakeEnv(unstable={1}, invalid={3})
    robot = connected(env=env)
    robot.reset(seed=0)
    assert robot.layout_id == 0
    robot.reset(seed=1)  # layout 1 unstable -> 2
    assert robot.layout_id == 2
    robot.reset(seed=2)  # layout 3 invalid -> 4
    assert robot.layout_id == 4
    robot.reset(seed=3)
    assert robot.layout_id == 5
    assert env.resets == [0, 1, 2, 3, 4, 5]


def test_running_out_of_layouts_raises():
    robot = connected(env=FakeEnv(unstable={1}), n_layouts=2)
    robot.reset(seed=0)
    with pytest.raises(RuntimeError, match="only 2 exist"):
        robot.reset(seed=1)


def test_observation_mapping():
    robot = connected()
    robot.reset(seed=0)
    obs = robot.get_observation()
    assert obs.joint_pos.shape == (12,) and list(obs.joint_pos[:6]) == HOME
    assert obs.gripper == {"left": 1.0, "right": 1.0}
    assert set(obs.images) == set(CAMERAS) and obs.images["cam_head"].shape == (480, 640, 3)
    np.testing.assert_allclose(obs.ee_poses["left"], [0.1, 0.2, 0.3, 0, 0, 0, 1])
    np.testing.assert_allclose(obs.ee_poses["right"], [0.4, 0.5, 0.6, 1, 0, 0, 0])
    assert obs.extra["qpos"].shape == (14,) and obs.extra["qpos"][6] == 1.0
    # RoboDojo's detailed_instruction carries the scoring rubric: not for the policy.
    assert set(obs.extra) == {"qpos"}
    assert obs.instruction == "Stack the three bowls together."
    robot.get_observation()
    assert robot.fake.obs_manager.renders == 1  # cached until the next action


def test_wxyz_to_xyzw():
    np.testing.assert_allclose(wxyz_to_xyzw([1, 2, 3, 0.5, 0.1, 0.2, 0.3]),
                               [1, 2, 3, 0.1, 0.2, 0.3, 0.5])
    with pytest.raises(ValueError):
        wxyz_to_xyzw([1, 2, 3])


def test_action_mapping_and_gripper_passthrough():
    robot = connected()
    robot.reset(seed=0)
    target = np.arange(12, dtype=float) / 10
    robot.send_action(Action(mode=ControlMode.POSITION, joint_target=target,
                             gripper={"left": 0.2, "right": 0.7}))
    a = robot.fake.actions[-1]
    assert a["left_arm_joint_state"] == list(target[:6])
    assert a["right_arm_joint_state"] == list(target[6:])
    assert a["left_ee_joint_state"] == [0.2] and a["right_ee_joint_state"] == [0.7]
    robot.send_action(Action(mode=ControlMode.POSITION, joint_target=target,
                             gripper={"right": 0.0}))
    a = robot.fake.actions[-1]
    assert a["left_ee_joint_state"] == [0.2] and a["right_ee_joint_state"] == [0.0]
    assert robot.now() == pytest.approx(2 * 10 * PHYSICS_DT)
    with pytest.raises(ValueError, match="12"):
        robot.send_action(Action(mode=ControlMode.POSITION, joint_target=np.zeros(14)))
    with pytest.raises(ValueError, match="POSITION"):
        robot.send_action(Action(mode=ControlMode.VELOCITY, joint_target=target))


def test_gripper_resets_open_each_episode():
    robot = connected()
    robot.reset(seed=0)
    robot.send_action(Action(mode=ControlMode.POSITION, joint_target=np.zeros(12),
                             gripper={"left": 0.0, "right": 0.0}))
    robot.reset(seed=1)
    robot.idle_step()
    a = robot.fake.actions[-1]
    assert a["left_ee_joint_state"] == [1.0] and a["right_ee_joint_state"] == [1.0]


def test_hold_and_idle_step_keep_the_pose():
    robot = connected()
    robot.reset(seed=0)
    robot.hold()
    robot.idle_step()
    for a in robot.fake.actions:
        assert a["left_arm_joint_state"] == HOME and a["left_ee_joint_state"] == [1.0]
    assert robot.fake.take_action_cnt == 2


def test_success_and_step_limit_end_the_episode():
    robot = connected(env=FakeEnv(success_at=2))
    robot.reset(seed=0)
    robot.idle_step()
    assert not robot.done and not robot.success
    robot.idle_step()
    assert robot.done and robot.success and robot.reward == 1.0
    assert robot.episode_score() == 100.0

    robot = connected(env=FakeEnv(step_lim=3))
    robot.reset(seed=0)
    for _ in range(3):
        robot.idle_step()
    assert robot.done and not robot.success
    assert robot.episode_score() == 15.0  # the task's partial credit


def test_before_reset_is_refused():
    robot = connected()
    with pytest.raises(RuntimeError):
        robot.get_observation()
    with pytest.raises(RuntimeError):
        robot.send_action(Action(mode=ControlMode.POSITION, joint_target=np.zeros(12)))


def test_disconnect_closes_the_env():
    robot = connected()
    robot.reset(seed=0)
    robot.disconnect()
    assert robot.fake.closes == 1 and robot._env is None


def test_tasks_and_options():
    b = RoboDojoBenchmark()
    tasks = b.tasks()
    assert len(tasks) == len(TASKS) == 54
    assert len({t.name for t in tasks}) == 54
    first = tasks[0]
    assert first.name == "stack_bowls" and first.max_steps == 800 and first.trials == 25
    assert first.tags == {"dimension": "generalization", "seed": 0, "scale": "L2",
                          "interface": "position"}
    dims = {}
    for t in tasks:
        dims.setdefault(t.tags["dimension"], []).append(t)
    assert {d: len(v) for d, v in dims.items()} == {
        "generalization": 24, "memory": 6, "precision": 8, "long-horizon": 8, "open": 8}
    assert all(t.trials == 25 for t in dims["generalization"])
    assert all(t.trials == 50 for d in ("memory", "precision", "long-horizon", "open")
               for t in dims[d])
    assert RoboDojoBenchmark.version == 1 and b.report_groups == ("dimension",)
    b = RoboDojoBenchmark(seed=2, trials=3, max_steps=10)
    assert all(t.trials == 3 and t.max_steps == 10 and t.tags["seed"] == 2 for t in b.tasks())
    assert b.make_robot(b.task(0)).seed == 2
    with pytest.raises(ValueError):
        RoboDojoBenchmark(seed=3)
    with pytest.raises(ValueError):
        RoboDojoBenchmark(trials=0)
    assert len(ARM_JOINTS) == 12


def test_layout_files_order(tmp_path):
    folder = tmp_path / "Assets" / "Eval_Layout" / "RoboDojo" / "arx_x5" / "0"
    folder.mkdir(parents=True)
    for name in ("stack_bowls_10.json", "stack_bowls_2.json", "stack_bowls_random_0.json"):
        (folder / name).write_text("{}")
    assert [p.name for p in layout_files(tmp_path, "arx_x5", 0, "stack_bowls")] == [
        "stack_bowls_2.json", "stack_bowls_10.json"]
    with pytest.raises(RuntimeError, match="no eval layouts"):
        layout_files(tmp_path, "arx_x5", 1, "stack_bowls")


# ------------------------------------------------------------------ cartesian option

def _pose(arm, robot):
    """The fake's measured link6 pose of ``arm``, xyzw."""
    rm = robot.fake.robot_manager
    return wxyz_to_xyzw(rm.get_real_endpose(rm.robot_list[0 if arm == "left" else 1])[0])


def test_cartesian_option_default_off_keeps_the_robot_and_spec():
    from hibench.runner import run_spec

    plain, off = RoboDojoBenchmark(), RoboDojoBenchmark(cartesian=False)
    for b in (plain, off, RoboDojoBenchmark(cartesian="false")):
        robot = b.make_robot(b.task(0))
        assert robot.action_modes == (ControlMode.POSITION,)
        assert robot.cartesian_targets == ()
        assert "cartesian" not in b.options
    policy = IdlePolicy()
    assert run_spec(plain, policy, trials=None, max_steps=None) == \
        run_spec(off, policy, trials=None, max_steps=None)
    assert [t.tags for t in plain.tasks()] == [t.tags for t in off.tasks()]


def test_cartesian_option_on_adds_modes_and_enters_the_spec():
    from hibench.runner import run_spec

    b = RoboDojoBenchmark(cartesian=True)
    robot = b.make_robot(b.task(0))
    assert robot.action_modes == (ControlMode.POSITION, ControlMode.CARTESIAN,
                                  ControlMode.CARTESIAN_DELTA)
    assert robot.cartesian_targets == ("left", "right")
    assert RoboDojoRobot.action_modes == (ControlMode.POSITION,)  # class default untouched
    policy = IdlePolicy()
    assert run_spec(b, policy, trials=None, max_steps=None)["options"] == {"cartesian": True}
    assert run_spec(b, policy, trials=None, max_steps=None) != \
        run_spec(RoboDojoBenchmark(), policy, trials=None, max_steps=None)
    for value in ("true", 1, "yes"):
        assert RoboDojoBenchmark(cartesian=value).cartesian
    with pytest.raises(ValueError, match="cartesian"):
        RoboDojoBenchmark(cartesian="maybe")


def test_describe_reports_cartesian_modes():
    from hibench.describe import describe, format_entry

    on = describe("robodojo", {"cartesian": True}, ready=False, track="agent")
    assert on["robot"]["action_modes"] == ["position", "cartesian", "cartesian_delta"]
    assert on["options"] == {"cartesian": True}
    assert "action modes position, cartesian, cartesian_delta" in format_entry(on)
    off = describe("robodojo", {"cartesian": False}, ready=False, track="agent")
    assert off["robot"]["action_modes"] == ["position"]
    assert describe("robodojo", ready=False)["robot"]["action_modes"] == ["position"]


def test_move_to_pose_tool_only_with_the_option():
    from hirobot.mcp.config import McpSettings
    from hirobot.mcp.tools import RobotTools

    names = {}
    for flag in (False, True):
        tools = RobotTools(connected(cartesian=flag), McpSettings(tools=("observe", "act")))
        names[flag] = {t.name for t in tools.specs}
        tools.close()
    assert "move_to_pose" in names[True] and "move_to_pose" not in names[False]


def test_cartesian_refused_without_the_option():
    robot = connected()
    robot.reset(seed=0)
    with pytest.raises(ValueError, match="cartesian=true"):
        robot.send_action(Action(mode=ControlMode.CARTESIAN,
                                 ee_targets={"left": _pose("left", robot)}))
    assert robot.fake.actions == []


def test_cartesian_absolute_target_solves_named_arm_only():
    robot = connected(cartesian=True)
    robot.reset(seed=0)
    target = _pose("left", robot) + np.array([0.03, 0.0, -0.02, 0, 0, 0, 0])
    robot.send_action(Action(mode=ControlMode.CARTESIAN, ee_targets={"left": target},
                             gripper={"left": 0.3}))
    rm = robot.fake.robot_manager
    arm, pose, trans = rm.ik_calls[-1]
    assert arm == "left_arm" and trans == "world" and len(rm.ik_calls) == 1
    # sent to RoboDojo in wxyz
    np.testing.assert_allclose(pose, [*target[:3], target[6], *target[3:6]])
    a = robot.fake.actions[-1]
    np.testing.assert_allclose(a["left_arm_joint_state"][:3], [0.03, 0.5, -0.52])
    assert a["right_arm_joint_state"] == HOME  # not named: keeps its joints
    assert a["left_ee_joint_state"] == [0.3] and a["right_ee_joint_state"] == [1.0]
    np.testing.assert_allclose(_pose("left", robot)[:3], target[:3])
    assert robot.fake.take_action_cnt == 1


def test_cartesian_delta_adds_to_the_last_target():
    robot = connected(cartesian=True)
    robot.reset(seed=0)
    start = _pose("right", robot)
    for _ in range(3):
        robot.send_action(Action(mode=ControlMode.CARTESIAN_DELTA,
                                 ee_targets={"right": np.array([0.0, 0.0, 0.01, 0.0, 0.0, 0.0])}))
    np.testing.assert_allclose(_pose("right", robot)[:3], start[:3] + [0, 0, 0.03], atol=1e-12)
    # rotation: applied to the target's orientation, in the ee_poses frame
    robot.send_action(Action(mode=ControlMode.CARTESIAN_DELTA,
                             ee_targets={"right": np.array([0, 0, 0, 0, 0, np.pi / 2])}))
    _, pose, _ = robot.fake.robot_manager.ik_calls[-1]
    q_xyzw = np.array([*pose[4:7], pose[3]])
    expected = apply_delta(start, [0, 0, 0, 0, 0, np.pi / 2])[3:]
    np.testing.assert_allclose(q_xyzw, expected, atol=1e-9)
    # a POSITION action forgets the targets: the next delta starts from the measured pose
    robot.send_action(Action(mode=ControlMode.POSITION, joint_target=np.array(HOME * 2)))
    robot.send_action(Action(mode=ControlMode.CARTESIAN_DELTA,
                             ee_targets={"right": np.array([0.01, 0, 0, 0, 0, 0])}))
    np.testing.assert_allclose(_pose("right", robot)[:3], start[:3] + [0.01, 0, 0], atol=1e-12)


def test_cartesian_targets_reset_each_episode_and_after_hold():
    robot = connected(cartesian=True)
    robot.reset(seed=0)
    start = _pose("left", robot)
    robot.send_action(Action(mode=ControlMode.CARTESIAN_DELTA,
                             ee_targets={"left": np.array([0.02, 0, 0, 0, 0, 0])}))
    robot.fake.robot_manager.robot_list[0].joints = list(HOME)  # moved by something else
    robot.hold()
    robot.send_action(Action(mode=ControlMode.CARTESIAN_DELTA,
                             ee_targets={"left": np.array([0.0, 0.01, 0, 0, 0, 0])}))
    np.testing.assert_allclose(_pose("left", robot)[:3], start[:3] + [0, 0.01, 0], atol=1e-12)
    robot.reset(seed=1)
    assert robot._targets is None


def test_cartesian_ik_failure_moves_nothing():
    robot = connected(cartesian=True)
    robot.reset(seed=0)
    robot.fake.robot_manager.reach = 0.8  # the left arm (0.71 from its base) is in reach
    far = _pose("right", robot) + np.array([0.5, 0, 0, 0, 0, 0, 0])
    with pytest.raises(ValueError, match="right arm.*did not move"):
        robot.send_action(Action(mode=ControlMode.CARTESIAN,
                                 ee_targets={"left": _pose("left", robot), "right": far}))
    assert robot.fake.actions == [] and robot.fake.take_action_cnt == 0
    assert robot._targets is None  # a refused command leaves no target behind


def test_cartesian_bad_targets_are_refused():
    robot = connected(cartesian=True)
    robot.reset(seed=0)
    cases = [
        ({"head": [0, 0, 0, 0, 0, 0, 1]}, ControlMode.CARTESIAN, "head"),
        ({}, ControlMode.CARTESIAN, "needs ee_targets"),
        ({"left": [0, 0, 0, 1]}, ControlMode.CARTESIAN, "7 finite"),
        ({"left": [0, 0, 0, 0, 0, 0, 0]}, ControlMode.CARTESIAN, "zero quaternion"),
        ({"left": [0, 0, 0, 0, 0, 0, 1]}, ControlMode.CARTESIAN_DELTA, "6 finite"),
        ({"left": [np.nan] * 6}, ControlMode.CARTESIAN_DELTA, "6 finite"),
    ]
    for targets, mode, match in cases:
        with pytest.raises(ValueError, match=match):
            robot.send_action(Action(mode=mode, ee_targets={k: np.asarray(v, dtype=float)
                                                            for k, v in targets.items()}))
    assert robot.fake.actions == []


def test_quaternion_helpers():
    np.testing.assert_allclose(xyzw_to_wxyz([1, 2, 3, 0.1, 0.2, 0.3, 0.5]),
                               [1, 2, 3, 0.5, 0.1, 0.2, 0.3])
    pose = np.array([0, 0, 0, 0, 0, 0, 1.0])
    out = apply_delta(pose, [0.1, 0, 0, 0, 0, np.pi])
    np.testing.assert_allclose(out, [0.1, 0, 0, 0, 0, 1, 0], atol=1e-12)
    np.testing.assert_allclose(apply_delta(out, np.zeros(6)), out)


class FakeBenchmark(RoboDojoBenchmark):
    def __init__(self, env_factory, **options):
        super().__init__(**options)
        self.env_factory = env_factory

    def make_robot(self, task):
        return FakeRobot(env=self.env_factory())


class Mover(Policy):
    name = "mover"

    def rollout(self, robot, episode):
        robot.connect()
        robot.reset(seed=episode.seed)
        while not robot.done:
            robot.send_action(Action(mode=ControlMode.POSITION, joint_target=np.zeros(12)))
        robot.disconnect()


def test_run_benchmark_records_success_and_score():
    b = FakeBenchmark(lambda: FakeEnv(success_at=3), trials=2)
    result = run_benchmark(b, Mover(), task_ids=[0])
    eps = result.episodes
    assert [e.success for e in eps] == [True, True]
    assert [e.steps for e in eps] == [3, 3]
    assert all(e.metrics == {"score": 100.0} for e in eps)

    b = FakeBenchmark(lambda: FakeEnv(), trials=1, max_steps=4)
    result = run_benchmark(b, Mover(), task_ids=[0])
    ep = result.episodes[0]
    assert not ep.success and ep.steps == 4 and ep.metrics == {"score": 15.0}


def test_policy_sees_no_score_reward_or_rubric():
    seen = {}

    class Peek(Policy):
        def rollout(self, robot, episode):
            robot.connect()
            robot.reset()
            robot.send_action(Action(mode=ControlMode.POSITION, joint_target=np.zeros(12)))
            obs = robot.get_observation()
            seen.update(reward=getattr(robot, "reward", None),
                        score=hasattr(robot, "episode_score"),
                        extra=set(obs.extra), instruction=obs.instruction)
            robot.disconnect()

    b = FakeBenchmark(lambda: FakeEnv(), trials=1, max_steps=1)
    ep = run_benchmark(b, Peek(), task_ids=[0]).episodes[0]
    assert seen == {"reward": None, "score": False, "extra": {"qpos"},
                    "instruction": "Stack the three bowls together."}
    assert ep.metrics == {"score": 15.0}  # the benchmark still reads the score


ROOT = os.environ.get("ROBODOJO_ROOT")


@pytest.mark.skipif(not ROOT, reason="needs a RoboDojo checkout ($ROBODOJO_ROOT) with Isaac Sim 5.1")
def test_real_sim_smoke():
    pytest.importorskip("isaacsim", reason="needs the isaacsim package")
    b = RoboDojoBenchmark(trials=1, max_steps=3)
    result = run_benchmark(b, IdlePolicy(), task_ids=[0])
    ep = result.episodes[0]
    assert ep.steps == 3 and ep.ended in ("max_steps", "done")
    assert ep.sim_s == pytest.approx(3 * 10 * PHYSICS_DT)
