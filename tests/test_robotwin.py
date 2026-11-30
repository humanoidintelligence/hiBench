"""RoboTwin benchmark and driver against a fake env (no RoboTwin needed), plus a real-sim smoke test."""

from __future__ import annotations

import os

import numpy as np
import pytest
from hirobot import Action, ControlMode

from hibench import IdlePolicy, Policy, run_benchmark
from hibench.benchmarks.robotwin import (
    ARM_JOINTS,
    CAMERAS,
    PHYSICS_DT,
    TRIALS,
    RoboTwinBenchmark,
    RoboTwinRobot,
    seed_list,
    wxyz_to_xyzw,
)
from hibench.benchmarks.robotwin.tasks import TASKS

HOME = [0.0, 1.0, -1.0, 0.0, 0.0, 0.0]


class FakeScene:
    def step(self):
        pass


class FakeArms:
    def __init__(self):
        self.left = HOME + [1.0]
        self.right = HOME + [1.0]

    def get_left_arm_jointState(self):
        return list(self.left)

    def get_right_arm_jointState(self):
        return list(self.right)


class FakeEnv:
    """RoboTwin Base_Task surface: ``take_action`` moves the arms there in ``physics`` steps."""

    def __init__(self, success_at=None, physics=10, step_lim=400):
        self.success_at = success_at
        self.physics = physics
        self.step_lim_cfg = step_lim
        self.setups, self.instructions, self.actions, self.closes = [], [], [], []
        self.renders = 0

    def setup_demo(self, now_ep_num, seed, is_test, **args):
        assert is_test and args["eval_mode"]
        self.setups.append((now_ep_num, seed))
        self.scene = FakeScene()
        self.robot = FakeArms()
        self.take_action_cnt = 0
        self.step_lim = self.step_lim_cfg
        self.eval_success = False
        for _ in range(2500):  # check_stable: not episode time
            self.scene.step()

    def set_instruction(self, instruction):
        self.instructions.append(instruction)

    def take_action(self, action, action_type="qpos"):
        assert action_type == "qpos"
        a = np.asarray(action, dtype=float)
        assert a.shape == (14,)
        self.actions.append(a.tolist())
        self.take_action_cnt += 1
        self.robot.left, self.robot.right = a[:7].tolist(), a[7:].tolist()
        for _ in range(self.physics):
            self.scene.step()
        if self.success_at is not None and self.take_action_cnt >= self.success_at:
            self.eval_success = True

    def get_obs(self):
        self.renders += 1
        img = np.full((240, 320, 3), 7, dtype=np.uint8)
        left, right = self.robot.left, self.robot.right
        return {
            "observation": {c: {"rgb": img + i, "intrinsic_cv": np.eye(3)}
                            for i, c in enumerate(CAMERAS + ("front_camera",))},
            "joint_action": {"left_arm": left[:6], "left_gripper": left[6],
                             "right_arm": right[:6], "right_gripper": right[6],
                             "vector": np.array(left + right)},
            "endpose": {"left_endpose": [0.1, 0.2, 0.3, 1.0, 0.0, 0.0, 0.0], "left_gripper": left[6],
                        "right_endpose": [0.4, 0.5, 0.6, 0.0, 1.0, 0.0, 0.0],
                        "right_gripper": right[6]},
        }

    def close_env(self, clear_cache=False):
        self.closes.append(clear_cache)


EPISODES = [(100001, "lift the bottle"), (100004, "grab the bottle"), (100007, "hold it")]


def fake_robot(env, episodes=EPISODES, clear_cache_freq=2):
    robot = RoboTwinRobot("adjust_bottle", "demo_clean", episodes=episodes)
    robot._load_args = lambda: {"eval_mode": True, "clear_cache_freq": clear_cache_freq}
    robot._create_env = lambda: env
    robot.connect()
    return robot


def joints(left, right):
    return np.array(list(left) + list(right), dtype=float)


# ------------------------------------------------------------------- driver


def test_reset_uses_seed_and_its_instruction():
    env = FakeEnv()
    robot = fake_robot(env)
    robot.reset(100004)
    assert env.setups == [(1, 100004)] and env.instructions == ["grab the bottle"]
    assert robot.instruction == "grab the bottle" and robot.now() == 0.0
    assert not robot.success and not robot.done
    robot.reset(123)  # not listed: RoboTwin's fallback instruction is the task name
    assert env.setups[-1] == (0, 123) and env.instructions[-1] == "adjust_bottle"


def test_close_between_episodes_clears_cache_every_n():
    env = FakeEnv()
    robot = fake_robot(env, clear_cache_freq=2)
    for seed, _ in EPISODES:
        robot.reset(seed)
    assert env.closes == [False, True]  # after episodes 1 and 2
    robot.disconnect()
    assert env.closes == [False, True, True]


def test_observation_mapping():
    env = FakeEnv()
    robot = fake_robot(env)
    robot.reset(100001)
    obs = robot.get_observation()
    assert sorted(obs.images) == sorted(CAMERAS)  # front_camera is not what the eval sends
    assert obs.images["head_camera"].shape == (240, 320, 3)
    assert obs.joint_pos.shape == (12,) and obs.joint_pos.tolist() == HOME + HOME
    assert obs.gripper == {"left": 1.0, "right": 1.0}
    assert obs.extra["qpos"].shape == (14,)
    np.testing.assert_allclose(obs.ee_poses["left"], [0.1, 0.2, 0.3, 0, 0, 0, 1])
    np.testing.assert_allclose(obs.ee_poses["right"], [0.4, 0.5, 0.6, 1, 0, 0, 0])
    assert obs.instruction == "lift the bottle"
    robot.get_observation()
    assert env.renders == 1  # cached until the next step


def test_wxyz_to_xyzw():
    np.testing.assert_allclose(wxyz_to_xyzw([1, 2, 3, 0.5, 0.1, 0.2, 0.3]),
                               [1, 2, 3, 0.1, 0.2, 0.3, 0.5])
    with pytest.raises(ValueError):
        wxyz_to_xyzw([0, 0, 0, 1])


def test_action_mapping_and_gripper_passthrough():
    env = FakeEnv(physics=25)
    robot = fake_robot(env)
    robot.reset(100001)
    left, right = [0.1] * 6, [0.2] * 6
    robot.send_action(Action(mode=ControlMode.POSITION, joint_target=joints(left, right),
                             gripper={"left": 0.0, "right": 0.6}))
    assert env.actions[-1] == pytest.approx(left + [0.0] + right + [0.6])
    assert robot.now() == pytest.approx(25 * PHYSICS_DT)
    # A missing gripper keeps its current value.
    robot.send_action(Action(mode=ControlMode.POSITION, joint_target=joints(left, right),
                             gripper={"right": 1.0}))
    assert env.actions[-1] == pytest.approx(left + [0.0] + right + [1.0])
    with pytest.raises(ValueError, match="expected 12"):
        robot.send_action(Action(mode=ControlMode.POSITION, joint_target=np.zeros(14)))
    with pytest.raises(ValueError):
        robot.send_action(Action(mode=ControlMode.CARTESIAN, ee_targets={"left": np.zeros(7)}))
    assert len(ARM_JOINTS) == 12 and robot.embodiment.joints[0].name == "fl_joint1"


def test_hold_and_idle_step_keep_the_pose():
    env = FakeEnv()
    robot = fake_robot(env)
    robot.reset(100001)
    robot.send_action(Action(mode=ControlMode.POSITION, joint_target=joints([0.3] * 6, [0.4] * 6),
                             gripper={"left": 0.2, "right": 0.9}))
    pose = env.actions[-1]
    robot.hold()
    robot.idle_step()
    assert env.actions[-2:] == [pose, pose] and env.take_action_cnt == 3


def test_success_latches_and_step_limit_ends():
    env = FakeEnv(success_at=2)
    robot = fake_robot(env)
    robot.reset(100001)
    robot.idle_step()
    assert not robot.success and not robot.done
    robot.idle_step()
    assert robot.success and robot.done and robot.reward == 1.0
    env2 = FakeEnv(step_lim=3)
    robot2 = fake_robot(env2)
    robot2.reset(100001)
    for _ in range(3):
        robot2.idle_step()
    assert robot2.done and not robot2.success


def test_before_reset_is_refused():
    robot = fake_robot(FakeEnv())
    with pytest.raises(RuntimeError, match="reset"):
        robot.get_observation()


# ------------------------------------------------------------------ benchmark


def test_tasks_settings_and_seed_lists():
    easy, hard = RoboTwinBenchmark(), RoboTwinBenchmark(setting="hard", trials=5)
    tasks = easy.tasks()
    assert len(tasks) == 50 and [t.name for t in tasks] == sorted(t.name for t in tasks)
    assert tasks[0].name == "adjust_bottle" and tasks[0].max_steps == 400 and tasks[0].trials == TRIALS
    assert max(t.max_steps for t in tasks) == 1700
    assert tasks[0].tags == {"setting": "easy", "scale": "L2", "interface": "position"}
    assert hard.tasks()[0].tags["setting"] == "hard" and hard.tasks()[0].trials == 5
    assert RoboTwinBenchmark(max_steps=7).tasks()[3].max_steps == 7
    for config in ("demo_clean", "demo_randomized"):
        lists = seed_list(config)
        assert sorted(lists) == sorted(n for n, _, _ in TASKS)
        assert all(len(v["episodes"]) == TRIALS for v in lists.values())
    # Seeds come from the expert-checked list, so trial k is not simply 100000 + k.
    assert easy.episode_seed(tasks[0], 0) == 100001 and easy.episode_seed(tasks[0], 2) == 100005
    robot = hard.make_robot(hard.tasks()[0])
    entry = seed_list("demo_randomized")["adjust_bottle"]
    assert robot.episodes == [(e[0], e[2]) for e in entry["episodes"][:5]]  # unseen instructions
    assert robot.expected_fingerprint == entry["fingerprint"]
    easy_robot = easy.make_robot(tasks[0])
    assert easy_robot.episodes[0] == (100001, seed_list("demo_clean")["adjust_bottle"]
                                      ["episodes"][0][1])
    with pytest.raises(ValueError):
        RoboTwinBenchmark(setting="medium")
    with pytest.raises(ValueError):
        RoboTwinBenchmark(trials=101)


class FakeRoboTwin(RoboTwinBenchmark):
    def __init__(self, success_at=None, **options):
        super().__init__(**options)
        self.success_at = success_at
        self.envs = []

    def make_robot(self, task):
        robot = super().make_robot(task)
        env = FakeEnv(success_at=self.success_at)
        self.envs.append(env)
        robot._load_args = lambda: {"eval_mode": True, "clear_cache_freq": 5}
        robot._create_env = lambda: env
        return robot


def test_idle_run_through_the_evaluator():
    bench = FakeRoboTwin(setting="hard", trials=3, max_steps=4)
    result = run_benchmark(bench, IdlePolicy(), task_ids=[0, 5])
    assert result.num_episodes == 6 and result.success_rate == 0.0
    assert all(e.ended == "max_steps" and e.steps == 4 for e in result.episodes)
    expected = [e[0] for e in seed_list("demo_randomized")["adjust_bottle"]["episodes"][:3]]
    assert [e.seed for e in result.episodes[:3]] == expected
    env = bench.envs[0]  # one env per task, reused across its trials
    assert [s for _, s in env.setups] == expected and [i for i, _ in env.setups] == [0, 1, 2]
    assert env.actions[-1] == pytest.approx(HOME + [1.0] + HOME + [1.0])
    assert env.closes[-1] is True  # disconnected at the end of the task
    assert all(e.sim_s == pytest.approx(4 * 10 * PHYSICS_DT) for e in result.episodes)


def test_success_ends_the_episode_through_the_evaluator():
    bench = FakeRoboTwin(success_at=2, trials=2)

    def act(obs, episode):
        return Action(mode=ControlMode.POSITION, joint_target=obs.joint_pos,
                      gripper={"left": 0.0, "right": 0.0})

    result = run_benchmark(bench, Policy(act), task_ids=[1])
    assert result.success_rate == 1.0
    assert [(e.ended, e.steps) for e in result.episodes] == [("success", 2), ("success", 2)]


def test_missing_task_module_fails_cleanly(monkeypatch):
    import importlib

    def no_module(name, *a, **kw):
        raise ImportError(name)

    monkeypatch.setattr(importlib, "import_module", no_module)
    with pytest.raises(ImportError, match=r"hibench\[robotwin\].*docs/benchmarks/robotwin.md"):
        RoboTwinRobot("adjust_bottle", "demo_clean")._create_env()


# ------------------------------------------------------------------ real sim


def _robotwin_root():
    root = os.environ.get("ROBOTWIN_ROOT")
    if not root or not os.path.isdir(os.path.join(root, "assets", "embodiments")):
        return None
    try:
        import sapien  # noqa: F401
    except ImportError:
        return None
    return root


@pytest.mark.skipif(_robotwin_root() is None,
                    reason="RoboTwin not available (set ROBOTWIN_ROOT, install sapien)")
@pytest.mark.parametrize("setting", ["easy", "hard"])
def test_real_sim_smoke(setting):
    """adjust_bottle x 1 trial x 2 idle steps in the real RoboTwin sim."""
    bench = RoboTwinBenchmark(setting=setting, trials=1, max_steps=2, root=_robotwin_root())
    seen = []

    def act(obs, episode):
        seen.append(obs)
        return Action(mode=ControlMode.POSITION, joint_target=obs.joint_pos, gripper=obs.gripper)

    result = run_benchmark(bench, Policy(act), task_ids=[0])
    ep = result.episodes[0]
    assert (ep.ended, ep.steps, ep.seed) == ("max_steps", 2, bench.episode_seed(bench.task(0), 0))
    obs = seen[0]
    assert obs.images["head_camera"].shape == (240, 320, 3) and obs.images["head_camera"].any()
    assert obs.joint_pos.shape == (12,) and obs.extra["qpos"].shape == (14,)
    assert obs.gripper["left"] == pytest.approx(1.0, abs=0.05)
    assert ep.sim_s > 0
