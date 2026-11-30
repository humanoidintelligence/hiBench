"""RoboCasa GR-1 benchmark and driver, against a fake env (no RoboCasa needed).

The last test runs the real simulator and is skipped when robocasa is missing.
"""

import importlib.util
import os
import subprocess
import sys

import numpy as np
import pytest
from hirobot import Action, ControlMode
from hirobot.control.safety import SafetyError

from hibench import IdlePolicy, Policy, run_benchmark
from hibench.benchmarks.robocasa import (
    GROUPS,
    MAX_STEPS,
    TASKS,
    TRIALS,
    RoboCasaBenchmark,
    RoboCasaGR1Robot,
    env_id,
)

DIMS = {"left_arm": 7, "right_arm": 7, "left_hand": 6, "right_hand": 6, "waist": 3}
LANG = "pick up the can, place it into the drawer and close the drawer"


class FakeInner:
    """Stands in for the robosuite env under the gym wrapper: holds ``rng``."""

    def __init__(self):
        self.rng = np.random.default_rng(1234)


class FakeEnv:
    """GrootRoboCasaEnv's interface: grouped state, ego image, prefixed language.

    The scene (start pose) is drawn from ``unwrapped.env.rng``, like robocasa;
    ``reset(seed=)`` only touches the global ``np.random``, like the real env.
    Success comes once the right arm's first joint passes ``goal``.
    """

    def __init__(self, goal=0.5, fail_at=None):
        self.unwrapped = self
        self.env = FakeInner()
        self.goal = goal
        self.fail_at = fail_at
        self.steps = 0
        self.resets = []
        self.actions = []
        self.closed = False

    def _obs(self):
        obs = {f"state.{g}": self.q[g].astype(np.float32).copy() for g in GROUPS}
        obs["video.ego_view_bg_crop_pad_res256_freq20"] = np.full((256, 256, 3), 7, np.uint8)
        obs["annotation.human.coarse_action"] = f"unlocked_waist: {LANG}"
        return obs

    def reset(self, seed=None, options=None):
        np.random.seed(seed)
        self.resets.append(seed)
        self.steps = 0
        self.q = {g: self.env.rng.uniform(-0.1, 0.1, DIMS[g]) for g in GROUPS}
        return self._obs(), {"success": False}

    def step(self, action):
        self.steps += 1
        if self.fail_at is not None and self.steps >= self.fail_at:
            raise RuntimeError("MuJoCo Warning: Nan, Inf or huge value in QACC")
        assert sorted(action) == sorted(f"action.{g}" for g in GROUPS)
        self.actions.append({k: np.array(v) for k, v in action.items()})
        for g in GROUPS:
            assert action[f"action.{g}"].shape == (DIMS[g],)
            self.q[g] = np.asarray(action[f"action.{g}"], dtype=np.float64)
        reward = float(self.q["right_arm"][0] > self.goal)
        return self._obs(), reward, False, False, {"success": reward > 0}

    def close(self):
        self.closed = True


def make_driver(seed_mode="trial", **env_kw):
    """A driver built from the benchmark's config, with gym.make replaced by FakeEnv."""
    bench = RoboCasaBenchmark(seed_mode=seed_mode)
    robot = bench.make_robot(bench.tasks()[1])
    envs = []

    def create():
        envs.append(FakeEnv(**env_kw))
        return envs[-1]

    robot._create_env = create
    return robot, envs


class FakeBenchmark(RoboCasaBenchmark):
    """The real protocol, but every robot it builds drives a FakeEnv."""

    def make_robot(self, task):
        robot = super().make_robot(task)
        robot._create_env = lambda: FakeEnv(goal=10.0)
        return robot


# ------------------------------------------------------------------ protocol


def test_tasks_and_defaults():
    bench = RoboCasaBenchmark()
    tasks = bench.tasks()
    assert len(tasks) == 24 == len(TASKS)
    assert [t.task_id for t in tasks] == list(range(24))
    assert all(t.max_steps == MAX_STEPS == 720 and t.trials == TRIALS == 50 for t in tasks)
    cats = [t.tags["category"] for t in tasks]
    assert cats.count("pnp_close") == 6 and cats.count("posttrain") == 18
    assert bench.episode_seed(tasks[3], 7) == 7
    assert bench.stop_on_success and bench.version == 1
    assert bench.options["seed_mode"] == "trial"  # recorded in the run spec
    assert env_id("PnPCanToDrawerClose") == \
        "gr1_unified/PnPCanToDrawerClose_GR1ArmsAndWaistFourierHands_Env"


def test_task_subset_by_name_keeps_ids():
    bench = RoboCasaBenchmark(task_names="PnPCupToDrawerClose, PosttrainPnPNovelFromTrayToPotSplitA")
    assert [(t.task_id, t.name) for t in bench.tasks()] == [
        (2, "PnPCupToDrawerClose"), (21, "PosttrainPnPNovelFromTrayToPotSplitA")]
    with pytest.raises(ValueError, match="unknown RoboCasa task"):
        RoboCasaBenchmark(task_names="NoSuchTask")
    with pytest.raises(ValueError, match="seed_mode"):
        RoboCasaBenchmark(seed_mode="random")


def test_make_robot_from_config():
    bench = RoboCasaBenchmark(seed_mode="groot")
    robot = bench.make_robot(bench.tasks()[1])
    assert isinstance(robot, RoboCasaGR1Robot)
    assert robot.env_name == env_id("PnPCanToDrawerClose") and robot.seed_mode == "groot"
    emb = robot.embodiment
    assert emb.num_dofs == 29 and emb.control_hz == 20 and not emb.floating_base
    assert emb.joint_names[:2] == ["l_shoulder_pitch", "l_shoulder_roll"]
    assert emb.joint_names[14] == "L_hand_0" and emb.joint_names[-1] == "torso_waist_roll"
    cam = emb.cameras[0]
    assert (cam.name, cam.width, cam.height) == ("ego_view", 256, 256)
    assert cam.mount.body == "head_pitch" and cam.mount.fovy == 77.0
    assert robot.simulated and robot.action_modes == (ControlMode.POSITION,)


# -------------------------------------------------------------------- driver


def test_observation_mapping():
    robot, envs = make_driver()
    robot.connect()
    robot.reset(3)
    obs = robot.get_observation()
    env = envs[0]
    assert obs.joint_pos.shape == (29,)
    np.testing.assert_allclose(obs.joint_pos[:7], env.q["left_arm"], atol=1e-6)
    np.testing.assert_allclose(obs.joint_pos[7:14], env.q["right_arm"], atol=1e-6)
    np.testing.assert_allclose(obs.joint_pos[14:20], env.q["left_hand"], atol=1e-6)
    np.testing.assert_allclose(obs.joint_pos[20:26], env.q["right_hand"], atol=1e-6)
    np.testing.assert_allclose(obs.joint_pos[26:], env.q["waist"], atol=1e-6)
    assert obs.images["ego_view"].shape == (256, 256, 3)
    assert obs.images["ego_view"].dtype == np.uint8
    # The env's instruction, prefix included; the bare sentence in extra.
    assert obs.instruction == robot.instruction == f"unlocked_waist: {LANG}"
    assert obs.extra["lang"] == LANG
    assert robot.now() == 0.0


def test_action_mapping_splits_groups_in_order():
    robot, envs = make_driver()
    robot.connect()
    robot.reset(0)
    target = np.arange(29, dtype=float) / 100
    robot.send_action(Action(mode=ControlMode.POSITION, joint_target=target))
    sent = envs[0].actions[-1]
    np.testing.assert_allclose(sent["action.left_arm"], target[:7])
    np.testing.assert_allclose(sent["action.right_arm"], target[7:14])
    np.testing.assert_allclose(sent["action.left_hand"], target[14:20])  # hands: joint targets
    np.testing.assert_allclose(sent["action.right_hand"], target[20:26])
    np.testing.assert_allclose(sent["action.waist"], target[26:])
    assert all(v.dtype == np.float32 for v in sent.values())
    assert robot.now() == pytest.approx(1 / 20)
    with pytest.raises(SafetyError, match="29"):  # the safety gate counts joints first
        robot.send_action(Action(mode=ControlMode.POSITION, joint_target=np.zeros(28)))
    with pytest.raises(ValueError, match="joint_target"):
        robot._send_action(Action(mode=ControlMode.POSITION))


def test_trial_seed_alone_fixes_the_scene():
    robot, envs = make_driver()
    robot.connect()
    robot.reset(5)
    a = robot.get_observation().joint_pos
    robot.reset(9)
    b = robot.get_observation().joint_pos
    robot.reset(5)
    c = robot.get_observation().joint_pos
    np.testing.assert_array_equal(a, c)
    assert not np.allclose(a, b)
    assert envs[0].resets == [5, 9, 5]
    assert len(envs) == 1  # one env per task, not per episode
    # A fresh env (another worker, a resumed run) draws the same scene.
    other, _ = make_driver()
    other.connect()
    other.reset(5)
    np.testing.assert_array_equal(other.get_observation().joint_pos, a)


def test_groot_seed_mode_follows_the_gr00t_eval():
    robot, envs = make_driver(seed_mode="groot")
    robot.connect()
    robot.reset(5)
    a = robot.get_observation().joint_pos
    robot.reset(5)
    b = robot.get_observation().joint_pos
    # Seed at build, the first reset seeded with the env index, later ones not:
    # the scene depends on order, so the same trial seed does not repeat it.
    assert envs[0].resets == [0, None]
    assert not np.allclose(a, b)


def test_success_latches_and_done():
    robot, _ = make_driver(goal=0.5)
    robot.connect()
    robot.reset(0)
    assert not robot.success and not robot.done
    up = np.zeros(29)
    up[7] = 1.0
    robot.send_action(Action(mode=ControlMode.POSITION, joint_target=up))
    assert robot.success and robot.reward == 1.0 and not robot.done
    robot.send_action(Action(mode=ControlMode.POSITION, joint_target=np.zeros(29)))
    assert robot.success and robot.reward == 0.0  # latched
    robot.reset(0)
    assert not robot.success


def test_hold_and_idle_step():
    robot, envs = make_driver()
    robot.connect()
    robot.reset(1)
    start = robot.get_observation().joint_pos.copy()
    robot.idle_step()  # before any action: the reset pose
    np.testing.assert_allclose(robot.get_observation().joint_pos, start, atol=1e-6)
    assert robot.now() == pytest.approx(1 / 20)
    target = np.full(29, 0.05)
    robot.send_action(Action(mode=ControlMode.POSITION, joint_target=target))
    robot.idle_step()  # repeats the last command
    np.testing.assert_allclose(envs[0].actions[-1]["action.waist"], target[26:])
    n = len(envs[0].actions)
    robot.hold()  # sends nothing, makes the measured pose the command
    assert len(envs[0].actions) == n
    robot.idle_step()
    np.testing.assert_allclose(robot.get_observation().joint_pos, target, atol=1e-6)
    assert robot.now() == pytest.approx(4 / 20)  # three idle ticks and one action


def test_sim_fault_ends_the_episode_and_rebuilds():
    robot, envs = make_driver(fail_at=2)
    robot.connect()
    robot.reset(0)
    robot.send_action(Action(mode=ControlMode.POSITION, joint_target=np.zeros(29)))
    robot.send_action(Action(mode=ControlMode.POSITION, joint_target=np.zeros(29)))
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
    bench = FakeBenchmark(trials=2, max_steps=5, task_names="PnPCanToDrawerClose,PnPCupToDrawerClose")
    result = run_benchmark(bench, IdlePolicy())
    assert [t.task_id for t in result.tasks] == [1, 2]
    assert len(result.episodes) == 4
    for rec in result.episodes:
        assert rec.ended == "max_steps" and rec.steps == 5 and not rec.success
        assert rec.seed == rec.trial and rec.sim_s == pytest.approx(5 / 20)
        assert rec.metrics == {"sim_fault": 0.0}
    assert result.meta["spec"]["options"]["seed_mode"] == "trial"


def test_run_benchmark_stops_on_success():
    class Reach(FakeBenchmark):
        def make_robot(self, task):
            robot = RoboCasaBenchmark.make_robot(self, task)
            robot._create_env = lambda: FakeEnv(goal=0.5)
            return robot

    def act(obs, episode):
        target = obs.joint_pos.copy()
        target[7] = 1.0
        return Action(mode=ControlMode.POSITION, joint_target=target)

    result = run_benchmark(Reach(trials=1, task_names="PnPCanToDrawerClose"), Policy(act=act))
    rec = result.episodes[0]
    assert rec.success and rec.ended == "success" and rec.steps == 1


def test_create_env_without_robocasa_fails_cleanly(monkeypatch):
    monkeypatch.setitem(sys.modules, "robocasa", None)
    with pytest.raises(ImportError, match=r"hibench\[robocasa\].*docs/benchmarks/robocasa.md"):
        RoboCasaGR1Robot(TASKS[0][0])._create_env()


def test_import_needs_no_simulator():
    code = ("import sys, hibench.benchmarks.robocasa as m; m.RoboCasaBenchmark().tasks(); "
            "bad = [x for x in ('robocasa', 'robosuite', 'gymnasium', 'mujoco', 'torch') "
            "if x in sys.modules]; assert not bad, bad")
    subprocess.run([sys.executable, "-c", code], check=True,
                   env={**os.environ, "PYTHONPATH": os.pathsep.join(sys.path)})


# ------------------------------------------------------------------ real sim


@pytest.mark.skipif(importlib.util.find_spec("robocasa") is None,
                    reason="robocasa not installed")
def test_real_sim_smoke():
    os.environ.setdefault("MUJOCO_GL", "egl")
    bench = RoboCasaBenchmark(trials=2, max_steps=3, task_names="PnPCanToDrawerClose")
    result = run_benchmark(bench, IdlePolicy())
    assert [r.ended for r in result.episodes] == ["max_steps", "max_steps"]
    robot = bench.make_robot(bench.tasks()[0])
    robot.connect()
    try:
        robot.reset(4)
        a = robot.get_observation()
        robot.reset(4)
        b = robot.get_observation()
        np.testing.assert_array_equal(a.joint_pos, b.joint_pos)
        assert a.instruction.startswith("unlocked_waist: ")
        assert a.images["ego_view"].shape == (256, 256, 3)
    finally:
        robot.disconnect()
