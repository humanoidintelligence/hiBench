"""BiGym 2.0 benchmark and driver against a fake env (no BiGym or MuJoCo needed), plus a real-sim smoke test."""

from __future__ import annotations

import importlib.util
import os

import numpy as np
import pytest
from hirobot import Action, ControlMode

from hibench import IdlePolicy, Policy, run_benchmark
from hibench.benchmarks.bigym import (
    ARM_JOINTS,
    CAMERAS,
    SEED_BASE,
    BiGymBenchmark,
    BiGymRobot,
    bigym_command,
    make_action,
)
from hibench.benchmarks.bigym.driver import proprio_joints
from hibench.benchmarks.bigym.tasks import TASKS

OPEN = {"left": 1.0, "right": 1.0}


class Dof:
    def __init__(self, value):
        self.value = value


class Config:
    camera_keys = ("head", "right_wrist", "left_wrist")


class TimeStep:
    def __init__(self, low, rgb, reward, last):
        self.low_dim_obs, self.rgb_obs, self.reward, self._last = low, rgb, reward, last

    def last(self):
        return self._last


class FakeEnv:
    """``bigym.loco.make(task)`` stand-in: BiGym's layout, a seeded scene, scripted success / fall."""

    def __init__(self, pitch, success_at=None, fall_at=None, limit=1000):
        base = ["pelvis_x", "pelvis_y", "pelvis_z", "pelvis_rz"] + (["pelvis_ry"] if pitch else [])
        self.outer_action_floating_dofs = [Dof(d) for d in base]
        self.pitch = pitch
        nb = len(base)
        low = [-1, -1, 0.4, -1] + ([-0.2] if pitch else []) + [-2.0] * 14 + [0, 0]
        high = [1, 1, 1.0, 1] + ([0.8] if pitch else []) + [2.0] * 14 + [1, 1]
        self.low, self.high = np.array(low, np.float32), np.array(high, np.float32)
        self.nb, self.dim = nb, nb + 16
        self.config = Config()
        self.success_at, self.fall_at, self.limit = success_at, fall_at, limit
        self.stats = None
        self.steps, self.seeds = [], []
        self.closed = False
        self._fell = self._succeeded = False

    def wholebody_action_layout(self):
        return {"action_dim": self.dim, "base_dim": self.nb,
                "limb_names": tuple(f"g1/{j}" for j in ARM_JOINTS), "gripper_count": 2,
                "action_low": self.low, "action_high": self.high}

    def set_action_stats(self, low, high):
        self.stats = (np.asarray(low), np.asarray(high))

    def normalize_action(self, raw):
        low, high = self.stats
        return 2.0 * (np.asarray(raw) - low) / (high - low) - 1.0

    def low_dim_component_slices(self):
        n = 2 * len(proprio_joints(self.pitch))
        return {"proprioception": (0, n), "proprioception_grippers": (n, n + 2),
                "proprioception_floating_base": (n + 2, n + 6)}

    def _ts(self, reward=0.0, last=False):
        joints = proprio_joints(self.pitch)
        k = len(self.steps)
        qpos = np.arange(len(joints), dtype=np.float32) * 0.01 + self.seed * 1e-3
        qpos[joints.index("pelvis_z")] = 0.75
        qpos[joints.index("pelvis_rz")] = 0.2
        qvel = np.full(len(joints), 0.5, np.float32)
        grip = np.array([0.25, 0.75], np.float32)
        low = np.concatenate([qpos, qvel, grip, qpos[-4:]]).astype(np.float32)
        rgb = np.zeros((3, 3, 84, 84), np.uint8)
        for i in range(3):
            rgb[i, 0] = 10 * i + k % 10
        return TimeStep(low, rgb, reward, last)

    def reset(self, seed=None):
        self.seed = 0 if seed is None else seed - SEED_BASE
        self.seeds.append(seed)
        self.steps.clear()
        self._fell = self._succeeded = False
        return self._ts()

    def raw_hold_action(self):
        raw = np.zeros(self.dim, np.float32)
        raw[2] = 0.74
        raw[self.nb:self.nb + 14] = 0.3  # the arm targets the warmup left
        raw[-2:] = 0.6
        return raw

    def step(self, norm):
        norm = np.asarray(norm)
        assert norm.shape == (self.dim,) and np.all(np.abs(norm) <= 1.0)
        self.steps.append(norm)
        k = len(self.steps)
        if self.fall_at is not None and k >= self.fall_at:
            self._fell = True
        succeeded = self.success_at is not None and k >= self.success_at
        self._succeeded = self._succeeded or succeeded
        return self._ts(float(succeeded), last=succeeded or k >= self.limit)

    def episode_succeeded(self):
        return self._succeeded

    def episode_fell(self):
        return self._fell

    def close(self):
        self.closed = True


def denorm(env, norm):
    low, high = env.stats
    return (np.asarray(norm) + 1.0) / 2.0 * (high - low) + low


def _robot(task="flip_cup", **kw):
    pitch = {n: p for n, _, p, _ in TASKS}[task]
    env = FakeEnv(pitch, **kw)
    robot = BiGymRobot(task)
    robot._create_env = lambda: env
    robot.connect()
    return robot, env


def _bench(**kw):
    env_kw = kw.pop("env", {})
    bench = BiGymBenchmark(**kw)
    envs = []

    def make_robot(task):
        robot = BiGymRobot(task.name)
        pitch = {n: p for n, _, p, _ in TASKS}[task.name]
        env = FakeEnv(pitch, **env_kw)
        envs.append(env)
        robot._create_env = lambda: env
        return robot

    bench.make_robot = make_robot
    return bench, envs


# ------------------------------------------------------------------ tasks


def test_tasks_and_protocol():
    tasks = BiGymBenchmark().tasks()
    assert len(tasks) == 20 and len({t.name for t in tasks}) == 20
    assert sum(t.tags["torso_pitch"] for t in tasks) == 14
    by = {t.name: t for t in tasks}
    assert by["move_plate"].max_steps == 1700 and not by["move_plate"].tags["torso_pitch"]
    assert by["stack_blocks"].max_steps == 8750 and by["stack_blocks"].tags["torso_pitch"]
    assert by["move_plate"].instruction == "Move the plate between two draining racks."
    assert all(t.trials == 100 and t.tags["scale"] == "L4" for t in tasks)
    b = BiGymBenchmark()
    assert [b.episode_seed(tasks[0], i) for i in (0, 1, 99)] == [620000, 620001, 620099]
    short = BiGymBenchmark(trials=3, max_steps=20).tasks()
    assert all(t.trials == 3 and t.max_steps == 20 for t in short)
    with pytest.raises(ValueError):
        BiGymBenchmark(trials=0)
    with pytest.raises(ValueError):
        BiGymRobot("dishwasher_open")  # registered upstream, not a benchmark task


# ----------------------------------------------------------------- action


@pytest.mark.parametrize("task", ["flip_cup", "move_plate"])
def test_action_maps_to_bigym_raw_and_normalized(task):
    robot, env = _robot(task)
    robot.reset(SEED_BASE)
    arms = np.linspace(-1.0, 1.0, 14)
    pitch = robot.pitch
    a = make_action(arms, {"left": 1.0, "right": 0.25}, 0.5, -0.25, 0.1, base_height=0.6,
                    torso_pitch=0.3 if pitch else None)
    robot.send_action(a)
    raw = denorm(env, env.steps[-1])
    nb = env.nb
    want = [0.5, -0.25, 0.6, 0.1] + ([0.3] if pitch else [])
    np.testing.assert_allclose(raw[:nb], want, atol=1e-5)
    np.testing.assert_allclose(raw[nb:nb + 14], arms, atol=1e-5)
    # openness 1 (open) -> closure 0; openness 0.25 -> closure 0.75
    np.testing.assert_allclose(raw[-2:], [0.0, 0.75], atol=1e-5)
    np.testing.assert_allclose(env.stats[0], env.low)  # mapped over the layout's bounds


def test_action_out_of_range_is_held_at_the_bound():
    robot, env = _robot("flip_cup")
    robot.reset(SEED_BASE)
    robot.send_action(make_action(np.full(14, 9.0), OPEN, vx=3.0, base_height=0.1,
                                  torso_pitch=2.0))
    raw = denorm(env, env.steps[-1])
    assert raw[0] == pytest.approx(1.0) and raw[2] == pytest.approx(0.4)
    assert raw[4] == pytest.approx(0.8) and np.allclose(raw[5:19], 2.0)


@pytest.mark.parametrize("bad, match", [
    ({"parts": {"upper": None}}, "parts"),
    ({"extra": {}}, "base_height"),
    ({"drop_pitch": True}, "torso_pitch"),
    ({"arms": 13}, "14 values"),
    ({"gripper": {"left": 1.0}}, "both hands"),
    ({"velocity": [0.0, 0.0]}, r"\[vx, vy, wz\]"),
    ({"nan": True}, "non-finite"),
])
def test_bad_actions_are_rejected(bad, match):
    a = make_action(np.zeros(bad.get("arms", 14)), OPEN, torso_pitch=0.0)
    if "gripper" in bad:
        a.parts["upper"].gripper = bad["gripper"]
    if "parts" in bad:
        a.parts.pop("base")
    if "extra" in bad:
        a.extra.clear()
    if bad.get("drop_pitch"):
        a.extra.pop("torso_pitch")
    if "velocity" in bad:
        a.parts["base"].base_velocity = np.array(bad["velocity"])
    if bad.get("nan"):
        a.extra["base_height"] = float("nan")
    with pytest.raises(ValueError, match=match):
        bigym_command(a, pitch=True)


def test_pitch_rejected_on_a_task_without_the_slot():
    with pytest.raises(ValueError, match="no torso-pitch slot"):
        bigym_command(make_action(np.zeros(14), OPEN, torso_pitch=0.1), pitch=False)
    _q, _grip, _v, height, torso = bigym_command(make_action(np.zeros(14), OPEN), pitch=False)
    assert torso is None and height == pytest.approx(0.74)


def test_position_action_holds_pose_standing():
    robot, env = _robot("flip_cup")
    robot.reset(SEED_BASE)
    robot.send_action(make_action(np.zeros(14), {"left": 0.0, "right": 0.0}, 0.4,
                                  base_height=0.6, torso_pitch=0.2))
    arms = np.full(14, 0.7)
    robot.send_action(Action(mode=ControlMode.POSITION, joint_target=arms))
    raw = denorm(env, env.steps[-1])
    np.testing.assert_allclose(raw[:5], [0.0, 0.0, 0.6, 0.0, 0.2], atol=1e-5)
    np.testing.assert_allclose(raw[5:19], arms, atol=1e-5)
    np.testing.assert_allclose(raw[-2:], [1.0, 1.0], atol=1e-5)  # last grippers (closed)
    with pytest.raises(ValueError, match="14 finite"):
        robot.send_action(Action(mode=ControlMode.POSITION, joint_target=np.zeros(15)))
    with pytest.raises(ValueError):
        robot.send_action(Action(mode=ControlMode.BASE_VELOCITY, base_velocity=np.zeros(3)))


# ------------------------------------------------------------ observation


@pytest.mark.parametrize("task", ["flip_cup", "move_plate"])
def test_observation_mapping(task):
    robot, env = _robot(task)
    robot.reset(SEED_BASE + 3)
    obs = robot.get_observation()
    joints = proprio_joints(robot.pitch)
    q0 = np.arange(len(joints)) * 0.01 + 3e-3
    np.testing.assert_allclose(obs.joint_pos, [q0[joints.index(j)] for j in ARM_JOINTS],
                               atol=1e-6)
    np.testing.assert_allclose(obs.joint_vel, 0.5)
    assert obs.gripper == pytest.approx({"left": 0.75, "right": 0.25})  # closure -> openness
    np.testing.assert_allclose(obs.base_position[2], 0.75, atol=1e-6)
    assert obs.extra["base_yaw"] == pytest.approx(0.2)
    assert obs.extra["low_dim_obs"].shape == ((56,) if robot.pitch else (50,))
    assert obs.extra["finger_pos"].shape == (4,)
    assert obs.extra["base_height_command"] == pytest.approx(0.74)
    assert ("waist_pos" in obs.extra) == robot.pitch == ("torso_pitch_command" in obs.extra)
    assert set(obs.images) == set(CAMERAS)
    for i, cam in enumerate(env.config.camera_keys):  # CHW -> HWC, camera order kept
        img = obs.images[cam]
        assert img.shape == (84, 84, 3) and img.dtype == np.uint8
        assert img[0, 0, 0] == 10 * i and img[0, 0, 1] == 0
    assert obs.instruction == {n: s for n, _, _, s in TASKS}[task]


def test_seed_reaches_the_env_and_reset_is_repeatable():
    robot, env = _robot("move_plate")
    robot.reset(SEED_BASE + 7)
    a = robot.get_observation().joint_pos
    robot.hold()
    robot.reset(SEED_BASE + 7)
    np.testing.assert_allclose(robot.get_observation().joint_pos, a)
    assert env.seeds == [SEED_BASE + 7, SEED_BASE + 7] and robot.now() == 0.0
    robot.disconnect()
    assert env.closed


def test_hold_and_idle_step():
    robot, env = _robot("flip_cup")
    robot.reset(SEED_BASE)
    robot.send_action(make_action(np.zeros(14), {"left": 0.5, "right": 0.5}, 0.4, 0.1, 0.2,
                                  base_height=0.7, torso_pitch=0.3))
    q = robot.get_observation().joint_pos
    robot.hold()
    raw = denorm(env, env.steps[-1])
    np.testing.assert_allclose(raw[:5], [0.0, 0.0, 0.7, 0.0, 0.3], atol=1e-5)
    np.testing.assert_allclose(raw[5:19], q, atol=1e-5)  # the current arm joints
    np.testing.assert_allclose(raw[-2:], [0.5, 0.5], atol=1e-5)
    t = robot.now()
    robot.idle_step()
    assert len(env.steps) == 3 and robot.now() == pytest.approx(t + 0.02)
    np.testing.assert_allclose(env.steps[-1], env.steps[-2])


def test_success_done_and_fall():
    robot, _ = _robot("move_plate", success_at=3)
    robot.reset(SEED_BASE)
    for _ in range(2):
        robot.hold()
    assert not robot.success and not robot.done
    robot.hold()
    assert robot.success and robot.done and robot.reward == 1.0
    robot, _ = _robot("move_plate", success_at=3, fall_at=2)
    robot.reset(SEED_BASE)
    for _ in range(3):
        robot.hold()
    assert robot.done and not robot.success and robot.episode_fell()  # a fall is a failure
    robot, _env = _robot("move_plate", fall_at=1, limit=5)
    robot.reset(SEED_BASE)
    robot.hold()
    assert robot.episode_fell() and not robot.done  # a fall does not end the episode
    robot.reset(SEED_BASE + 1)
    assert not robot.episode_fell() and not robot.success and robot.now() == 0.0


def test_run_benchmark_idle():
    bench, envs = _bench(trials=2, max_steps=4)
    result = run_benchmark(bench, IdlePolicy(), task_ids=[0])
    task, eps = result.tasks[0], result.episodes
    assert task.name == "reach_target_multi_modal" and task.successes == 0
    assert [e.seed for e in eps] == [SEED_BASE, SEED_BASE + 1]
    assert envs[0].seeds == [SEED_BASE, SEED_BASE + 1]
    assert [e.steps for e in eps] == [4, 4] and all(e.metrics["fell"] == 0.0 for e in eps)
    assert envs[0].closed


def test_run_benchmark_success_and_fell_metric():
    class Holder(Policy):
        def act(self, observation, episode):
            return make_action(observation.joint_pos, observation.gripper)

    bench, _ = _bench(trials=1, max_steps=10, env={"success_at": 2})
    result = run_benchmark(bench, Holder(), task_ids=[4])  # move_plate: no pitch slot
    ep = result.episodes[0]
    assert result.tasks[0].successes == 1 and ep.steps == 2 and ep.metrics["fell"] == 0.0
    bench, _ = _bench(trials=1, max_steps=5, env={"success_at": 2, "fall_at": 1})
    ep = run_benchmark(bench, Holder(), task_ids=[4]).episodes[0]
    assert not ep.success and ep.metrics["fell"] == 1.0


# ---------------------------------------------------------------- real sim

HAVE_BIGYM = importlib.util.find_spec("bigym") is not None


@pytest.mark.skipif(not HAVE_BIGYM or not os.environ.get("MUJOCO_GL"),
                    reason="needs BiGym 2.0 (hibench-bigym env) and MUJOCO_GL=egl")
def test_real_sim_smoke():
    bench = BiGymBenchmark(trials=1, max_steps=5)
    ep = run_benchmark(bench, IdlePolicy(), task_ids=[4]).episodes[0]
    assert ep.steps == 5 and not ep.success and ep.metrics["fell"] == 0.0
