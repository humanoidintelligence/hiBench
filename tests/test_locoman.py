"""LocoMan benchmark, action conversion and driver against a fake upstream (no MuJoCo needed)."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest
from hirobot import Action, ControlMode

from hibench import Policy, run_benchmark
from hibench.benchmarks.locoman import (
    JOINTS,
    LocoManBenchmark,
    LocoManRobot,
    episode_seed,
    scene_for_seed,
    to_command,
)
from hibench.benchmarks.locoman import driver as driver_mod
from hibench.benchmarks.locoman.tasks import TASKS

# --------------------------------------------------------------------- protocol


def test_benchmark_lists_the_36_tasks_with_their_deadlines():
    tasks = LocoManBenchmark().tasks()
    assert len(tasks) == len(TASKS) == 36
    assert {t.tags["category"] for t in tasks} == {
        "Upper-Body-Manipulation", "Lower-Body-Control", "Long-Horizon-Execution",
        "Bimanual-Coordination", "Whole-Body-Coordination", "Postural-Adaptation"}
    t = next(t for t in tasks if t.name == "Upper-Body-Manipulation/task3")
    assert t.max_steps == 650 and t.trials == 20  # 13 s at 50 Hz, 20 fixed scenes
    assert t.instruction == "Open the top drawer." and t.tags["source"] == "sonic_1_1/task12"


def test_seeds_follow_gr00ts_formula_and_map_back_to_the_scene():
    # run.py: seed + (task_index(name)*100 + scene)*100000, seed 42
    assert episode_seed("sonic_1_1/task12", 3) == 42 + (12 * 100 + 3) * 100000
    assert episode_seed("sonic_0/task16", 0) == 42 + (1016 * 100) * 100000
    for source in ("sonic_1_1/task12", "sonic_0/task16", "sonic_real/task1"):
        for scene in (0, 7, 19):
            assert scene_for_seed(source, episode_seed(source, scene)) == scene
    assert scene_for_seed("sonic_1_1/task12", 5) == 5  # a bare scene index
    with pytest.raises(ValueError):
        scene_for_seed("sonic_1_1/task12", episode_seed("sonic_1_1/task13", 0))


def test_benchmark_options():
    b = LocoManBenchmark(trials=2, max_steps=50)
    assert all(t.trials == 2 and t.max_steps == 50 for t in b.tasks())
    with pytest.raises(ValueError):
        LocoManBenchmark(trials=21)


# ---------------------------------------------------------------------- actions


def test_to_command_takes_a_token_and_binary_hands():
    token = np.linspace(-1.0, 1.0, 64)
    t, hands = to_command(Action(mode=ControlMode.MOTION_LATENT, latent=token,
                                 gripper={"left": 0.0, "right": 0.9}))
    assert t.dtype == np.float32 and np.allclose(t, token)
    assert hands.tolist() == [1, 0]  # closed when g <= 0.5
    _, hands = to_command(Action(mode=ControlMode.MOTION_LATENT, latent=token))
    assert hands.tolist() == [0, 0]  # unnamed hands stay open


def test_to_command_rejects_bad_actions():
    with pytest.raises(ValueError):
        to_command(Action(mode=ControlMode.POSITION, joint_target=np.zeros(43)))
    with pytest.raises(ValueError):
        to_command(Action(mode=ControlMode.MOTION_LATENT, latent=np.zeros(63)))
    with pytest.raises(ValueError):
        to_command(Action(mode=ControlMode.MOTION_LATENT, latent=np.full(64, 1.3)))
    with pytest.raises(ValueError):
        to_command(Action(mode=ControlMode.MOTION_LATENT, latent=np.zeros(64),
                          gripper={"middle": 0.0}))


# ------------------------------------------------------------------ fake upstream


class FakePhysics:
    """upstream Physics: 43 joints, a free root, step/state/fallen."""

    def __init__(self, scene):
        self.scene = scene
        self.data = SimpleNamespace(time=0.0, qpos=np.zeros(7 + 43), qvel=np.zeros(6 + 43))
        self.data.qpos[2] = 0.79
        self.data.qpos[3] = 1.0  # wxyz identity
        self.qadr = np.arange(7, 50)
        self.vadr = np.arange(6, 49)
        self.root_q = 0
        self.model = SimpleNamespace(name="model")
        self.steps = []
        self.down = False

    def state(self):
        return {"body_q": np.zeros(29), "body_dq": np.zeros(29),
                "base_quat": self.data.qpos[3:7].copy(),
                "angular_velocity": np.zeros(3), "gravity": np.array([0.0, 0.0, -1.0])}

    def step(self, target, hands):
        self.steps.append((np.asarray(target).copy(), np.asarray(hands).copy()))
        self.data.time += 0.02

    def fallen(self, height):
        return self.down


class FakeChecker:
    handles_fall_detection = False
    success_at = None

    def __init__(self, model, hold_seconds, max_speed):
        assert hold_seconds == 0.0 and max_speed == 0.05
        self.calls = []

    def evaluate(self, data, elapsed):
        self.calls.append(elapsed)
        done = self.success_at is not None and elapsed >= self.success_at - 1e-9
        return {"success": done, "normalized_score": 1.0 if done else 0.5, "score": 1}


class FakeSonic:
    initial_token = np.full(64, 0.1, np.float32)
    initial_hands = (0, 0)

    def __init__(self):
        self.tokens = []

    def action(self, token, q, dq, w, g):
        self.tokens.append(np.asarray(token).copy())
        return np.zeros(29), np.zeros(29), np.zeros(994)


class FakeCamera:
    def __init__(self, model, name, w, h):
        self.shape = (h, w, 3)
        self.closed = False

    def render(self, data):
        return np.zeros(self.shape, np.uint8)

    def close(self):
        self.closed = True


def _robot(monkeypatch, *, checker=FakeChecker, warmup_error=None):
    made = SimpleNamespace(physics=[], warmups=[])

    def episode_physics(scene, sonic, args):
        assert args.initial_pose == "dataset" and args.hand_delta == 0.25
        p = FakePhysics(scene)
        made.physics.append(p)
        return p

    def warmup(physics, sonic, args, steps):
        made.warmups.append(steps)
        if warmup_error:
            raise RuntimeError(warmup_error)
        physics.data.time += steps * 0.02

    up = SimpleNamespace(
        run=SimpleNamespace(episode_physics=episode_physics, warmup=warmup),
        dataset=SimpleNamespace(configure_training_camera=lambda *a, **k: {}),
        render=SimpleNamespace(Camera=FakeCamera),
    )
    r = LocoManRobot(task="Upper-Body-Manipulation/task3", source="sonic_1_1/task12",
                     prompt="Open the top drawer.")

    def connect():
        r._up, r._sonic, r._checker_type = up, FakeSonic(), checker
        r._profile = {}
        r._task_dir = driver_mod.Path("/scenes/task3")

    monkeypatch.setattr(r, "connect", connect)
    monkeypatch.setattr(r, "scene_path", lambda k: f"scene_{k:02d}")
    r.connect()
    return r, made


def test_reset_loads_the_seeds_scene_and_warms_up_0_4_s(monkeypatch):
    r, made = _robot(monkeypatch)
    r.reset(seed=episode_seed("sonic_1_1/task12", 4))
    assert r.scene == 4 and made.physics[-1].scene == "scene_04"
    assert made.warmups == [20]
    assert r._checker.calls == [0.0]  # the start state, before the first query
    assert r.now() == pytest.approx(0.4) and not r.done


def test_observation_layout(monkeypatch):
    r, _ = _robot(monkeypatch)
    r.reset(seed=0)
    obs = r.get_observation()
    assert obs.joint_pos.shape == (43,) and obs.joint_vel.shape == (43,)
    assert len(JOINTS) == 43 and JOINTS[29] == "left_hand_thumb_0_joint"
    assert np.allclose(obs.base_orientation, [0, 0, 0, 1])  # xyzw
    assert obs.images["head_camera_left"].shape == (376, 672, 3)
    assert np.allclose(obs.extra["projected_gravity"], [0, 0, -1])
    assert obs.instruction == "Open the top drawer."


def test_send_action_steps_once_and_scores(monkeypatch):
    r, made = _robot(monkeypatch)
    r.reset(seed=0)
    token = np.full(64, 0.2, np.float32)
    r.send_action(Action(mode=ControlMode.MOTION_LATENT, latent=token, gripper={"left": 0.0}))
    p = made.physics[-1]
    assert len(p.steps) == 1 and p.steps[0][1].tolist() == [1, 0]
    assert np.allclose(r._sonic.tokens[-1], token)
    assert r._checker.calls[-1] == pytest.approx(0.02) and r.progress == 0.5


def test_idle_step_after_reset_stands(monkeypatch):
    r, _ = _robot(monkeypatch)
    r.reset(seed=0)
    r.idle_step()
    assert np.allclose(r._sonic.tokens[-1], FakeSonic.initial_token)


def test_a_fall_held_0_5_s_ends_the_episode(monkeypatch):
    r, made = _robot(monkeypatch)
    r.reset(seed=0)
    made.physics[-1].down = True
    a = Action(mode=ControlMode.MOTION_LATENT, latent=np.zeros(64))
    for _ in range(24):
        r.send_action(a)
    assert not r.done
    r.send_action(a)  # the 25th fallen tick, 0.5 s
    assert r.done and r.reason == "robot_fell" and not r.success


def test_a_failed_warmup_ends_the_episode(monkeypatch):
    r, _ = _robot(monkeypatch, warmup_error="Robot fell during standing warmup")
    r.reset(seed=0)
    assert r.done and "fell" in r.sim_fault


class Holder(Policy):
    """Sends a zero token every step: checks the benchmark/driver loop end to end."""

    name = "holder"

    def step(self, robot, episode):
        robot.send_action(Action(mode=ControlMode.MOTION_LATENT, latent=np.zeros(64)))


def test_run_benchmark_scores_success_and_progress(monkeypatch):
    class Succeeds(FakeChecker):
        success_at = 0.06  # the third step

    made: list[LocoManRobot] = []

    def make_robot(self, task):
        r, _ = _robot(monkeypatch, checker=Succeeds)
        made.append(r)
        return r

    monkeypatch.setattr(LocoManBenchmark, "make_robot", make_robot)
    b = LocoManBenchmark(trials=2, max_steps=10)
    task = next(t for t in b.tasks() if t.name == "Upper-Body-Manipulation/task3")
    result = run_benchmark(b, Holder(), task_ids=[task.task_id])
    assert [e.steps for e in result.episodes] == [3, 3]
    assert all(e.success and e.metrics["progress"] == 1.0 for e in result.episodes)
    assert [e.seed for e in result.episodes] == [episode_seed("sonic_1_1/task12", k) for k in (0, 1)]
    assert made[0].scene == 1  # the second trial ran scene_01
