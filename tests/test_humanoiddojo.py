"""HumanoidDojo benchmark, action conversion and driver against a fake upstream (no MuJoCo)."""

from __future__ import annotations

import json
from types import SimpleNamespace
from typing import ClassVar

import numpy as np
import pytest
from hirobot import Action, ControlMode

from hibench import Policy, run_benchmark
from hibench.benchmarks.humanoiddojo import (
    HAND_JOINTS,
    JOINTS,
    HumanoidDojoBenchmark,
    HumanoidDojoRobot,
    case_seed,
    to_command,
)
from hibench.benchmarks.humanoiddojo import driver as driver_mod
from hibench.benchmarks.humanoiddojo.tasks import TASKS

# --------------------------------------------------------------------- protocol


def test_benchmark_lists_the_40_tasks_in_four_scenes():
    tasks = HumanoidDojoBenchmark().tasks()
    assert len(tasks) == len(TASKS) == 40
    assert {t.tags["scene"] for t in tasks} == {"Apartment", "Office", "Retail", "Industry"}
    assert all(t.max_steps == 9000 and t.trials == 20 for t in tasks)  # 180 s at 50 Hz
    h04 = next(t for t in tasks if t.name == "H04")
    assert h04.tags["runtime_id"] == "H07"  # public and runtime numbering differ
    assert h04.instruction.startswith("Open the washing machine door")
    assert all(abs(sum(row[4]) - 100) < 1e-4 for row in TASKS)  # PS budgets


def test_benchmark_options():
    b = HumanoidDojoBenchmark(trials=2, max_steps=50)
    assert all(t.trials == 2 and t.max_steps == 50 for t in b.tasks())
    for bad in ({"trials": 21}, {"init": "random"}, {"renderer": "mujoco"}, {"max_steps": 0}):
        with pytest.raises(ValueError):
            HumanoidDojoBenchmark(**bad)
    assert b.episode_seed(b.tasks()[0], 7) == 7  # trial k = bank state k


def test_case_seed_is_upstreams_formula():
    # fullspeed.case_seed: sha256("master/task/trial")[:8], 63 bits
    import hashlib

    want = int.from_bytes(hashlib.sha256(b"20261201/H07/3").digest()[:8], "big") & (2**63 - 1)
    assert case_seed(20261201, "H07", 3) == want


# ---------------------------------------------------------------------- actions


def test_to_command_takes_a_token_and_optional_hand_targets():
    held = np.full(14, 0.3)
    token, hands = to_command(Action(mode=ControlMode.MOTION_LATENT, latent=np.ones(64)), held)
    assert token.shape == (64,) and np.allclose(hands, held)
    _, hands = to_command(Action(mode=ControlMode.MOTION_LATENT, latent=np.ones(64),
                                 joint_target=np.arange(14.0), joint_names=HAND_JOINTS), held)
    assert np.allclose(hands, np.arange(14.0))


def test_to_command_rejects_bad_actions():
    held = np.zeros(14)
    for action in (
        Action(mode=ControlMode.POSITION, joint_target=np.zeros(43)),
        Action(mode=ControlMode.MOTION_LATENT, latent=np.zeros(63)),
        Action(mode=ControlMode.MOTION_LATENT, latent=np.full(64, np.nan)),
        Action(mode=ControlMode.MOTION_LATENT, latent=np.zeros(64), joint_target=np.zeros(13)),
        Action(mode=ControlMode.MOTION_LATENT, latent=np.zeros(64), joint_target=np.zeros(14),
               joint_names=JOINTS[:14]),
    ):
        with pytest.raises(ValueError):
            to_command(action, held)


# ------------------------------------------------------------------ fake upstream


class EpisodeTerminal(Exception):
    def __init__(self, reason, snapshot):
        super().__init__(reason)
        self.reason, self.snapshot = reason, snapshot


class FakeEnv:
    """humanoidbench env: a free root then 43 joints; step advances 2 ms."""

    def __init__(self, asset):
        self.asset = asset
        self.data = SimpleNamespace(time=0.0, qpos=np.zeros(7 + 43), qvel=np.zeros(6 + 43),
                                    ctrl=np.zeros(43))
        self.data.qpos[2] = 0.79
        self.data.qpos[3] = 1.0
        self.model = SimpleNamespace()
        self.physics_steps = 0
        self.closed = False

    def step(self):
        self.physics_steps += 1
        self.data.time = round(self.data.time + 0.002, 9)

    def close(self):
        self.closed = True


class FakeAdapter:
    def __init__(self, env, root):
        self.env = env
        self.qa = np.arange(7, 50)
        self.va = np.arange(6, 49)
        self.rootqa, self.rootva = 0, 0
        self.commands = []

    def apply_command(self, command):
        self.commands.append(command)

    def check(self):
        pass


class FakeController:
    def __init__(self, model, data, adapter, sonic_root):
        self.history, self.last_action = [], np.zeros(29)
        self.policy_ticks, self.previous_time = 0, None
        self.calls = []

    def step(self, token, hands):
        self.calls.append((np.asarray(token).copy(), np.asarray(hands).copy()))
        return ("cmd", len(self.calls)), {}


class FakeEncoder:
    def __init__(self, sonic_root):
        pass

    def reset_heading(self, *a):
        pass

    def encode_g1(self, *a, playing):
        assert playing is False
        return np.full(64, 0.5), None

    def close(self):
        pass


class FakeMonitor:
    """OutcomeMonitor: SUCCESS once ``success_at`` physics steps ran, if set."""

    success_at = None
    status_at_close = "REVIEW"
    instances: ClassVar[list] = []

    def __init__(self, env, root, identity, case, asset):
        self.env, self.root, self.identity = env, root, identity
        self.steps, self.closed_with = 0, None
        self.result = {"status": "RUNNING"}
        FakeMonitor.instances.append(self)

    def capture_step(self):
        self.steps += 1
        if self.success_at is not None and self.steps >= self.success_at:
            self.result = {"status": "SUCCESS"}
        self.check()

    def check(self):
        if self.result["status"] in ("SUCCESS", "FAILURE", "INVALID"):
            raise EpisodeTerminal("outcome_" + self.result["status"].lower(), self.result)

    def close(self, reason):
        if self.closed_with is None:
            self.closed_with = reason
            if self.result["status"] == "RUNNING":
                self.result = {"status": "INVALID" if reason == "system_error"
                                   else self.status_at_close}
            (self.root / "stage-score.json").write_text(json.dumps(
                {"runtime_snapshot": {"process_score": 18.181818}}))
        return self.result


@pytest.fixture
def fake(tmp_path, monkeypatch):
    FakeMonitor.instances = []
    FakeMonitor.success_at = None
    cases = []
    for k in range(3):
        manifest = tmp_path / f"initial-{k:02d}.json"
        manifest.write_text(json.dumps({"status": "accepted", "task": "H07"}))
        cases.append({"path": "s.npz", "sha256": "x", "manifest": str(manifest)})
    asset = {"cases": cases, "prompt": "Open it.", "model_sha256": "m", "scene": "s"}
    install = SimpleNamespace(
        repo=tmp_path, local={}, workspace=tmp_path,
        capture={"master_seed": 20261201, "sonic_root": str(tmp_path),
                 "camera_overrides": {}, "rendering": {}},
        assets={"tasks": {"H07": asset}})
    restored = []
    up = SimpleNamespace(
        native_worker=SimpleNamespace(load_environment=FakeEnv,
                                      restore=lambda env, adapter, case: restored.append(case)),
        g1_humanoidbench_bridge=SimpleNamespace(SonicAdapter=FakeAdapter),
        sonic_policy_backend=SimpleNamespace(
            SonicMotionEncoder=FakeEncoder, SonicPolicyBackend=FakeController,
            native_gravity_direction=lambda q: np.array([0.0, 0.0, -1.0])),
        simulation_visibility=SimpleNamespace(apply_live_visibility=lambda m, mj, t: {}),
        camera_profile=SimpleNamespace(apply_camera=lambda env, c: None),
        outcome_monitor=SimpleNamespace(OutcomeMonitor=FakeMonitor),
        terminal_monitor=SimpleNamespace(EpisodeTerminal=EpisodeTerminal),
        scene_queue=SimpleNamespace(RULE_ID="rules"),
        mujoco=None)
    monkeypatch.setattr(driver_mod, "resolve_install", lambda config, root: install)
    monkeypatch.setattr(driver_mod, "load_upstream", lambda install: up)
    return SimpleNamespace(up=up, restored=restored, out=tmp_path / "out")


def make_robot(fake, **kw):
    return HumanoidDojoRobot(task="H04", runtime_task="H07", prompt="Open it.",
                             renderer="none", output=str(fake.out), **kw)


def test_reset_restores_the_bank_state_and_stands_two_seconds(fake):
    robot = make_robot(fake)
    robot.connect()
    robot.reset(2)
    assert fake.restored[-1]["manifest"].endswith("initial-02.json")
    env = robot._env
    assert env.physics_steps == 100 * 10  # 100 control steps of 10 x 2 ms, not scored
    assert FakeMonitor.instances[-1].steps == 0  # the monitor starts after the stance
    assert robot.sample_seed == case_seed(20261201, "H07", 2)
    obs = robot.get_observation()
    assert obs.joint_pos.shape == (43,) and obs.images == {}
    assert np.allclose(obs.base_orientation, [0, 0, 0, 1])  # wxyz identity as xyzw
    assert obs.extra["sample_seed"] == robot.sample_seed
    with pytest.raises(ValueError):
        robot._case(3, fake.out)  # beyond the bank
    robot.reset(3)
    assert robot.done and robot.sim_fault  # an invalid start ends the episode


def test_steps_run_ten_physics_steps_and_the_monitor_sees_each(fake):
    robot = make_robot(fake)
    robot.connect()
    robot.reset(0)
    hands = np.linspace(0, 1, 14)
    robot.send_action(Action(mode=ControlMode.MOTION_LATENT, latent=np.ones(64),
                             joint_target=hands))
    robot.idle_step()  # holds the last command, hands included
    monitor = FakeMonitor.instances[-1]
    assert monitor.steps == 20 and robot.steps == 2
    token, held = robot._controller.calls[-1]
    assert np.allclose(token, 1.0) and np.allclose(held, hands)
    robot.finish_episode(budget_spent=True)
    assert monitor.closed_with == "deadline"
    assert robot.outcome_status == "REVIEW" and not robot.success
    assert robot.phase_score == pytest.approx(18.181818)


def test_a_terminal_verdict_ends_the_episode_mid_step(fake):
    FakeMonitor.success_at = 15
    robot = make_robot(fake)
    robot.connect()
    robot.reset(0)
    robot.idle_step()
    assert not robot.done
    robot.idle_step()
    assert robot.done and robot.success and robot.reason == "outcome_success"
    assert FakeMonitor.instances[-1].steps == 15  # stopped inside the control step
    assert FakeMonitor.instances[-1].closed_with == "manual"
    robot.finish_episode(budget_spent=False)  # idempotent
    assert robot.outcome_status == "SUCCESS"


def test_a_physics_fault_closes_the_outcome_as_invalid(fake):
    robot = make_robot(fake)
    robot.connect()
    robot.reset(0)
    robot._env.data.qpos[10] = np.nan
    robot.idle_step()
    assert robot.done and robot.sim_fault.startswith("RuntimeError")
    assert FakeMonitor.instances[-1].closed_with == "system_error"
    assert robot.outcome_status == "INVALID" and not robot.success


class Standing(Policy):
    name = "standing"

    def act(self, observation, episode):
        return Action(mode=ControlMode.MOTION_LATENT, latent=np.zeros(64))


def test_run_benchmark_scores_success_ps_and_status(fake, monkeypatch):
    FakeMonitor.success_at = 25
    bench = HumanoidDojoBenchmark(trials=2, max_steps=10, renderer="none",
                                  output=str(fake.out))
    task = next(t for t in bench.tasks() if t.name == "H04")
    monkeypatch.setattr(bench, "tasks", lambda: [task])
    result = run_benchmark(bench, Standing())
    eps = result.episodes
    assert [e.success for e in eps] == [True, True] and all(e.steps == 3 for e in eps)
    assert eps[0].metrics == {"ps": pytest.approx(18.181818), "invalid": 0.0, "review": 0.0}

    FakeMonitor.success_at = None  # the budget runs out: upstream closes with "deadline"
    result = run_benchmark(HumanoidDojoBenchmark(trials=1, max_steps=4, renderer="none",
                                                 output=str(fake.out)), Standing(), task_ids=[task.task_id])
    (ep,) = result.episodes
    assert ep.ended == "max_steps" and not ep.success and ep.metrics["review"] == 1.0
    assert FakeMonitor.instances[-1].closed_with == "deadline"
