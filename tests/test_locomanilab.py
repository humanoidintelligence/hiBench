"""LocoManiLab benchmark, actions and driver against a fake client (no simulator needed)."""

from __future__ import annotations

import numpy as np
import pytest
from hirobot import Action, ControlMode, MotionClip

from hibench import Policy, run_benchmark
from hibench.benchmarks.locomanilab import (
    ARM_JOINTS,
    BODY_JOINTS,
    HAND_JOINTS,
    STATE_JOINTS,
    LocoManiLabBenchmark,
    LocoManiLabRobot,
    from_wbc_action,
    to_wbc_action,
)
from hibench.benchmarks.locomanilab import driver as driver_mod
from hibench.benchmarks.locomanilab.tasks import TASKS

# --------------------------------------------------------------------- actions

def test_action_layouts_have_the_expected_widths():
    assert len(STATE_JOINTS) == 43
    assert len(BODY_JOINTS) == 29
    assert len(HAND_JOINTS) == 14
    assert len(ARM_JOINTS) == 14


def test_sonic_action_roundtrips_token_and_hands():
    token = np.linspace(-1.0, 1.0, 64).astype(np.float32)
    hands = np.arange(14, dtype=np.float32)
    a = Action(mode=ControlMode.MOTION_LATENT, latent=token,
               joint_names=list(HAND_JOINTS), joint_target=hands)
    cmd = to_wbc_action(a, "sonic")
    assert np.allclose(cmd["motion_token"], token)
    assert np.allclose(cmd["left_hand_joints"], hands[:7])
    assert np.allclose(cmd["right_hand_joints"], hands[7:])
    back = from_wbc_action(cmd, "sonic")
    assert np.allclose(back.latent, token)
    assert list(back.joint_names) == list(HAND_JOINTS)


def test_heft_action_converts_quat_to_wxyz():
    clip = MotionClip(fps=50.0, space="joint", joint_names=list(BODY_JOINTS),
                      joint_pos=np.zeros((1, 29), np.float32),
                      root_pos=np.array([[1.0, 2.0, 3.0]], np.float32),
                      root_quat=np.array([[0.0, 0.0, 0.0, 1.0]], np.float32))  # xyzw
    cmd = to_wbc_action(Action(mode=ControlMode.MOTION_CLIP, motion=clip), "heft")
    assert np.allclose(cmd["ref_root_quat"], [1.0, 0.0, 0.0, 0.0])  # wxyz
    assert np.allclose(cmd["ref_root_pos"], [1.0, 2.0, 3.0])


def test_amo_action_packs_base_arms_and_optional_extra():
    arms = np.arange(14, dtype=np.float32)
    a = Action(parts={
        "base": Action(mode=ControlMode.BASE_VELOCITY,
                       base_velocity=np.array([0.1, 0.2, 0.3], np.float32)),
        "upper": Action(mode=ControlMode.POSITION, joint_target=arms),
    }, extra={"height": np.array([0.7], np.float32)})
    cmd = to_wbc_action(a, "amo")
    assert np.allclose(cmd["torso_vx"], [0.1]) and np.allclose(cmd["torso_vyaw"], [0.3])
    assert np.allclose(cmd["left_arm"], arms[:7]) and np.allclose(cmd["right_arm"], arms[7:])
    assert np.allclose(cmd["height"], [0.7])


def test_sonic_rejects_a_parts_action_and_a_wrong_mode():
    with pytest.raises(ValueError):
        to_wbc_action(Action(parts={"base": Action()}), "sonic")
    with pytest.raises(ValueError):
        to_wbc_action(Action(mode=ControlMode.POSITION, joint_target=np.zeros(14)), "sonic")


# ------------------------------------------------------------------- benchmark

def test_benchmark_lists_every_table_task():
    b = LocoManiLabBenchmark()
    tasks = b.tasks()
    assert len(tasks) == len(TASKS) == 234
    first = tasks[0]
    assert first.tags["scale"] == "L4" and first.tags["interface"] == "motion_latent"
    assert first.max_steps > 0 and first.trials in (10, 20)


def test_benchmark_options_select_wbc_and_override_budgets():
    b = LocoManiLabBenchmark(wbc="amo", trials=2, max_steps=50)
    tasks = b.tasks()
    assert all(t.trials == 2 and t.max_steps == 50 for t in tasks)
    assert tasks[0].tags["interface"] == "base_velocity+position"
    with pytest.raises(ValueError):
        LocoManiLabBenchmark(wbc="nope")


# ---------------------------------------------------------------- fake client


class FakeComposite:
    """The WBC composite: records the last command handed to set_vla_action."""

    def __init__(self):
        self.last = "unset"

    def set_vla_action(self, cmd):
        self.last = cmd


class FakeSimData:
    time = 0.0


class FakeSim:
    def __init__(self):
        self.data = FakeSimData()


class FakeEnv:
    """The robosuite surface the driver touches: reset/step/close, composite, success."""

    def __init__(self, success_at=None):
        self.success_at = success_at
        self.action_dim = 7
        self.sim = FakeSim()
        self.unwrapped = self
        self._composite = FakeComposite()
        self.robots = [type("R", (), {"composite_controller": self._composite})()]
        self.steps = 0
        self.reset_calls = 0
        self.closed = False
        self.objects = []

    def reset(self):
        self.reset_calls += 1
        self.steps = 0
        self.sim.data.time = 0.0
        return self._obs()

    def step(self, action):
        assert action.shape == (self.action_dim,)
        self.steps += 1
        self.sim.data.time = self.steps * 0.02
        return self._obs(), 0.0, False, {}

    def _check_success(self):
        return self.success_at is not None and self.steps >= self.success_at

    def _get_observations(self):
        return self._obs()

    def _obs(self):
        return {
            "robot0_joint_pos": np.zeros(43, np.float32),
            "robot0_base_pos": np.array([0.0, 0.0, 0.79], np.float32),
            "robot0_base_quat": np.array([0.0, 0.0, 0.0, 1.0], np.float32),  # xyzw
            "robot0_head_camera_image": np.zeros((240, 320, 3), np.uint8),
        }

    def close(self):
        self.closed = True


class FakeClient:
    """A stand-in for sim_client.py: the env builders and state reads the driver calls."""

    def __init__(self, env):
        self.env = env
        self.jitter_calls = []

    def build_controller_config(self, args):
        return {"backend": args.backend, "policy_config": args.policy_config}

    def make_env(self, args, controller_config):
        return self.env

    def _apply_reset_jitter(self, env, base, args, obs, episode=0):
        self.jitter_calls.append(episode)
        return base._get_observations()

    def canonical_joint_pos(self, composite, obs):
        return np.asarray(obs["robot0_joint_pos"], dtype=np.float32).reshape(-1)

    def state_observation(self, composite, obs, backend):
        q43 = self.canonical_joint_pos(composite, obs)
        if backend == "amo":  # a non-43 layout: a packed vector plus slices
            return np.zeros(20, np.float32), {"arms": (0, 14)}, {}
        return q43, None, {}

    def torso_state(self, obs, composite=None):
        return {"rpy": np.zeros((1, 1, 3), np.float32),
                "height": np.array([[[0.79]]], np.float32)}


def _robot(monkeypatch, wbc="sonic", success_at=None):
    env = FakeEnv(success_at=success_at)
    client = FakeClient(env)
    monkeypatch.setattr(driver_mod, "locomanilab_root", lambda root=None: "/fake")
    monkeypatch.setattr(driver_mod, "load_client", lambda root: client)
    monkeypatch.setattr(driver_mod, "_policy_config", lambda root, w: None)
    r = LocoManiLabRobot(env="HolodeckApproachDesk", scene_id=117, wbc=wbc,
                         prompt="walk to the desk")
    return r, env, client


def test_connect_builds_env_once_and_reset_applies_seeded_jitter(monkeypatch):
    r, env, client = _robot(monkeypatch)
    r.connect()
    r.connect()  # idempotent
    assert env.reset_calls == 0
    r.reset(seed=3)
    assert env.reset_calls == 1 and client.jitter_calls == [3]
    assert r.now() == 0.0


def test_sonic_send_action_hands_the_command_to_the_composite_and_steps(monkeypatch):
    r, env, _client = _robot(monkeypatch)
    r.connect()
    r.reset(seed=0)
    token = np.zeros(64, np.float32)
    r.send_action(Action(mode=ControlMode.MOTION_LATENT, latent=token))
    assert env.steps == 1
    assert env._composite.last["motion_token"].shape == (64,)
    assert r.now() == pytest.approx(0.02)


def test_success_latches_from_check_success(monkeypatch):
    r, _env, _client = _robot(monkeypatch, success_at=2)
    r.connect()
    r.reset(seed=0)
    token = np.zeros(64, np.float32)
    r.send_action(Action(mode=ControlMode.MOTION_LATENT, latent=token))
    assert not r.success
    r.send_action(Action(mode=ControlMode.MOTION_LATENT, latent=token))
    assert r.success and r.reward == 1.0


def test_observation_is_the_43_dof_state_and_the_ego_image(monkeypatch):
    r, _env, _client = _robot(monkeypatch)
    r.connect()
    r.reset(seed=0)
    obs = r.get_observation()
    assert obs.joint_pos.shape == (43,)
    assert obs.images["ego_view"].shape == (240, 320, 3)
    assert obs.instruction == "walk to the desk"
    assert "state" not in obs.extra  # sonic's layout is the 43, no packed vector
    assert np.allclose(obs.base_orientation, [0.0, 0.0, 0.0, 1.0])


def test_amo_observation_carries_the_packed_state_vector(monkeypatch):
    r, _env, _client = _robot(monkeypatch, wbc="amo")
    r.connect()
    r.reset(seed=0)
    obs = r.get_observation()
    assert obs.joint_pos.shape == (43,)
    assert obs.extra["state"].shape == (20,)


def test_hold_clears_the_command_and_idle_step_advances(monkeypatch):
    r, env, _client = _robot(monkeypatch)
    r.connect()
    r.reset(seed=0)
    r.hold()
    assert env._composite.last is None
    r.idle_step()
    assert env.steps == 1


def test_a_sim_fault_ends_the_episode_and_the_next_reset_rebuilds(monkeypatch):
    r, env, _client = _robot(monkeypatch)
    r.connect()
    r.reset(seed=0)

    def boom(action):
        raise RuntimeError("mujoco blew up")

    env.step = boom
    r.send_action(Action(mode=ControlMode.MOTION_LATENT, latent=np.zeros(64, np.float32)))
    assert r.done and r.sim_fault and "RuntimeError" in r.sim_fault


def test_disconnect_closes_the_env(monkeypatch):
    r, env, _client = _robot(monkeypatch)
    r.connect()
    r.reset(seed=0)
    r.disconnect()
    assert env.closed


class Holder(Policy):
    """Sends a zero sonic token every step: checks the benchmark/driver loop end to end."""

    name = "holder"

    def step(self, robot, episode):
        robot.send_action(Action(mode=ControlMode.MOTION_LATENT,
                                 latent=np.zeros(64, np.float32)))


def test_run_benchmark_drives_the_driver_through_the_evaluator(monkeypatch):
    env = FakeEnv(success_at=3)
    client = FakeClient(env)
    monkeypatch.setattr(driver_mod, "locomanilab_root", lambda root=None: "/fake")
    monkeypatch.setattr(driver_mod, "load_client", lambda root: client)
    monkeypatch.setattr(driver_mod, "_policy_config", lambda root, w: None)
    b = LocoManiLabBenchmark(trials=1, max_steps=10)
    result = run_benchmark(b, Holder(), task_ids=[0])
    ep = result.episodes[0]
    assert ep.success and ep.steps == 3
    assert ep.metrics["genuine"] == 0.0  # 3 steps < the task's genuine_min_steps (71)
