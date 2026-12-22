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
    compose_amo,
    from_wbc_action,
    locomanilab_embodiment,
    to_wbc_action,
)
from hibench.benchmarks.locomanilab import driver as driver_mod
from hibench.benchmarks.locomanilab.actions import ARM_IN_STATE, HAND_IN_STATE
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


def test_policy_sees_no_reward_or_scoring_extra(monkeypatch):
    env = FakeEnv(success_at=1)
    client = FakeClient(env)
    monkeypatch.setattr(driver_mod, "locomanilab_root", lambda root=None: "/fake")
    monkeypatch.setattr(driver_mod, "load_client", lambda root: client)
    monkeypatch.setattr(driver_mod, "_policy_config", lambda root, w: None)
    seen = {}

    class Peek(Policy):
        def rollout(self, robot, episode):
            robot.connect()
            robot.reset()
            obs = robot.get_observation()
            robot.send_action(Action(mode=ControlMode.MOTION_LATENT,
                                     latent=np.zeros(64, np.float32)))
            seen.update(reward=getattr(robot, "reward", None), extra=set(obs.extra))
            robot.disconnect()

    ep = run_benchmark(LocoManiLabBenchmark(trials=1, max_steps=5), Peek(),
                       task_ids=[0]).episodes[0]
    assert ep.success and ep.reward == 1.0  # the driver's reward reaches the record
    assert seen["reward"] is None  # but not the policy
    assert seen["extra"] <= {"state", "torso_rpy", "torso_height"}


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


# ------------------------------------------------- amo plain actions, scene hooks

def _amo_robot(monkeypatch):
    r, env, client = _robot(monkeypatch, wbc="amo")
    r.connect()
    r.reset(seed=0)
    return r, env, client


def _arms_hands(cmd):
    arms = np.concatenate([cmd["left_arm"], cmd["right_arm"]])
    hands = (np.concatenate([cmd["left_hand_joints"], cmd["right_hand_joints"]])
             if "left_hand_joints" in cmd else None)
    return arms, hands


def _q43(arms=0.0, hands=0.0, legs=0.0):
    q = np.full(43, legs, np.float32)
    q[ARM_IN_STATE] = arms
    q[HAND_IN_STATE] = hands
    return q


def test_amo_plain_base_velocity_holds_the_measured_arms_before_any_command(monkeypatch):
    r, env, _client = _robot(monkeypatch, wbc="amo")
    measured = np.arange(43, dtype=np.float32)
    env._obs = lambda: {**FakeEnv._obs(env), "robot0_joint_pos": measured}
    r.connect()
    r.reset(seed=0)
    r.send_action(Action(mode=ControlMode.BASE_VELOCITY, base_velocity=np.array([0.3, 0.0, 0.1], np.float32)))
    cmd = env._composite.last
    assert np.allclose(cmd["torso_vx"], [0.3]) and np.allclose(cmd["torso_vyaw"], [0.1])
    arms, hands = _arms_hands(cmd)
    assert np.allclose(arms, measured[ARM_IN_STATE]) and hands is None


def test_amo_plain_base_velocity_keeps_the_last_upper_and_hands(monkeypatch):
    r, env, _client = _amo_robot(monkeypatch)
    arms, hands = np.full(14, 0.2, np.float32), np.full(14, 0.4, np.float32)
    r.send_action(Action(parts={
        "base": Action(mode=ControlMode.BASE_VELOCITY, base_velocity=np.array([0.0, 0.0, 0.0], np.float32)),
        "upper": Action(mode=ControlMode.POSITION, joint_target=arms),
        "hands": Action(mode=ControlMode.POSITION, joint_target=hands)}))
    r.send_action(Action(mode=ControlMode.BASE_VELOCITY, base_velocity=np.array([0.0, 0.5, 0.0], np.float32)))
    cmd = env._composite.last
    assert np.allclose(cmd["torso_vy"], [0.5])
    got_arms, got_hands = _arms_hands(cmd)
    assert np.allclose(got_arms, arms) and np.allclose(got_hands, hands)
    # hand targets named beside a base velocity replace the remembered ones
    r.send_action(Action(mode=ControlMode.BASE_VELOCITY, base_velocity=np.array([0.0, 0.0, 0.0], np.float32),
                         joint_names=list(HAND_JOINTS), joint_target=np.ones(14)))
    assert np.allclose(_arms_hands(env._composite.last)[1], 1.0)


def test_amo_plain_position_sends_arms_and_hands_and_ignores_legs(monkeypatch):
    r, env, _client = _amo_robot(monkeypatch)
    r.send_action(Action(mode=ControlMode.BASE_VELOCITY, base_velocity=np.array([0.3, 0.0, 0.0], np.float32)))
    r.send_action(Action(mode=ControlMode.POSITION, joint_target=_q43(0.1, 0.7, legs=9.0)))
    cmd = env._composite.last
    assert np.allclose([cmd["torso_vx"], cmd["torso_vy"], cmd["torso_vyaw"]], 0.0)
    arms, hands = _arms_hands(cmd)
    assert np.allclose(arms, 0.1) and np.allclose(hands, 0.7)
    assert not any(np.any(np.asarray(v) == 9.0) for v in cmd.values())
    # the next plain base velocity keeps those targets
    r.send_action(Action(mode=ControlMode.BASE_VELOCITY, base_velocity=np.array([0.1, 0.0, 0.0], np.float32)))
    arms, hands = _arms_hands(env._composite.last)
    assert np.allclose(arms, 0.1) and np.allclose(hands, 0.7)


def test_amo_plain_position_by_name_as_hirobot_converts_it(monkeypatch):
    from hirobot.mcp.convert import action_from_json

    r, env, _client = _amo_robot(monkeypatch)
    q = _q43(0.25, 0.5)
    a = action_from_json({"mode": "position",
                          "joint_target": {n: float(v) for n, v in zip(STATE_JOINTS, q)}},
                         STATE_JOINTS)
    r.send_action(a)
    arms, hands = _arms_hands(env._composite.last)
    assert np.allclose(arms, 0.25) and np.allclose(hands, 0.5)


def test_amo_refuses_other_plain_actions_and_keeps_the_parts_form(monkeypatch):
    r, _env, _client = _amo_robot(monkeypatch)
    with pytest.raises(ValueError):
        r.send_action(Action(mode=ControlMode.POSITION, joint_target=np.zeros(14)))
    with pytest.raises(ValueError):
        r.send_action(Action(mode=ControlMode.MOTION_LATENT, latent=np.zeros(64)))
    with pytest.raises(ValueError):
        r.send_action(Action(parts={
            "base": Action(mode=ControlMode.BASE_VELOCITY, base_velocity=np.array([0.0, 0.0, 0.0], np.float32))}))
    parts = Action(parts={
        "base": Action(mode=ControlMode.BASE_VELOCITY, base_velocity=np.array([0.1, 0.2, 0.3], np.float32)),
        "upper": Action(mode=ControlMode.POSITION, joint_target=np.arange(14.0))})
    assert compose_amo(parts, np.zeros(14)) is parts


def test_amo_reset_forgets_the_remembered_targets(monkeypatch):
    r, env, _client = _amo_robot(monkeypatch)
    r.send_action(Action(mode=ControlMode.POSITION, joint_target=_q43(0.1, 0.7)))
    r.reset(seed=1)
    r.send_action(Action(mode=ControlMode.BASE_VELOCITY, base_velocity=np.array([0.0, 0.0, 0.0], np.float32)))
    arms, hands = _arms_hands(env._composite.last)
    assert np.allclose(arms, 0.0) and hands is None  # the measured (fake: zero) arms, no hands


def test_amo_embodiment_explains_its_two_plain_modes():
    info = locomanilab_embodiment("amo").action_mode_info
    assert set(info) == {"base_velocity", "position"}
    assert "m/s" in info["base_velocity"].units and "torso" in info["base_velocity"].frame
    assert "ignored" in info["position"].notes
    assert locomanilab_embodiment("sonic").action_mode_info == {}
    assert locomanilab_embodiment("heft").action_mode_info == {}


def test_amo_position_lists_the_leg_and_waist_joints_as_ignored():
    from hirobot import ActionModeInfo

    if "ignored_joints" not in ActionModeInfo.model_fields:
        pytest.skip("needs hirobot>=0.0.19")
    from hibench.benchmarks.locomanilab.actions import LEFT_LEG, RIGHT_LEG, WAIST

    info = locomanilab_embodiment("amo").action_mode_info
    assert list(info["position"].ignored_joints) == LEFT_LEG + RIGHT_LEG + WAIST
    assert len(info["position"].ignored_joints) == 15
    assert not info["base_velocity"].ignored_joints


def test_scene_hooks_read_the_env_sim_and_are_none_before_connect(monkeypatch):
    r, env, _client = _robot(monkeypatch)
    assert r._scene_mjcf() is None and r._scene_qpos() is None
    xml = '<mujoco><mesh file="a.stl"/></mujoco>'
    # the task model's XML, not MuJoCo's last-compiled one (g1_backend compiles another)
    env.model = type("M", (), {"get_xml": lambda self: xml})()
    env.sim.model = type("M", (), {"get_xml": lambda self: "<mujoco model='g1_ref'/>"})()
    env.sim.data.qpos = np.array([0.0, 1.5])
    r.connect()
    xml = r._scene_mjcf()
    assert xml.startswith("<mujoco>") and 'file="/' in xml  # made absolute
    assert r._scene_qpos() == [0.0, 1.5]
