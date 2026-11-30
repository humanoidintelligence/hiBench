"""SIMPLE benchmark and driver against a fake env and WBC (no SIMPLE, Isaac or torch needed)."""

from __future__ import annotations

import json
import math

import numpy as np
import pytest
from hirobot import Action, ControlMode

from hibench import IdlePolicy, Policy, make_benchmark, run_benchmark
from hibench.benchmarks.simple import (
    ALL_JOINTS,
    UPPER_JOINTS,
    action_to_psi0,
    make_action,
    psi0_to_action,
    wbc_command,
)
from hibench.benchmarks.simple import driver as drv
from hibench.benchmarks.simple.driver import SimpleRobot, load_episode_configs, yaw_of
from hibench.benchmarks.simple.tasks import TASKS

ENV = "G1WholebodyXMovePickTeleop-v0"
YAW = 0.3  # the fake base's heading


def _quat_wxyz(yaw):
    return np.array([math.cos(yaw / 2), 0.0, 0.0, math.sin(yaw / 2)])


class FakeRobotPart:
    def __init__(self, stable_after):
        self.stable_after = stable_after
        self.checks = 0

    @property
    def stabilized(self):
        self.checks += 1
        return self.checks > self.stable_after

    def prepare_obs(self):
        return {"floating_base_pose": np.r_[[0.0, 0.0, 0.79], _quat_wxyz(YAW)],
                "floating_base_vel": np.arange(6.0)}


class FakeTask:
    def __init__(self, stable_after):
        self.robot = FakeRobotPart(stable_after)
        self.instruction = ""
        self.success_criteria = 0.9
        self.metadata = {"success_criteria": 0.9}


class FakeRaw:
    """SonicLocoManipEnv stand-in: success after ``success_at`` steps (stabilisation included)."""

    def __init__(self, success_at=None, stable_after=5, isaac=True):
        self.task = FakeTask(stable_after)
        self.isaac = object() if isaac else None
        self.render_isaac = True
        self.sync_isaac_every_substep = True
        self.success_at = success_at
        self.steps = []  # (cmd, render_isaac)
        self.resets = []
        self.refreshes = 0
        self.closed = False

    @property
    def unwrapped(self):
        return self

    def _obs(self, isaac):
        n = len(self.steps)
        img = np.full((360, 640, 3), n % 256, dtype=np.uint8)
        return {"joint_qpos": np.arange(43, dtype=np.float32) + n,
                "head_stereo_left": img, "head_stereo_right": img + 1, "isaac": isaac}

    def reset(self, options=None):
        self.resets.append(options["state_dict"])
        self.task.robot.checks = 0
        self.task.instruction = options["state_dict"]["instruction"]
        self.steps.clear()
        return self._obs(self.render_isaac), {}

    def step(self, cmd):
        self.steps.append((cmd, self.render_isaac))
        done = self.success_at is not None and len(self.steps) >= self.success_at
        return self._obs(self.render_isaac), float(done), done, False, {}

    def refresh_obs(self):
        self.refreshes += 1
        return self._obs(self.render_isaac)

    def close(self):
        self.closed = True


class FakeWbc:
    """SonicWbc stand-in that records what the driver asks of it."""

    def __init__(self):
        self.default_upper = np.full(len(UPPER_JOINTS), 0.1)
        self.calls = []  # (t, upper, nav, height, ramp_s)
        self.resets = []
        self.started = 0

    def reset(self, t):
        self.resets.append(t)

    def start_episode(self):
        self.started += 1

    def command(self, t, upper, nav, height, ramp_s=None):
        self.calls.append((t, np.array(upper), np.array(nav), height, ramp_s))
        return ("cmd", len(self.calls))


def _configs(n=10):
    return {i: {"instruction": f"pick up thing {i}", "episode": i} for i in range(n)}


def _robot(raw=None, **kwargs):
    raw = raw or FakeRaw()
    wbc = FakeWbc()
    robot = _fake(SimpleRobot(**kwargs), raw, wbc)
    robot.connect()
    return robot, raw, wbc


def _fake(robot, raw, wbc):
    robot._load_configs = _configs
    robot._create_env = lambda: (raw, wbc)
    return robot


def _upper(v=0.2):
    return np.full(len(UPPER_JOINTS), v)


# ---------------------------------------------------------------- actions


def test_joint_layout():
    assert len(UPPER_JOINTS) == 31 and len(ALL_JOINTS) == 43
    assert len(set(ALL_JOINTS)) == 43
    assert ALL_JOINTS[12:15] == ["waist_yaw_joint", "waist_roll_joint", "waist_pitch_joint"]
    assert ALL_JOINTS[-1] == "right_hand_middle_1_joint"


def test_wbc_command_unpacks_and_refuses_missing():
    a = make_action(_upper(), 0.3, -0.1, target_yaw=1.0, turning=1.0, base_height=0.7)
    q, nav, h = wbc_command(a)
    np.testing.assert_allclose(q, _upper())
    np.testing.assert_allclose(nav, [0.3, -0.1, 1.0, 1.0])
    assert h == 0.7
    for key in ("base_height", "target_yaw", "turning"):
        extra = dict(a.extra)
        del extra[key]
        with pytest.raises(ValueError, match=key):
            wbc_command(Action(parts=a.parts, extra=extra))
    with pytest.raises(ValueError, match="parts"):
        wbc_command(Action(parts={"upper": a.parts["upper"]}, extra=a.extra))
    short = Action(parts={"upper": Action(joint_target=np.zeros(30)), "base": a.parts["base"]},
                   extra=a.extra)
    with pytest.raises(ValueError, match="31"):
        wbc_command(short)
    bad = Action(parts=a.parts, extra={**a.extra, "turning": float("nan")})
    with pytest.raises(ValueError, match="non-finite"):
        wbc_command(bad)


def test_psi0_round_trip_and_layout():
    vec = np.arange(36, dtype=float)
    a = psi0_to_action(vec)
    np.testing.assert_allclose(action_to_psi0(a), vec)
    q, nav, h = wbc_command(a)
    # waist yaw, roll, pitch come from Psi0 slots 30, 28, 29
    np.testing.assert_allclose(q[:3], [30, 28, 29])
    np.testing.assert_allclose(q[3:17], np.arange(14, 28))  # arms
    # left hand thumb 0-2, index 0-1, middle 0-1 from Psi0 0-2, 5-6, 3-4
    np.testing.assert_allclose(q[17:24], [0, 1, 2, 5, 6, 3, 4])
    np.testing.assert_allclose(q[24:31], np.arange(7, 14))  # right hand: joint order as is
    assert h == 31
    np.testing.assert_allclose(nav, [32, 33, 34, 35])
    with pytest.raises(ValueError, match="36"):
        psi0_to_action(np.zeros(35))


# ----------------------------------------------------------------- driver


def test_reset_replays_eval_episode_and_stabilises():
    robot, raw, wbc = _robot(FakeRaw(stable_after=5))
    robot.reset(3)
    assert raw.resets[-1]["episode"] == 3
    assert robot.instruction == "pick up thing 3"
    # stabilised once `stabilized` turned true (6th check): 5 steps, not episode steps
    assert robot.stabilize_steps == 5 and len(raw.steps) == 5
    assert wbc.resets == [0.0] and wbc.started == 1
    assert wbc.calls[0][4] == 2.0 and all(c[4] is None for c in wbc.calls[1:])  # 2 s ramp first
    assert [c[0] for c in wbc.calls] == pytest.approx([i * 0.02 for i in range(5)])
    np.testing.assert_allclose(wbc.calls[0][2], [0, 0, 0, 0])
    # on-query: stabilisation without Isaac, then one Isaac refresh of the settled state
    assert not any(isaac for _, isaac in raw.steps)
    assert raw.refreshes == 1 and raw.sync_isaac_every_substep is False
    with pytest.raises(ValueError, match="not 10"):
        robot.reset(10)


def test_stabilisation_is_capped():
    robot, _, _ = _robot(FakeRaw(stable_after=10_000))
    robot.reset(0)
    assert robot.stabilize_steps == drv.MAX_STABILIZE_STEPS


def test_observation_layout_and_on_query_render():
    robot, raw, _ = _robot()
    robot.reset(0)
    obs = robot.get_observation()
    assert obs.joint_pos.shape == (43,)
    assert set(obs.images) == {"head_stereo_left", "head_stereo_right"}
    assert obs.images["head_stereo_left"].shape == (360, 640, 3)
    assert yaw_of(obs.base_orientation[[3, 0, 1, 2]]) == pytest.approx(YAW, abs=1e-6)
    assert obs.instruction == "pick up thing 0"
    assert obs.extra["base_height_command"] == pytest.approx(0.74)
    refreshes = raw.refreshes
    robot.send_action(make_action(_upper(), target_yaw=YAW))
    assert raw.steps[-1][1] is False  # the step itself renders no Isaac
    robot.send_action(make_action(_upper(), target_yaw=YAW))
    assert raw.refreshes == refreshes  # nobody looked
    robot.get_observation()
    robot.get_observation()
    assert raw.refreshes == refreshes + 1  # one render for the state that was read


def test_always_render_renders_every_step():
    robot, raw, _ = _robot(isaac_render="always")
    robot.reset(0)
    assert all(isaac for _, isaac in raw.steps) and raw.refreshes == 0
    robot.send_action(make_action(_upper(), target_yaw=YAW))
    robot.get_observation()
    assert raw.steps[-1][1] is True and raw.refreshes == 0


def test_actions_reach_the_wbc_on_sim_time():
    robot, _, wbc = _robot()
    robot.reset(0)
    t0 = robot.now()
    robot.send_action(make_action(_upper(0.5), 0.4, 0.0, target_yaw=1.2, turning=1.0,
                                  base_height=0.7))
    t, upper, nav, height, ramp = wbc.calls[-1]
    assert t == pytest.approx(t0) and ramp is None
    np.testing.assert_allclose(upper, _upper(0.5))
    np.testing.assert_allclose(nav, [0.4, 0.0, 1.0, 1.2])
    assert height == 0.7 and robot.now() == pytest.approx(t0 + 0.02)
    assert robot.get_observation().extra["base_height_command"] == pytest.approx(0.7)


def test_position_hold_stands_still_and_idle_repeats_hold():
    robot, raw, wbc = _robot()
    robot.reset(0)
    robot.send_action(make_action(_upper(0.5), 0.4, target_yaw=2.0, turning=1.0,
                                  base_height=0.7))
    q = np.arange(43, dtype=float)
    robot.send_action(Action(mode=ControlMode.POSITION, joint_target=q))
    _, upper, nav, height, _ = wbc.calls[-1]
    np.testing.assert_allclose(upper, q[12:])
    np.testing.assert_allclose(nav, [0, 0, 0, YAW])
    assert height == 0.7  # the last commanded height is kept
    with pytest.raises(ValueError, match="43"):
        robot.send_action(Action(mode=ControlMode.POSITION, joint_target=np.zeros(31)))
    robot.send_action(make_action(_upper(0.5), 0.4, target_yaw=2.0, turning=1.0))
    n = len(raw.steps)
    robot.hold()
    assert len(raw.steps) == n  # hold steps nothing
    robot.idle_step()
    _, upper, nav, _, _ = wbc.calls[-1]
    np.testing.assert_allclose(nav, [0, 0, 0, YAW])
    np.testing.assert_allclose(upper, _upper(0.5))


def test_success_latches_and_threshold_override():
    robot, raw, _ = _robot(FakeRaw(stable_after=2, success_at=4), success_criteria=0.5)
    assert raw.task.success_criteria == 0.5 and raw.task.metadata["success_criteria"] == 0.5
    robot.reset(0)
    assert not robot.success  # stabilisation steps never count as success
    robot.send_action(make_action(_upper(), target_yaw=YAW))
    assert not robot.success
    robot.send_action(make_action(_upper(), target_yaw=YAW))
    assert robot.success and robot.done


def test_disconnect_defers_isaac_close_to_exit(monkeypatch):
    # Closing SIMPLE's env closes the SimulationApp, which ends the process.
    deferred = []
    monkeypatch.setattr("hibench.benchmarks.simple.driver.atexit.register", deferred.append)
    robot, raw, _ = _robot()
    robot.disconnect()
    assert not raw.closed and len(deferred) == 1
    deferred[0]()
    assert raw.closed
    robot.disconnect()  # already disconnected: nothing more to close
    assert len(deferred) == 1


def test_disconnect_closes_mujoco_only_env_now():
    robot, raw, _ = _robot(FakeRaw(isaac=False))
    robot.disconnect()
    assert raw.closed


def test_default_threshold_left_alone():
    _, raw, _ = _robot()
    assert raw.task.success_criteria == 0.9 and raw.task.metadata["success_criteria"] == 0.9


def test_load_episode_configs(tmp_path):
    rows = [{"episode_index": i, "length": 1, "environment_config": json.dumps(
        {"i": i, "dr_state_dict": {"scene": {"uid": "hssd:102344280"}}})} for i in (1, 0)]
    (tmp_path / "episodes.jsonl").write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    configs = load_episode_configs(tmp_path)
    assert sorted(configs) == [0, 1] and configs[1]["i"] == 1
    assert configs[0]["dr_state_dict"]["scene"]["uid"] == "hssd:scene3"


# -------------------------------------------------------------- benchmark


def test_benchmark_tasks_and_options():
    bench = make_benchmark("simple")
    tasks = bench.tasks()
    assert len(tasks) == 12 and len(TASKS) == 12
    assert tasks[0].name == "XMovePick" and tasks[0].max_steps == 800 and tasks[0].trials == 10
    assert tasks[4].name == "CloseDoor" and tasks[4].max_steps == 450
    assert tasks[4].tags["success"] == "0.5" and tasks[0].tags["success"] == "0.9"
    assert {t.tags["level"] for t in tasks} == {"dr-level-0"}
    uniform = make_benchmark("simple", success=0.5, level="dr-level-hard", trials=2,
                             max_steps=5)
    assert {t.tags["success"] for t in uniform.tasks()} == {"0.5"}
    assert {t.max_steps for t in uniform.tasks()} == {5}
    assert uniform.tasks()[0].trials == 2
    for bad in ({"level": "dr-level-3"}, {"success": "half"}, {"trials": 11}):
        with pytest.raises(ValueError):
            make_benchmark("simple", **bad)


def _fake_bench(monkeypatch, raw_factory, **options):
    bench = make_benchmark("simple", **options)

    real = bench.make_robot
    monkeypatch.setattr(bench, "make_robot",
                        lambda task: _fake(real(task), raw_factory(), FakeWbc()))
    return bench


def test_idle_run_ends_at_budget(monkeypatch):
    bench = _fake_bench(monkeypatch, FakeRaw, trials=2, max_steps=7)
    result = run_benchmark(bench, IdlePolicy(), task_ids=[0])
    eps = result.episodes
    assert [e.seed for e in eps] == [0, 1]
    assert all(e.steps == 7 and not e.success and e.ended == "max_steps" for e in eps)
    assert all(e.metrics["stabilize_steps"] == 5 for e in eps)


def test_run_scores_success(monkeypatch):
    def walker(obs, episode):
        return make_action(_upper(), 0.3, target_yaw=YAW)

    bench = _fake_bench(monkeypatch, lambda: FakeRaw(stable_after=2, success_at=5), trials=1)
    result = run_benchmark(bench, Policy(act=walker), task_ids=[0])
    ep = result.episodes[0]
    assert ep.success and ep.ended == "success" and ep.steps == 3


def test_import_needs_no_simulator():
    import sys

    assert "simple" not in sys.modules and "isaacsim" not in sys.modules
