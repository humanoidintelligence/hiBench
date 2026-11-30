"""HandsOn benchmark and driver against a fake EEF52 backend (no Isaac Sim needed)."""

from __future__ import annotations

import importlib.util

import numpy as np
import pytest
from hirobot import Action, ControlMode

from hibench import IdlePolicy, Policy, run_benchmark
from hibench.benchmarks.handson import (
    CORE,
    TASKS,
    TRANSFER,
    HandsOnBenchmark,
    HandsOnRobot,
    handson_embodiment,
    public_seed,
)
from hibench.benchmarks.handson.driver import (
    ACTION_DIM,
    LEFT_HAND_JOINTS,
    RIGHT_HAND_JOINTS,
    STATE_DIM,
    HandsOnBackend,
    rotvec_to_xyzw,
    state_to_ee_poses,
    xyzw_to_rotvec,
)


def _make_state() -> np.ndarray:
    """A distinctive measured EEF52 state: right block then left block."""
    state = np.zeros(STATE_DIM, dtype=np.float32)
    state[0:3] = [0.1, -0.2, 0.3]        # right palm xyz
    state[3:6] = [0.0, 0.0, 0.5]         # right palm rotvec
    state[6:26] = np.arange(20) * 0.01   # right fingers
    state[26:29] = [0.4, 0.5, 0.6]       # left palm xyz
    state[29:32] = [0.1, 0.0, 0.0]       # left palm rotvec
    state[32:52] = np.arange(20) * 0.02  # left fingers
    return state


class FakeBackend:
    """Records EEF52 commands; reports success once ``success_at`` ticks have run."""

    def __init__(self, robot, success_at=None):
        self.robot = robot
        self.success_at = success_at
        self.resets: list[int] = []
        self.commands: list[np.ndarray] = []
        self.closed = False
        self._state = _make_state()

    def connect(self):
        pass

    def _pack(self, succeed):
        return {
            "state": self._state.copy(),
            "images": {v: np.zeros((h, w, 3), np.uint8)
                       for v, (w, h) in _VIEW_HW.items() if v in self.robot.camera_names},
            "succeed": succeed,
            "terminated": succeed,
            "truncated": False,
        }

    def reset(self, seed):
        self.resets.append(int(seed))
        self.commands.clear()
        return self._pack(False)

    def step(self, action):
        self.commands.append(np.asarray(action, np.float64).copy())
        done = self.success_at is not None and len(self.commands) >= self.success_at
        return self._pack(done)

    def close(self):
        self.closed = True


_VIEW_HW = {"front": (854, 480), "wrist_left": (848, 480), "wrist_right": (848, 480)}


def _robot(task="t12_load_and_start_microwave", success_at=None, **kw):
    fakes = []

    def factory(robot):
        fakes.append(FakeBackend(robot, success_at))
        return fakes[-1]

    robot = HandsOnRobot(task, backend=factory, **kw)
    robot.connect()
    return robot, fakes[0]


# ----------------------------------------------------------------- protocol


def test_task_table_counts_and_splits():
    assert len(TASKS) == 66 and len(CORE) == 50 and len(TRANSFER) == 16
    assert CORE[0].name == "t01_align_blocks_in_midair"
    assert all(t.name.startswith("t") for t in CORE)
    assert all(t.name.startswith("eval_") for t in TRANSFER)
    cats = {t.category for t in TRANSFER}
    assert cats == {"transfer_comb", "transfer_flex", "transfer_gen"}
    assert all(t.steps > 0 and t.prompt for t in TASKS)


def test_public_seed_matches_frozen_universe():
    # First four bytes of sha256(["handson-eval-v1","public",task,trial]) & 0x7fffffff.
    assert public_seed("t01_align_blocks_in_midair", 0) == 229608639
    assert public_seed("t24_place_ball_in_bowl", 0) != public_seed("t24_place_ball_in_bowl", 1)
    assert public_seed("t12_load_and_start_microwave", 5) < 2**31


def test_benchmark_tasks_and_tags():
    allb = HandsOnBenchmark().tasks()
    assert len(allb) == 66
    assert allb[0].name == "t01_align_blocks_in_midair"
    assert allb[0].trials == 100 and allb[0].tags["suite"] == "core"
    assert allb[0].tags["scale"] == "L2" and allb[0].tags["interface"] == "cartesian"
    transfer = [t for t in allb if t.tags["suite"] == "transfer"]
    assert len(transfer) == 16 and all(t.trials == 50 for t in transfer)
    assert HandsOnBenchmark(split="core").tasks().__len__() == 50
    assert len(HandsOnBenchmark(split="transfer").tasks()) == 16
    capped = HandsOnBenchmark(trials=3, max_steps=7).tasks()
    assert capped[0].trials == 3 and capped[0].max_steps == 7
    with pytest.raises(ValueError):
        HandsOnBenchmark(split="nope").tasks()
    with pytest.raises(ValueError):
        HandsOnBenchmark(trials=0).tasks()
    assert HandsOnBenchmark.report_groups == ("suite", "category")


def test_episode_seed_follows_handson_public_rule():
    bench = HandsOnBenchmark()
    task = bench.tasks()[0]
    assert bench.episode_seed(task, 7) == public_seed(task.name, 7)


# ----------------------------------------------------------------- embodiment


def test_embodiment_shape():
    e = handson_embodiment()
    assert len(e.joints) == 40
    assert [ee.name for ee in e.end_effectors] == ["right_hand", "left_hand"]
    assert len(e.end_effectors[0].joints) == 20
    assert e.control_hz == 30
    assert {c.name for c in e.cameras} == {"front", "wrist_left", "wrist_right"}
    with pytest.raises(ValueError):
        handson_embodiment(["front", "nope"])


def test_quaternion_round_trip():
    rv = np.array([0.1, -0.3, 0.7])
    np.testing.assert_allclose(xyzw_to_rotvec(rotvec_to_xyzw(rv)), rv, atol=1e-10)


def test_state_to_ee_poses_splits_right_then_left():
    poses = state_to_ee_poses(_make_state())
    np.testing.assert_allclose(poses["right_hand"][:3], [0.1, -0.2, 0.3], atol=1e-6)
    np.testing.assert_allclose(poses["left_hand"][:3], [0.4, 0.5, 0.6], atol=1e-6)
    np.testing.assert_allclose(poses["right_hand"][3:], rotvec_to_xyzw([0, 0, 0.5]), atol=1e-6)


# ----------------------------------------------------------------- observe


def test_observation_layout():
    robot, _ = _robot()
    robot.reset(0)
    obs = robot.get_observation()
    assert obs.joint_pos.shape == (40,)
    # First 20 are right fingers (0,.01,...), next 20 left fingers (0,.02,...).
    np.testing.assert_allclose(obs.joint_pos[:20], np.arange(20) * 0.01, atol=1e-6)
    np.testing.assert_allclose(obs.joint_pos[20:], np.arange(20) * 0.02, atol=1e-6)
    assert set(obs.images) == {"front", "wrist_left", "wrist_right"}
    assert obs.images["front"].shape == (480, 854, 3)
    assert obs.images["wrist_left"].shape == (480, 848, 3)
    assert obs.extra["eef52_state"].shape == (52,)
    assert obs.instruction  # the canonical task prompt
    assert set(obs.ee_poses) == {"right_hand", "left_hand"}


# ----------------------------------------------------------------- command


def test_cartesian_action_assembles_eef52_command():
    robot, fake = _robot()
    robot.reset(0)
    right_rv, left_rv = [0.0, 0.0, 0.2], [0.0, 0.3, 0.0]
    robot.send_action(Action(
        mode=ControlMode.CARTESIAN,
        ee_targets={"right_hand": np.concatenate([[1.0, 1.1, 1.2], rotvec_to_xyzw(right_rv)]),
                    "left_hand": np.concatenate([[2.0, 2.1, 2.2], rotvec_to_xyzw(left_rv)])},
        joint_target=np.full(40, 0.5),
        joint_names=list(RIGHT_HAND_JOINTS + LEFT_HAND_JOINTS),
    ))
    cmd = fake.commands[-1]
    assert cmd.shape == (ACTION_DIM,)
    np.testing.assert_allclose(cmd[0:3], [1.0, 1.1, 1.2], atol=1e-6)
    np.testing.assert_allclose(cmd[3:6], right_rv, atol=1e-6)
    np.testing.assert_allclose(cmd[6:26], 0.5, atol=1e-6)
    np.testing.assert_allclose(cmd[26:29], [2.0, 2.1, 2.2], atol=1e-6)
    np.testing.assert_allclose(cmd[29:32], left_rv, atol=1e-6)


def test_cartesian_without_fingers_holds_measured():
    robot, fake = _robot()
    robot.reset(0)
    robot.send_action(Action(
        mode=ControlMode.CARTESIAN,
        ee_targets={"right_hand": np.array([0, 0, 0, 0, 0, 0, 1.0]),
                    "left_hand": np.array([0, 0, 0, 0, 0, 0, 1.0])},
    ))
    cmd = fake.commands[-1]
    np.testing.assert_allclose(cmd[6:26], np.arange(20) * 0.01, atol=1e-6)
    np.testing.assert_allclose(cmd[32:52], np.arange(20) * 0.02, atol=1e-6)


def test_partial_finger_names_update_only_those():
    robot, fake = _robot()
    robot.reset(0)
    robot.send_action(Action(
        mode=ControlMode.CARTESIAN,
        ee_targets={"right_hand": np.array([0, 0, 0, 0, 0, 0, 1.0]),
                    "left_hand": np.array([0, 0, 0, 0, 0, 0, 1.0])},
        joint_target=np.array([0.9]),
        joint_names=[LEFT_HAND_JOINTS[0]],
    ))
    cmd = fake.commands[-1]
    np.testing.assert_allclose(cmd[6:26], np.arange(20) * 0.01, atol=1e-6)  # right untouched
    assert cmd[32] == pytest.approx(0.9)
    np.testing.assert_allclose(cmd[33:52], (np.arange(20) * 0.02)[1:], atol=1e-6)


def test_action_errors():
    robot, _ = _robot()
    robot.reset(0)
    with pytest.raises(ValueError):
        robot.send_action(Action(mode=ControlMode.POSITION, joint_target=np.zeros(40)))
    with pytest.raises(ValueError):
        robot.send_action(Action(mode=ControlMode.CARTESIAN,
                                 ee_targets={"right_hand": np.array([0, 0, 0, 0, 0, 0, 1.0])}))


def test_hold_recommands_current_state():
    robot, fake = _robot()
    robot.reset(0)
    robot.hold()
    cmd = fake.commands[-1]
    np.testing.assert_allclose(cmd, _make_state(), atol=1e-5)


def test_idle_step_advances_time_and_holds():
    robot, fake = _robot()
    robot.reset(0)
    assert robot.now() == 0.0
    robot._idle_step()
    assert robot.now() == pytest.approx(1 / 30)
    np.testing.assert_allclose(fake.commands[-1], _make_state(), atol=1e-5)


def test_reset_before_use_raises():
    robot, _ = _robot()
    with pytest.raises(RuntimeError):
        robot.get_observation()
    with pytest.raises(RuntimeError):
        robot.hold()


def test_native_truncation_ends_without_success():
    robot, fake = _robot()
    robot.reset(0)
    fake._pack_orig = fake._pack
    fake._pack = lambda succeed: dict(fake._pack_orig(succeed), truncated=True)
    robot.idle_step()
    assert robot.done and not robot.success


def test_task_budget_reaches_the_driver():
    bench = HandsOnBenchmark(split="core", trials=1)
    task = bench.tasks()[0]
    assert bench.make_robot(task).max_steps == task.max_steps


def test_disconnect_closes_backend():
    robot, fake = _robot()
    robot.reset(0)
    robot.disconnect()
    assert fake.closed


def test_backend_defers_env_close_to_exit(monkeypatch):
    # Closing a HandsOn env closes its SimulationApp, which ends the process.
    deferred = []
    monkeypatch.setattr("hibench.benchmarks.handson.driver.atexit.register", deferred.append)

    class Env:
        closed = False

        def close(self):
            self.closed = True

    backend = HandsOnBackend(None)
    backend._env = env = Env()
    backend.close()
    assert not env.closed and deferred == [env.close]
    backend.close()  # already closed: nothing more to defer
    assert len(deferred) == 1


def test_backend_refuses_a_second_isaac_app(monkeypatch):
    monkeypatch.setattr("hibench.benchmarks.handson.driver._isaac_used", True)
    with pytest.raises(RuntimeError, match="one HandsOn task per process"):
        HandsOnBackend(None).connect()


# ------------------------------------------------------------- end to end


def _bench_with_fake(success_at=None, **options):
    bench = HandsOnBenchmark(**options)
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
        state = obs.extra["eef52_state"]
        poses = state_to_ee_poses(state)
        return Action(mode=ControlMode.CARTESIAN,
                      ee_targets={n: poses[n] for n in ("right_hand", "left_hand")})

    result = run_benchmark(_bench_with_fake(success_at=3, trials=1), Policy(act=act),
                           task_ids=[0])
    assert result.success_rate == 1.0 and result.episodes[0].steps == 3


# ----------------------------------------------------------------- real sim


@pytest.mark.skipif(importlib.util.find_spec("handson") is None,
                    reason="needs a HandsOn install with Isaac Sim 5.1")
def test_real_sim_smoke():
    pytest.importorskip("isaacsim", reason="needs the isaacsim package")
    bench = HandsOnBenchmark(split="core", trials=1, max_steps=5)
    result = run_benchmark(bench, IdlePolicy(), task_ids=[0])
    ep = result.episodes[0]
    assert ep.steps == 5 and ep.ended in ("max_steps", "done")
