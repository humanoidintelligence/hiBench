"""LIBERO-Mem benchmark and driver, against a fake env (no LIBERO-Mem needed), plus one real-sim smoke test."""

from __future__ import annotations

import os
import sys

import numpy as np
import pytest
from hirobot import Action, ControlMode
from test_libero import FakeBaseSim, fake_arm

from hibench import IdlePolicy, Policy, make_benchmark, run_benchmark
from hibench.benchmarks.libero_mem import (
    ENV_SEED,
    NUM_STEPS_WAIT,
    TASKS,
    LiberoMemBenchmark,
    LiberoMemRobot,
)

INSTRUCTION = "lift the bowl and place it back on the plate 3 times"


class FakeSim(FakeBaseSim):
    """Records the model-XML reload the driver does after each reset."""

    def __init__(self, log):
        super().__init__()
        self.log = log
        self.model.get_xml = self.get_xml

    def get_xml(self):
        return "<mujoco/>"

    def get_state(self):
        return np.zeros(3)

    def reset(self):
        self.log.append("sim.reset")

    def set_state_from_flattened(self, state):
        self.log.append("sim.set_state")

    def forward(self):
        self.log.append("sim.forward")


class FakeInner:
    """LIBERO-Mem's problem env: the subgoal tracker the driver reads and resets.

    ``schedule`` maps a tracker call index (from 0 after the reset) to the subgoal
    count it reaches; ``holds`` is the set of step indices whose ``done`` is true.
    """

    def __init__(self, schedule=None):
        self.schedule = dict(schedule or {})
        self._satisfied_subgoals = []
        self._overshot = True  # left over from an earlier episode
        self.checks = []
        self.resets = 0
        self.log = []
        self.sim = FakeSim(self.log)
        self.robots = [fake_arm()]

    def reset_from_xml_string(self, xml):
        self.log.append(f"reload {xml}")

    def reset_subgoal_progress(self):
        self._satisfied_subgoals = []
        self.checks = []
        self.resets += 1

    def _check_success(self, inc=False):
        n = len(self.checks)
        self.checks.append(inc)
        if n in self.schedule:
            self._satisfied_subgoals = [("and", i) for i in range(self.schedule[n])]
        return False


class FakeEnv:
    """robosuite-style obs dict; ``done`` true on the policy steps listed in ``holds``."""

    def __init__(self, schedule=None, holds=()):
        self.env = FakeInner(schedule)
        self.holds = set(holds)
        self.actions = []
        self.seeds = []
        self.init_states = []
        self.closed = False

    def _obs(self):
        img = np.arange(256 * 256 * 3, dtype=np.uint32).reshape(256, 256, 3).astype(np.uint8)
        return {
            "robot0_eef_pos": np.array([0.1, 0.2, 0.3]),
            "robot0_eef_quat": np.array([0.0, 0.0, 0.0, 1.0]),
            "robot0_gripper_qpos": np.array([0.04, -0.04]),
            "robot0_joint_pos": np.arange(7, dtype=np.float64),
            "agentview_image": img,
            "robot0_eye_in_hand_image": img + 1,
        }

    def seed(self, seed):
        self.seeds.append(seed)

    def reset(self):
        self.actions.clear()
        return self._obs()

    def set_init_state(self, state):
        self.init_states.append(state)
        return self._obs()

    def step(self, action):
        self.actions.append(list(action))
        policy_step = len(self.actions) - NUM_STEPS_WAIT - 1
        done = policy_step in self.holds
        return self._obs(), float(done), done, {}

    def close(self):
        self.closed = True


def _fake(robot, env, n_states=120):
    def create():
        robot.instruction = INSTRUCTION
        robot._init_states = [f"state{i}" for i in range(n_states)]
        return env

    robot._create_env = create
    return robot


def _robot(env, **kwargs):
    robot = _fake(LiberoMemRobot(**kwargs), env)
    robot.connect()
    return robot


def _delta(dx=0.01, grip=1.0):
    return Action(mode=ControlMode.CARTESIAN_DELTA,
                  ee_targets={"eef": np.array([dx, 0, 0, 0, 0, 0.02])}, gripper={"eef": grip})


class FakeLiberoMem(LiberoMemBenchmark):
    """The real benchmark with every task's env replaced by a fake."""

    def __init__(self, schedule=None, holds=(), **options):
        super().__init__(**options)
        self.schedule, self.holds = schedule, holds
        self.envs = []

    def make_robot(self, task):
        env = FakeEnv(self.schedule, self.holds)
        self.envs.append(env)
        return _fake(super().make_robot(task), env)


# ------------------------------------------------------------------ driver


def test_registered_as_hirobot_body():
    from hirobot.loading.registry import get_body

    assert get_body("libero_mem") is LiberoMemRobot


def test_connect_without_libero_fails_cleanly(monkeypatch):
    monkeypatch.setitem(sys.modules, "libero", None)
    with pytest.raises(ImportError, match=r"hibench\[libero_mem\].*docs/benchmarks/libero_mem.md"):
        LiberoMemRobot().connect()


def test_instruction_drops_task_number():
    from hibench.benchmarks.libero_mem.driver import _instruction

    assert _instruction("3 lift the bowl and place it back on the plate 3 times") == INSTRUCTION
    assert _instruction(INSTRUCTION) == INSTRUCTION


def test_rejects_bad_task_and_flip():
    with pytest.raises(ValueError, match="tasks 0-9"):
        LiberoMemRobot(task_id=10)
    with pytest.raises(ValueError, match="image_flip"):
        LiberoMemRobot(image_flip="hflip")


def test_reset_seeds_restores_clears_subgoals_and_settles():
    env = FakeEnv()
    robot = _robot(env, task_id=2)
    robot.reset(seed=103)
    assert env.seeds == [ENV_SEED] == [0]
    assert env.init_states == ["state103"]
    assert env.env.resets == 1 and env.env._overshot is False
    assert env.env.log == ["reload <mujoco/>", "sim.reset", "sim.set_state", "sim.forward"]
    assert env.actions == [[0.0] * 6 + [-1.0]] * NUM_STEPS_WAIT
    assert env.env.checks == []  # settle ticks do not advance the tracker
    assert robot.now() == pytest.approx(NUM_STEPS_WAIT / 20)
    assert robot.num_subgoals == 3


def test_step_advances_tracker_before_stepping():
    env = FakeEnv(schedule={1: 1})
    robot = _robot(env, task_id=2)
    robot.reset(seed=0)
    robot.send_action(_delta(grip=1.0))
    assert env.env.checks == [True] and robot.subgoals_done == 0
    robot.send_action(_delta(grip=0.0))
    assert env.env.checks == [True, True] and robot.subgoals_done == 1
    assert env.actions[-2][-1] == -1.0 and env.actions[-1][-1] == 1.0  # openness -> LIBERO
    assert robot.tiered_success == pytest.approx(1 / 3)
    assert not robot.done


def test_goal_holds_is_the_last_step_success_latches():
    env = FakeEnv(holds={1})
    robot = _robot(env, task_id=0)
    robot.reset(seed=0)
    robot.send_action(_delta())
    robot.send_action(_delta())
    assert robot.goal_holds and robot.success and robot.tiered_success == 1.0
    robot.send_action(_delta())
    assert not robot.goal_holds and robot.success  # the overshoot undid it
    assert robot.tiered_success == 0.0


def test_images_flip_vertically_by_default():
    env = FakeEnv()
    raw = env._obs()["agentview_image"]
    robot = _robot(env)
    robot.reset(seed=0)
    obs = robot.get_observation()
    np.testing.assert_array_equal(obs.images["agentview"], raw[::-1])
    np.testing.assert_array_equal(obs.images["wrist"], (raw + 1)[::-1])
    assert obs.instruction == INSTRUCTION and obs.joint_pos.shape == (8,)

    rot = _robot(FakeEnv(), image_flip="rot180")
    rot.reset(seed=0)
    np.testing.assert_array_equal(rot.get_observation().images["agentview"], raw[::-1, ::-1])


# --------------------------------------------------------------- benchmark


def test_tasks_budgets_and_tags():
    bench = make_benchmark("libero_mem")
    tasks = bench.tasks()
    assert [t.max_steps for t in tasks] == [200, 290, 320, 370, 450, 655, 480, 675, 390, 390]
    assert [t.name for t in tasks] == [name for name, *_ in TASKS]
    assert all(t.trials == 20 for t in tasks)
    assert [t.tags["memory"] for t in tasks] == ["OM"] * 2 + ["OS"] * 4 + ["OR"] * 2 + ["OO"] * 2
    assert bench.task(3).instruction == "pick up the bottle and put it down the plate 3 times"
    assert not bench.stop_on_success and bench.report_groups == ("memory",)
    assert bench.metrics() == {"tiered_success": True}


def test_names_match_instructions():
    for name, instruction, *_ in TASKS:
        assert name.split("_", 3)[3].replace("_", " ") == instruction


def test_split_seeds_and_options():
    task = make_benchmark("libero_mem").task(0)
    assert [make_benchmark("libero_mem").episode_seed(task, k) for k in (0, 19)] == [0, 19]
    unseen = make_benchmark("libero_mem", split="unseen")
    assert [unseen.episode_seed(task, k) for k in (0, 19)] == [100, 119]
    assert make_benchmark("libero_mem", max_steps=20).task(7).max_steps == 20
    with pytest.raises(ValueError, match="split"):
        make_benchmark("libero_mem", split="train")
    with pytest.raises(ValueError, match="20 init states"):
        make_benchmark("libero_mem", trials=21)
    with pytest.raises(ValueError, match="image_flip"):
        make_benchmark("libero_mem", image_flip="none")


def test_runs_full_budget_and_judges_at_the_end():
    # Goal holds on step 1 only, then is lost: success is judged at the end, so no.
    bench = FakeLiberoMem(holds={1}, schedule={0: 1}, trials=2, max_steps=4)
    result = run_benchmark(bench, Policy(lambda obs, ep: _delta()), task_ids=[0])
    assert [(e.ended, e.steps, e.success) for e in result.episodes] == [("max_steps", 4, False)] * 2
    assert [e.metrics["tiered_success"] for e in result.episodes] == [1.0, 1.0]
    assert [e.seed for e in result.episodes] == [0, 1]
    assert bench.envs[0].init_states == ["state0", "state1"]


def test_success_when_goal_holds_at_the_end():
    bench = FakeLiberoMem(holds={2, 3}, trials=1, max_steps=4, split="unseen")
    result = run_benchmark(bench, Policy(lambda obs, ep: _delta()), task_ids=[6])
    (ep,) = result.episodes
    assert (ep.ended, ep.steps, ep.success, ep.seed) == ("max_steps", 4, True, 100)
    assert ep.metrics == {"tiered_success": 1.0}
    assert result.metrics == {"tiered_success": 1.0}


def test_idle_policy_partial_progress():
    bench = FakeLiberoMem(schedule={2: 2}, trials=1, max_steps=5)
    result = run_benchmark(bench, IdlePolicy(), task_ids=[7])
    (ep,) = result.episodes
    assert (ep.ended, ep.steps, ep.success) == ("max_steps", 5, False)
    assert ep.metrics["tiered_success"] == pytest.approx(2 / 4)


# --------------------------------------------------------------- real sim


def _have_libero_mem():
    try:
        from libero.libero import benchmark
    except ImportError:
        return False
    return "libero_mem" in benchmark.get_benchmark_dict()


@pytest.mark.skipif(not os.environ.get("LIBERO_CONFIG_PATH") and
                    not os.path.exists(os.path.expanduser("~/.libero/config.yaml")),
                    reason="LIBERO not configured (no LIBERO_CONFIG_PATH or ~/.libero)")
def test_real_sim_smoke():
    """1 task x 1 trial x a few steps in the real LIBERO-Mem sim (MUJOCO_GL=egl)."""
    if not _have_libero_mem():
        pytest.skip("LIBERO-Mem is not installed")
    bench = make_benchmark("libero_mem", trials=1, max_steps=4)
    seen = []

    def act(obs, episode):
        seen.append(obs)
        return _delta(dx=0.0, grip=1.0)

    result = run_benchmark(bench, Policy(act), task_ids=[2])
    (ep,) = result.episodes
    assert (ep.ended, ep.steps, ep.seed, ep.success) == ("max_steps", 4, 0, False)
    assert ep.metrics == {"tiered_success": 0.0}
    obs = seen[0]
    assert obs.images["agentview"].shape == (256, 256, 3) and obs.images["agentview"].any()
    assert obs.joint_pos.shape == (8,) and obs.instruction == bench.task(2).instruction
