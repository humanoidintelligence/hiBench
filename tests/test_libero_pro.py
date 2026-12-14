"""LIBERO-PRO benchmark and driver against a fake env (no LIBERO-PRO needed), plus real-sim smoke tests."""

from __future__ import annotations

import os
import sys
from types import SimpleNamespace

import numpy as np
import pytest
from hirobot import Action, ControlMode
from test_libero import FakeBaseSim, fake_arm

from hibench import Policy, make_benchmark, run_benchmark
from hibench.benchmarks.libero import LiberoRobot
from hibench.benchmarks.libero_pro import (
    LiberoProBenchmark,
    LiberoProRobot,
    base_suite,
    perturbation,
)
from hibench.benchmarks.libero_pro.tasks import BASE_SUITES, PERTURBATIONS, SUITE_TASKS

INSTRUCTION = "fake instruction"


class FakeEnv:
    """robosuite-style obs dict; ``done`` (= success in LIBERO) after ``success_at`` steps."""

    def __init__(self, success_at=None):
        self.success_at = success_at
        self.env = SimpleNamespace(robots=[fake_arm()], sim=FakeBaseSim())
        self.actions = []
        self.seeds = []
        self.init_states = []

    def _obs(self):
        img = np.ones((256, 256, 3), dtype=np.uint8)
        return {
            "robot0_eef_pos": np.zeros(3),
            "robot0_eef_quat": np.array([0.0, 0.0, 0.0, 1.0]),
            "robot0_gripper_qpos": np.array([0.04, -0.04]),
            "robot0_joint_pos": np.zeros(7),
            "agentview_image": img,
            "robot0_eye_in_hand_image": img,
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
        done = self.success_at is not None and len(self.actions) >= self.success_at
        return self._obs(), float(done), done, {}

    def close(self):
        pass


def _fake(robot, env, n_states):
    def create():
        robot.instruction = INSTRUCTION
        robot._init_states = [f"state{i}" for i in range(n_states)]
        return env

    robot._create_env = create
    return robot


def _delta(dx=0.0, grip=1.0):
    return Action(mode=ControlMode.CARTESIAN_DELTA,
                  ee_targets={"eef": np.array([dx, 0, 0, 0, 0, 0])}, gripper={"eef": grip})


class FakeLiberoPro(LiberoProBenchmark):
    """The real benchmark with every task's env replaced by a fake."""

    def __init__(self, success_at=None, **options):
        super().__init__(**options)
        self.success_at = success_at
        self.envs = []

    def make_robot(self, task):
        env = FakeEnv(self.success_at)
        self.envs.append(env)
        n = SUITE_TASKS[self.suite][task.task_id][3]
        return _fake(super().make_robot(task), env, n)


# ------------------------------------------------------------------- tasks


def test_task_table_has_every_perturbation_suite():
    for base in BASE_SUITES:
        for pert in PERTURBATIONS:
            assert len(SUITE_TASKS[f"{base}_{pert}"]) == 10
    for suite, rows in SUITE_TASKS.items():
        assert len(rows) == 10, suite
        assert all(n in (10, 50) for *_, n in rows), suite
        assert len({name for name, *_ in rows}) == 10, suite


def test_lan_and_task_suites_change_only_the_bddl_instruction():
    # The paraphrase / new task is in the BDDL; the file name stays the original.
    for base in BASE_SUITES:
        for pert in ("lan", "task"):
            rows = SUITE_TASKS[f"{base}_{pert}"]
            assert all(fn.lower() != bd.lower() for _, fn, bd, _ in rows), (base, pert)
    goal = {n: (fn, bd) for n, fn, bd, _ in SUITE_TASKS["libero_goal_lan"]}
    fn, bd = goal["open_the_middle_drawer_of_the_cabinet"]
    assert fn == "open the middle drawer of the cabinet"
    assert bd == "open the cabinet’s middle drawer"
    assert all(bd == bd.lower() for rows in SUITE_TASKS.values() for _, _, bd, _ in rows)


@pytest.mark.parametrize("suite, base, pert", [
    ("libero_spatial_object", "libero_spatial", "object"),
    ("libero_10_swap", "libero_10", "swap"),
    ("libero_goal_with_yellow_book", "libero_goal", "with_yellow_book"),
])
def test_suite_names_split_into_base_and_perturbation(suite, base, pert):
    assert base_suite(suite) == base and perturbation(suite) == pert


def test_tasks_take_base_suite_budget_and_init_state_count():
    bench = LiberoProBenchmark(suite="libero_10_task")
    tasks = bench.tasks()
    assert len(tasks) == 10
    assert all(t.max_steps == 520 and t.trials == 50 for t in tasks)
    assert tasks[0].tags == {"suite": "libero_10_task", "base_suite": "libero_10",
                             "perturbation": "task", "scale": "L2",
                             "interface": "cartesian_delta"}
    assert bench.report_groups == ("base_suite", "perturbation")
    small = LiberoProBenchmark(suite="libero_goal_with_milk").tasks()
    assert all(t.trials == 10 and t.max_steps == 300 for t in small)
    opts = LiberoProBenchmark(suite="libero_10_task", trials=2, max_steps=9).tasks()
    assert (opts[0].trials, opts[0].max_steps) == (2, 9)


def test_instruction_option_picks_filename_or_bddl():
    _, from_name, from_bddl, _ = SUITE_TASKS["libero_spatial_task"][0]
    assert LiberoProBenchmark(suite="libero_spatial_task").task(0).instruction == from_name
    bench = LiberoProBenchmark(suite="libero_spatial_task", instruction="bddl")
    assert bench.task(0).instruction == from_bddl
    assert from_bddl.startswith("pick the akita black bowl not between")


@pytest.mark.parametrize("options, match", [
    ({"suite": "libero_spatial"}, "unknown LIBERO-PRO suite"),
    ({"suite": "libero_goal_env"}, "unknown LIBERO-PRO suite"),
    ({"suite": "libero_goal_with_red_box"}, "unknown LIBERO-PRO suite"),
    ({"instruction": "paraphrase"}, "instruction must be one of"),
    ({"gripper": "binary"}, "gripper must be one of"),
])
def test_bad_options_raise(options, match):
    with pytest.raises(ValueError, match=match):
        LiberoProBenchmark(**options)


# ------------------------------------------------------------------ driver


def test_robot_is_the_libero_driver_on_a_pro_suite():
    robot = LiberoProRobot(suite="libero_object_swap", task_id=4)
    assert isinstance(robot, LiberoRobot)
    assert robot.suite == "libero_object_swap" and robot.task_id == 4
    assert robot.embodiment.control_hz == 20 and robot.instruction_source == "filename"
    with pytest.raises(ValueError, match="unknown LIBERO-PRO suite"):
        LiberoProRobot(suite="libero_object")
    with pytest.raises(ValueError, match="instruction must be one of"):
        LiberoProRobot(instruction="x")


def test_registered_as_hirobot_body():
    from hirobot.loading.registry import get_body

    assert get_body("libero_pro") is LiberoProRobot


def test_connect_without_libero_pro_fails_cleanly(monkeypatch):
    monkeypatch.setitem(sys.modules, "libero", None)
    with pytest.raises(ImportError, match=r"hibench\[libero_pro\].*docs/benchmarks/libero_pro.md"):
        LiberoProRobot().connect()


def test_run_with_fake_env_resets_from_each_init_state():
    bench = FakeLiberoPro(suite="libero_goal_lan", trials=3, max_steps=5)
    result = run_benchmark(bench, Policy(lambda obs, ep: _delta()), task_ids=[2])
    assert [(e.ended, e.steps, e.seed) for e in result.episodes] == [("max_steps", 5, k)
                                                                    for k in range(3)]
    assert bench.envs[0].init_states == ["state0", "state1", "state2"]
    assert bench.envs[0].seeds == [7, 7, 7]


def test_success_ends_the_episode():
    bench = FakeLiberoPro(success_at=12, suite="libero_spatial_swap", trials=1)
    result = run_benchmark(bench, Policy(lambda obs, ep: _delta()), task_ids=[0])
    assert result.success_rate == 1.0
    assert [(e.ended, e.steps) for e in result.episodes] == [("success", 2)]


# --------------------------------------------------------------- real sim


def _have_libero_pro():
    try:
        from libero.libero import benchmark
    except ImportError:
        return False
    return "libero_goal_lan" in benchmark.get_benchmark_dict()


_real = pytest.mark.skipif(
    not os.environ.get("LIBERO_CONFIG_PATH"),
    reason="LIBERO-PRO not configured (set LIBERO_CONFIG_PATH to its config dir)")


@_real
@pytest.mark.parametrize("suite", ["libero_goal_lan", "libero_spatial_swap"])
def test_real_sim_smoke(suite):
    """1 task x 1 trial x a few steps in the real LIBERO-PRO sim (MUJOCO_GL=egl)."""
    if not _have_libero_pro():
        pytest.skip("LIBERO-PRO is not installed")
    bench = make_benchmark("libero_pro", suite=suite, trials=1, max_steps=4)
    seen = []

    def act(obs, episode):
        seen.append(obs)
        return _delta()

    result = run_benchmark(bench, Policy(act), task_ids=[0])
    assert [(e.ended, e.steps, e.seed) for e in result.episodes] == [("max_steps", 4, 0)]
    obs = seen[0]
    assert obs.images["agentview"].shape == (256, 256, 3) and obs.images["agentview"].any()
    assert obs.joint_pos.shape == (8,) and obs.instruction == bench.task(0).instruction


@_real
def test_real_sim_bddl_instruction_matches_table():
    if not _have_libero_pro():
        pytest.skip("LIBERO-PRO is not installed")
    robot = LiberoProRobot(suite="libero_goal_lan", task_id=0, instruction="bddl")
    robot.connect()
    try:
        assert robot.instruction == SUITE_TASKS["libero_goal_lan"][0][2]
        assert robot.num_init_states == SUITE_TASKS["libero_goal_lan"][0][3]
    finally:
        robot.disconnect()
