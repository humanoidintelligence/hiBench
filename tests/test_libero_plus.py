"""LIBERO-Plus benchmark and driver, against a fake env (no LIBERO-Plus needed), plus one
real-sim smoke test."""

from __future__ import annotations

import collections
import os

import numpy as np
import pytest
from hirobot import Action, ControlMode, get_body
from test_libero import FakeEnv, _fake

from hibench import IdlePolicy, Policy, make_benchmark, run_benchmark
from hibench.benchmarks.libero import NOOP_ACTION, LiberoRobot
from hibench.benchmarks.libero_plus import (
    CATEGORIES,
    SUITES,
    LiberoPlusBenchmark,
    LiberoPlusRobot,
    suite_variants,
)

#: Variants per suite in the fork (its benchmark/__init__.py ``task_num``).
COUNTS = {"libero_spatial": 2402, "libero_object": 2518, "libero_goal": 2591,
          "libero_10": 2519}


class FakeLiberoPlus(LiberoPlusBenchmark):
    """The real benchmark with every variant's env replaced by a fake."""

    def __init__(self, success_at=None, **options):
        super().__init__(**options)
        self.success_at = success_at
        self.envs, self.robots = [], []

    def make_robot(self, task):
        env = FakeEnv(self.success_at)
        robot = super().make_robot(task)
        self.envs.append(env)
        self.robots.append(robot)
        return _fake(robot, env, n_states=1)


# ------------------------------------------------------------------ tasks


def test_variant_table_matches_the_fork():
    variants = suite_variants()
    assert {s: len(v) for s, v in variants.items()} == COUNTS
    for suite, rows in variants.items():
        cats = collections.Counter(c for _, _, c, _ in rows)
        assert set(cats) == set(CATEGORIES), suite
        assert all(lv in (None, 1, 2, 3, 4, 5) for *_, lv in rows)
    # upstream leaves 121 libero_goal light variants without a level
    assert sum(lv is None for *_, lv in variants["libero_goal"]) == 121
    assert all(lv is not None for s in ("libero_spatial", "libero_object", "libero_10")
               for *_, lv in variants[s])


def test_instruction_is_the_forks_task_language():
    rows = {n: i for n, i, _, _ in suite_variants()["libero_spatial"]}
    base = "pick_up_the_black_bowl_between_the_plate_and_the_ramekin_and_place_it_on_the_plate"
    # filename-derived: the perturbation suffix stays in, as task.language has it
    assert rows[base + "_table_1"] == (
        "pick up the black bowl between the plate and the ramekin and place it on the plate "
        "table 1")
    # language variants read the paraphrase from their BDDL file
    assert rows[base + "_language_1_view_0_0_100_0_0_initstate_0"].startswith("grasp the ")
    # libero_10 names drop the SCENE prefix
    ten = suite_variants()["libero_10"][0]
    assert ten[0].startswith("KITCHEN_SCENE3_") and ten[1].startswith("turn on the stove")


def test_all_suites_by_default_numbered_across_suites():
    tasks = make_benchmark("libero_plus").tasks()
    assert len(tasks) == sum(COUNTS.values()) == 10030
    assert [t.task_id for t in tasks] == list(range(10030))
    starts = {}
    for t in tasks:
        starts.setdefault(t.tags["suite"], t.task_id)
    assert starts == {"libero_spatial": 0, "libero_object": 2402, "libero_goal": 4920,
                      "libero_10": 7511}
    budgets = {t.tags["suite"]: t.max_steps for t in tasks}
    assert budgets == {"libero_spatial": 220, "libero_object": 280, "libero_goal": 300,
                       "libero_10": 520}
    assert all(t.trials == 1 for t in tasks)
    t = tasks[0]
    assert t.tags["category"] == "Background Textures" and t.tags["level"] == "L2"
    assert (t.tags["scale"], t.tags["interface"]) == ("L2", "cartesian_delta")


def test_filters_keep_the_full_list_ids():
    full = {t.task_id: t for t in make_benchmark("libero_plus").tasks()}
    goal = make_benchmark("libero_plus", suite="libero_goal").tasks()
    assert len(goal) == COUNTS["libero_goal"] and goal[0].task_id == 4920
    cam = make_benchmark("libero_plus", category="Camera Viewpoints", level=3).tasks()
    assert cam and all(t.tags["category"] == "Camera Viewpoints" and t.tags["level"] == "L3"
                       for t in cam)
    assert all(full[t.task_id] == t for t in cam)
    unknown = [t for t in goal if t.tags["level"] == "unknown"]
    assert len(unknown) == 121 and {t.tags["category"] for t in unknown} == {"Light Conditions"}


def test_bad_options_are_refused():
    with pytest.raises(ValueError, match="suite"):
        make_benchmark("libero_plus", suite="libero_90")
    with pytest.raises(ValueError, match="category"):
        make_benchmark("libero_plus", category="Lighting")
    with pytest.raises(ValueError, match="gripper"):
        make_benchmark("libero_plus", gripper="legacy")


def test_report_groups_and_options_override():
    bench = make_benchmark("libero_plus", suite="libero_10", trials=3, max_steps=7)
    assert bench.report_groups == ("category", "suite", "level") and bench.version == 1
    assert all(t.trials == 3 and t.max_steps == 7 for t in bench.tasks())


def test_episode_seed_is_the_trial_index():
    bench = make_benchmark("libero_plus")
    assert [bench.episode_seed(bench.task(9000), k) for k in (0, 1, 50)] == [0, 1, 50]


# ------------------------------------------------------------------ driver


def test_make_robot_maps_the_id_to_the_suite_index():
    bench = make_benchmark("libero_plus", gripper="raw")
    robot = bench.make_robot(bench.task(4925))
    assert isinstance(robot, LiberoPlusRobot) and isinstance(robot, LiberoRobot)
    assert (robot.suite, robot.task_id, robot.gripper_mode) == ("libero_goal", 5, "raw")
    assert robot._env is None  # nothing built until connect
    # a filtered benchmark maps the same id the same way
    other = make_benchmark("libero_plus", suite="libero_goal")
    assert other.make_robot(other.task(4925)).task_id == 5


def test_registered_as_hirobot_body():
    assert get_body("libero_plus") is LiberoPlusRobot
    assert LiberoPlusRobot().embodiment.name == "libero-panda"


def test_driver_refuses_libero_90():
    assert set(SUITES) == set(COUNTS)
    with pytest.raises(ValueError, match="LIBERO-Plus suite"):
        LiberoPlusRobot(suite="libero_90")


def test_connect_without_libero_plus_fails_cleanly(monkeypatch):
    import builtins

    real = builtins.__import__

    def no_libero(name, *args, **kwargs):
        if name.startswith("libero"):
            raise ImportError(name)
        return real(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", no_libero)
    with pytest.raises(ImportError, match="libero_plus"):
        LiberoPlusRobot().connect()


def test_single_init_state_is_reused_across_trials():
    """Layout variants ship one init state; trial k uses state k % 1."""
    bench = FakeLiberoPlus(trials=3, max_steps=2)
    result = run_benchmark(bench, IdlePolicy(), task_ids=[1725])  # an objects-layout variant
    assert bench.task(1725).tags["category"] == "Objects Layout"
    assert [(e.seed, e.ended, e.steps) for e in result.episodes] == [
        (0, "max_steps", 2), (1, "max_steps", 2), (2, "max_steps", 2)]
    env = bench.envs[0]
    assert env.seeds == [7, 7, 7] and env.init_states == ["state0"] * 3
    assert env.actions == [NOOP_ACTION] * 10 + [[0.0] * 6 + [-1.0]] * 2
    assert env.closed


def test_success_ends_the_episode_and_groups_by_category():
    bench = FakeLiberoPlus(success_at=12, suite="libero_spatial")

    def act(obs, episode):
        return Action(mode=ControlMode.CARTESIAN_DELTA,
                      ee_targets={"eef": np.zeros(6)}, gripper={"eef": 1.0})

    result = run_benchmark(bench, Policy(act), task_ids=[0, 1])
    assert [(e.ended, e.steps) for e in result.episodes] == [("success", 2), ("success", 2)]
    textures = result.groups()["category"]["Background Textures"]
    # 2 of the suite's 258 texture variants ran: the group is incomplete, no partial rate
    assert (textures["tasks_expected"], textures["tasks_complete"]) == (258, 2)
    assert textures["complete"] is False and textures["micro_success_rate"] is None
    assert set(result.groups()) == {"category", "suite", "level"}


# --------------------------------------------------------------- real sim


def _have_libero_plus():
    try:
        from libero.libero import benchmark
    except ImportError:
        return False
    return hasattr(benchmark, "task_num")  # the fork's module-level variant counts


@pytest.mark.skipif(not os.environ.get("LIBERO_CONFIG_PATH"),
                    reason="LIBERO-Plus not configured (no LIBERO_CONFIG_PATH)")
# the first libero_spatial variant of each axis (upstream lists them grouped)
@pytest.mark.parametrize("task_id", [0, 258, 608, 984, 1374, 1725, 2110])
def test_real_sim_smoke(task_id):
    """One variant x 1 trial x a few steps in the real LIBERO-Plus sim (MUJOCO_GL=egl)."""
    if not _have_libero_plus():
        pytest.skip("LIBERO-Plus is not installed")
    bench = make_benchmark("libero_plus", suite="libero_spatial", max_steps=3)
    seen = []

    def act(obs, episode):
        seen.append(obs)
        return Action(mode=ControlMode.CARTESIAN_DELTA,
                      ee_targets={"eef": np.zeros(6)}, gripper={"eef": 1.0})

    result = run_benchmark(bench, Policy(act), task_ids=[task_id])
    assert [(e.ended, e.steps, e.seed) for e in result.episodes] == [("max_steps", 3, 0)]
    obs = seen[0]
    assert obs.images["agentview"].shape == (256, 256, 3) and obs.images["agentview"].any()
    assert obs.joint_pos.shape == (8,)
    assert obs.instruction == bench.task(task_id).instruction
