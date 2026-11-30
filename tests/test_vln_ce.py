"""VLN-CE: measures, driver and benchmark against a fake world; a habitat-sim smoke test."""

from __future__ import annotations

import gzip
import json
import math
import os

import numpy as np
import pytest
from hirobot import Action, ControlMode, RobotSkillError

from hibench.benchmarks.vln_ce import (
    METRICS,
    PROFILES,
    EpisodeMeasures,
    VlnCeBenchmark,
    VlnCeRobot,
    VlnEpisode,
    heading_from_quat,
)
from hibench.benchmarks.vln_ce.measures import dtw_distance, exact_dtw
from hibench.evaluator import EpisodeOver, Evaluator
from hibench.policies import IdlePolicy
from hibench.policy import Policy
from hibench.runner import run_benchmark
from hibench.types import Episode


def yaw_quat(yaw: float) -> list[float]:
    """``[x, y, z, w]`` for a rotation of ``yaw`` about +y (left turn positive)."""
    return [0.0, math.sin(yaw / 2), 0.0, math.cos(yaw / 2)]


class FakeWorld:
    """A flat open floor: moves as habitat's default controls, geodesic = Euclidean."""

    def __init__(self, scene, settings):
        self.scene, self.settings = scene, settings
        self.pos = np.zeros(3)
        self.yaw = 0.0
        self.tilt = 0.0
        self.seeds: list[int] = []
        self.steps: list[str] = []
        self.closed = False

    def seed(self, seed):
        self.seeds.append(seed)

    def set_state(self, position, rotation):
        self.pos = np.asarray(position, dtype=float)
        self.yaw = heading_from_quat(rotation)
        self.tilt = 0.0

    def state(self):
        return self.pos.copy(), np.asarray(yaw_quat(self.yaw))

    def step(self, action):
        s = self.settings
        self.steps.append(action)
        if action == "move_forward":  # forward is -z rotated by yaw about +y
            self.pos = self.pos + s.forward_step * np.array(
                [-math.sin(self.yaw), 0.0, -math.cos(self.yaw)])
        elif action == "turn_left":
            self.yaw += math.radians(s.turn_angle)
        elif action == "turn_right":
            self.yaw -= math.radians(s.turn_angle)
        elif action in ("look_up", "look_down"):
            self.tilt += (1 if action == "look_up" else -1) * s.tilt_angle
        else:
            raise KeyError(action)
        return self.observe()

    def observe(self):
        w, h = self.settings.rgb_size
        dw, dh = self.settings.depth_size
        rgba = np.full((h, w, 4), len(self.steps) % 256, dtype=np.uint8)
        depth = np.linspace(-1.0, 20.0, dw * dh, dtype=np.float32).reshape(dh, dw)
        return {"rgb": rgba, "depth": depth}

    def geodesic(self, position, goals):
        return float(min(np.linalg.norm(np.asarray(g) - np.asarray(position)) for g in goals))

    def close(self):
        self.closed = True


def make_episode(eid="1", goal_dist=1.0, scene="s/a.glb"):
    # Facing -z (yaw 0): the goal straight ahead.
    return VlnEpisode(
        episode_id=eid, scene_id=scene, start_position=[0.0, 0.0, 0.0],
        start_rotation=yaw_quat(0.0), instruction="walk ahead and stop",
        goals=[[0.0, 0.0, -goal_dist]],
        gt_locations=[[0.0, 0.0, -0.25 * i] for i in range(int(goal_dist / 0.25) + 1)])


def make_robot(ep=None, profile=("r2r", "official"), **kw):
    robot = VlnCeRobot(ep or make_episode(), "scene.glb", settings=PROFILES[profile],
                       world_factory=FakeWorld, **kw)
    robot.connect()
    robot.reset(0)
    return robot


# ------------------------------------------------------------------ measures


def test_dtw_exact_and_fast_agree_on_small_paths():
    a = [[0, 0, 0], [1, 0, 0], [2, 0, 0]]
    b = [[0, 0, 0], [2, 0, 0]]
    assert exact_dtw(a, b) == pytest.approx(1.0)
    assert dtw_distance(a, b) == pytest.approx(1.0)


def test_measures_follow_the_official_formulas():
    m = EpisodeMeasures(lambda p: float(np.linalg.norm(p - np.array([0, 0, -4.0]))),
                        gt_locations=[[0, 0, 0], [0, 0, -4.0]])
    m.reset(np.zeros(3))
    assert m.d0 == pytest.approx(4.0) and not m.oracle
    for z in (-1.0, -2.0, -2.0):  # the repeated point is dropped from the nDTW path
        m.update(np.array([0, 0, z]))
    assert m.oracle  # 2 m < 3 m at some point
    assert not m.success  # no STOP yet
    m.update(np.array([0, 0, -2.0]), stop=True)
    v = m.values()
    assert m.success and v["steps_taken"] == 4
    assert v["tl"] == pytest.approx(2.0) and v["ne"] == pytest.approx(2.0)
    assert v["spl"] == pytest.approx(1.0)  # d0 / max(d0, tl) = 4 / 4
    assert m.locations == [[0, 0, 0], [0, 0, -1.0], [0, 0, -2.0]]
    dtw = exact_dtw(m.locations, [[0, 0, 0], [0, 0, -4.0]])
    assert v["ndtw"] == pytest.approx(math.exp(-dtw / (2 * 3.0)))
    assert v["sdtw"] == pytest.approx(v["ndtw"])
    assert set(v) == set(METRICS)


def test_success_is_strictly_within_radius_and_spl_penalises_detours():
    m = EpisodeMeasures(lambda p: 3.0)
    m.reset(np.zeros(3))
    m.update(np.zeros(3), stop=True)
    assert not m.success  # 3.0 is not < 3.0
    m = EpisodeMeasures(lambda p: 1.0 if p[0] > 5 else 6.0)
    m.reset(np.zeros(3))
    m.update(np.array([12.0, 0, 0]), stop=True)
    assert m.success and m.values()["spl"] == pytest.approx(6.0 / 12.0)
    assert "ndtw" not in m.values()  # no reference path


def test_no_goal_reports_nothing():
    m = EpisodeMeasures(None)
    m.reset(np.zeros(3))
    m.update(np.zeros(3), stop=True)
    assert not m.success and m.values() == {}


# -------------------------------------------------------------------- driver


def test_heading_matches_vln_ce():
    assert heading_from_quat(yaw_quat(0.0)) == pytest.approx(0.0)
    assert heading_from_quat(yaw_quat(0.5)) == pytest.approx(0.5)
    assert heading_from_quat(yaw_quat(-2.0)) == pytest.approx(-2.0)


def test_reset_places_agent_and_seed_changes_nothing():
    ep = VlnEpisode("7", "s/a.glb", [1.0, 0.2, 3.0], yaw_quat(1.0), "go", goals=[[0, 0, 0]])
    a = make_robot(ep)
    b = VlnCeRobot(ep, "scene.glb", world_factory=FakeWorld)
    b.connect()
    b.reset(123)
    for r in (a, b):
        pos, rot = r._world.state()
        assert pos.tolist() == [1.0, 0.2, 3.0] and heading_from_quat(rot) == pytest.approx(1.0)
        assert r.trajectory[0]["position"] == [1.0, 0.2, 3.0]
        assert r.sim_steps == 0 and not r.done and not r.success
    assert b._world.seeds == [123]


def test_observation_mapping_and_no_pose_by_default():
    r = make_robot()
    obs = r.get_observation()
    assert obs.images["rgb"].shape == (224, 224, 3) and obs.images["rgb"].dtype == np.uint8
    d = obs.depth["rgb"]
    assert d.shape == (256, 256) and d.dtype == np.float32
    assert d.min() == 0.0 and d.max() == 10.0  # clipped to the sensor range, metres
    assert obs.instruction == "walk ahead and stop"
    assert obs.base_position is None and obs.base_orientation is None and obs.joint_pos is None
    posed = make_robot(pose_obs=True).get_observation()
    assert posed.base_position.tolist() == [0.0, 0.0, 0.0]
    assert len(posed.base_orientation) == 4
    rxr = make_robot(profile=("rxr", "official")).get_observation()
    assert rxr.images["rgb"].shape == (480, 640, 3)
    assert rxr.depth["rgb"].min() == 0.5 and rxr.depth["rgb"].max() == 5.0


def test_velocity_actions_map_to_discrete_moves_and_zero_is_stop():
    r = make_robot(make_episode(goal_dist=1.0))
    fwd = Action(mode=ControlMode.BASE_VELOCITY, base_velocity=np.array([0.25, 0, 0]))
    left = Action(mode=ControlMode.BASE_VELOCITY,
                  base_velocity=np.array([0, 0, math.radians(15)]))
    right = Action(mode=ControlMode.BASE_VELOCITY,
                   base_velocity=np.array([0, 0, -math.radians(15)]))
    for a in (left, right, fwd, fwd):
        r.send_action(a)
    assert r._world.steps == ["turn_left", "turn_right", "move_forward", "move_forward"]
    assert r._world.pos[2] == pytest.approx(-0.5)
    with pytest.raises(ValueError, match="discrete moves only"):
        r.send_action(Action(mode=ControlMode.BASE_VELOCITY, base_velocity=np.array([0.3, 0, 0])))
    r.send_action(Action(mode=ControlMode.POSITION))  # other modes: nothing happens
    assert r.sim_steps == 4
    r.send_action(Action(mode=ControlMode.BASE_VELOCITY, base_velocity=np.zeros(3)))
    assert r.done and r.success and r.sim_steps == 5  # STOP counts as a step
    assert r.trajectory[-1]["stop"] and len(r.trajectory) == 6


def test_skills_hold_idle_and_step_cap():
    r = make_robot(make_episode(goal_dist=10.0), max_steps=6)
    names = [s.name for s in r.list_onboard_skills()]
    assert names == ["move_forward", "turn_left", "turn_right", "stop"]
    r.run_onboard_skill("move_forward", {"steps": 3})
    assert r.sim_steps == 3 and r._world.pos[2] == pytest.approx(-0.75)
    r.hold()
    r.idle_step()
    assert r.sim_steps == 3 and not r.done  # neither moves nor stops
    with pytest.raises(RobotSkillError):
        r.run_onboard_skill("move_forward", {"steps": 0})
    r.run_onboard_skill("turn_left", {"steps": 10})  # cut off by the 6-step cap
    assert r.sim_steps == 6 and r.done and not r.success
    with pytest.raises(RobotSkillError, match="over"):
        r.run_onboard_skill("stop")
    assert r.measure_values()["steps_taken"] == 6


def test_rxr_has_look_skills_and_30_degree_turns():
    r = make_robot(profile=("rxr", "official"))
    names = [s.name for s in r.list_onboard_skills()]
    assert "look_up" in names and "look_down" in names
    r.run_onboard_skill("look_up", {"steps": 2})
    r.run_onboard_skill("turn_right")
    assert r._world.tilt == 60 and r._world.yaw == pytest.approx(-math.radians(30))
    navila = make_robot(profile=("rxr", "navila"))
    assert "look_up" not in [s.name for s in navila.list_onboard_skills()]
    assert navila.get_observation().images["rgb"].shape == (512, 512, 3)


# ----------------------------------------------------------------- benchmark


def write_dataset(root, dataset="r2r", split="val_unseen", episodes=None):
    folder = {"r2r": "R2R_VLNCE_v1-3_preprocessed", "rxr": "RxR_VLNCE_v0"}[dataset]
    d = os.path.join(root, "datasets", folder, split)
    os.makedirs(d, exist_ok=True)
    suffix = "" if dataset == "r2r" else "_guide"
    episodes = episodes or [
        {"episode_id": 12, "trajectory_id": 1, "scene_id": "data/scene_datasets/mp3d/B/B.glb",
         "start_position": [0, 0, 0], "start_rotation": yaw_quat(0.0),
         "instruction": {"instruction_text": "second", "language": "en-US",
                         "instruction_id": "5"},
         "goals": [{"position": [0, 0, -1.0], "radius": 3.0}]},
        {"episode_id": 3, "trajectory_id": 2, "scene_id": "mp3d/B/B.glb",
         "start_position": [0, 0, 0], "start_rotation": yaw_quat(0.0),
         "instruction": {"instruction_text": "first", "language": "hi-IN"},
         "goals": [{"position": [0, 0, -8.0], "radius": 3.0}]},
        {"episode_id": 1, "trajectory_id": 3, "scene_id": "mp3d/A/A.glb",
         "start_position": [0, 0, 0], "start_rotation": yaw_quat(0.0),
         "instruction": {"instruction_text": "zeroth", "language": "en-IN"},
         "goals": [{"position": [0, 0, -1.0], "radius": 3.0}]},
    ]
    with gzip.open(os.path.join(d, f"{split}{suffix}.json.gz"), "wt") as f:
        json.dump({"episodes": episodes, "instruction_vocab": {"word_list": []}}, f)
    gt = {str(e["episode_id"]): {"locations": [e["start_position"], e["goals"][0]["position"]]}
          for e in episodes if e.get("goals")}
    with gzip.open(os.path.join(d, f"{split}{suffix}_gt.json.gz"), "wt") as f:
        json.dump(gt, f)
    for e in episodes:
        scene = e["scene_id"].removeprefix("data/scene_datasets/")
        path = os.path.join(root, "scene_datasets", scene)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        open(path, "w").close()


class FakeBench(VlnCeBenchmark):
    world_factory = FakeWorld


class StopPolicy(Policy):
    """Walk ``forward`` steps with one skill call, then STOP."""

    def __init__(self, forward=2, **options):
        super().__init__(**options)
        self.forward = forward

    def rollout(self, robot, episode: Episode):
        robot.connect()
        try:
            robot.reset(episode.seed)
            robot.run_robot_skill("move_forward", {"steps": self.forward})
            robot.run_robot_skill("stop")
            robot.run_robot_skill("stop")  # refused: the episode is over
        except EpisodeOver:
            pass
        finally:
            robot.disconnect()


def test_tasks_sorted_by_scene_and_episode(tmp_path):
    write_dataset(str(tmp_path))
    tasks = FakeBench(data_dir=str(tmp_path)).tasks()
    assert [t.name for t in tasks] == ["1", "3", "12"]
    assert [t.instruction for t in tasks] == ["zeroth", "first", "second"]
    t = tasks[0]
    assert t.max_steps == 500 and t.trials == 1
    assert t.tags == {"dataset": "r2r", "split": "val_unseen", "scene": "A", "scale": "L5",
                      "capability": "long-horizon-planning", "interface": "skill",
                      "language": "en-IN"}
    bench = FakeBench(data_dir=str(tmp_path))
    assert bench.episode_seed(t, 3) == 0
    assert bench.make_robot(tasks[2]).scene_path.endswith(os.path.join("mp3d", "B", "B.glb"))


def test_rxr_filters_languages_and_reads_guide_files(tmp_path):
    write_dataset(str(tmp_path), dataset="rxr", split="test_challenge")
    bench = FakeBench(data_dir=str(tmp_path), dataset="rxr", split="test")
    assert [t.name for t in bench.tasks()] == ["1", "12"]  # hi-IN dropped
    hi = FakeBench(data_dir=str(tmp_path), dataset="rxr", split="test", languages="hi-IN")
    assert [t.name for t in hi.tasks()] == ["3"]


def test_missing_data_says_what_to_download(tmp_path):
    with pytest.raises(FileNotFoundError, match="R2R_VLNCE_v1-3_preprocessed.zip"):
        VlnCeBenchmark(data_dir=str(tmp_path)).tasks()
    write_dataset(str(tmp_path))
    os.remove(os.path.join(tmp_path, "scene_datasets", "mp3d", "A", "A.glb"))
    with pytest.raises(FileNotFoundError, match="MP3D terms of use"):
        VlnCeBenchmark(data_dir=str(tmp_path)).tasks()
    with pytest.raises(ValueError):
        VlnCeBenchmark(dataset="reverie")


def test_run_with_skills_scores_from_the_driver(tmp_path):
    write_dataset(str(tmp_path))
    pred = tmp_path / "pred.jsonl"
    bench = FakeBench(data_dir=str(tmp_path), predictions=str(pred))
    result = run_benchmark(bench, StopPolicy(forward=2))
    # Goals at 1 m, 8 m, 1 m ahead; after 0.5 m forward: 0.5, 7.5, 0.5 m left.
    assert [e.success for e in result.episodes] == [True, False, True]
    assert [e.ended for e in result.episodes] == ["done"] * 3
    first = result.episodes[0].metrics
    assert first["steps_taken"] == 3 and first["ne"] == pytest.approx(0.5)
    assert first["tl"] == pytest.approx(0.5) and first["spl"] == pytest.approx(1.0)
    assert result.episodes[1].metrics["osr"] == 0.0
    lines = [json.loads(x) for x in pred.read_text().splitlines()]
    assert [next(iter(x)) for x in lines] == ["1", "3", "12"]
    assert len(lines[0]["1"]) == 4 and lines[0]["1"][-1]["stop"] is True


def test_idle_policy_runs_out_the_evaluator_budget(tmp_path):
    write_dataset(str(tmp_path))
    bench = FakeBench(data_dir=str(tmp_path), max_steps=7)
    result = run_benchmark(bench, IdlePolicy(), task_ids=[0])
    e = result.episodes[0]
    assert e.ended == "max_steps" and e.steps == 7 and not e.success
    assert e.metrics["steps_taken"] == 0 and e.metrics["osr"] == 1.0  # starts 1 m away


def test_evaluator_refuses_skills_after_stop():
    robot = VlnCeRobot(make_episode(), "scene.glb", world_factory=FakeWorld)
    ev = Evaluator(robot)
    ev.begin(Episode("vln_ce", None, 0, 0, 500, None), last=True)  # type: ignore[arg-type]
    ev.reset()
    ev.run_robot_skill("stop")
    assert ev.done
    with pytest.raises(EpisodeOver):
        ev.run_robot_skill("move_forward")
    ev.close()


# --------------------------------------------------------------- real sim

def test_world_without_habitat_fails_cleanly(monkeypatch):
    import sys

    from hibench.benchmarks.vln_ce.driver import HabitatWorld, SimSettings

    monkeypatch.setitem(sys.modules, "habitat_sim", None)
    with pytest.raises(ImportError, match=r"hibench\[vln_ce\].*docs/benchmarks/vln_ce.md"):
        HabitatWorld("scene.glb", SimSettings())


TEST_SCENES = os.environ.get(
    "HIBENCH_HABITAT_TEST_SCENES", "data/scene_datasets/habitat-test-scenes")


@pytest.mark.skipif(not os.path.exists(os.path.join(TEST_SCENES, "skokloster-castle.glb")),
                    reason="habitat-test-scenes not found (set HIBENCH_HABITAT_TEST_SCENES)")
def test_habitat_smoke():
    pytest.importorskip("habitat_sim")
    from hibench.benchmarks.vln_ce.driver import HabitatWorld, SimSettings

    world = HabitatWorld(os.path.join(TEST_SCENES, "skokloster-castle.glb"), SimSettings())
    try:
        start = world.sim.pathfinder.get_random_navigable_point()
        goal = world.sim.pathfinder.get_random_navigable_point()
        ep = VlnEpisode("0", "skokloster-castle.glb", list(map(float, start)), yaw_quat(0.3),
                        "smoke test", goals=[list(map(float, goal))])
        robot = VlnCeRobot(ep, "", world_factory=lambda *_: world)
        robot.connect()
        robot.reset(0)
        obs = robot.get_observation()
        assert obs.images["rgb"].shape == (224, 224, 3) and obs.depth["rgb"].shape == (256, 256)
        assert math.isfinite(robot.measures.d0)
        robot.run_onboard_skill("turn_left", {"steps": 2})
        robot.run_onboard_skill("move_forward", {"steps": 4})
        robot.run_onboard_skill("stop")
        assert robot.done and robot.sim_steps == 7
        assert robot.measure_values()["steps_taken"] == 7
    finally:
        world.close()
