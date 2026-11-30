"""DOMINO benchmark and driver against a fake env (no DOMINO needed), plus a real-sim smoke test."""

from __future__ import annotations

import json
import os
import pickle
from pathlib import Path
from types import SimpleNamespace
from typing import ClassVar

import numpy as np
import pytest
from hirobot import Action, ControlMode

from hibench import IdlePolicy, Policy, run_benchmark
from hibench.benchmarks.robotwin.domino import SETTINGS, TRIALS, DominoBenchmark
from hibench.benchmarks.robotwin.domino_driver import (
    MANIFEST_FORMAT_VERSION,
    DominoRobot,
    check_manifest,
    load_manifest,
)
from hibench.benchmarks.robotwin.domino_tasks import TASKS
from hibench.benchmarks.robotwin.driver import CAMERAS, RoboTwinRobot

HOME = [0.0, 1.0, -1.0, 0.0, 0.0, 0.0]
ARGS = {"eval_mode": True, "clear_cache_freq": 5, "task_name": "adjust_bottle",
        "task_config": "demo_clean_dynamic", "embodiment": ["aloha-agilex"],
        "use_dynamic": True, "dynamic_level": 1, "dynamic_coefficient": 0.1}
SEEDS = [100000, 100001, 100003]


class FakeActor:
    def __init__(self, z=0.75):
        self.z = z

    def get_pose(self):
        return SimpleNamespace(p=np.array([0.0, 0.0, self.z]))


class FakeArms:
    def __init__(self):
        self.left = HOME + [1.0]
        self.right = HOME + [1.0]

    def get_left_arm_jointState(self):
        return list(self.left)

    def get_right_arm_jointState(self):
        return list(self.right)


class FakeScene:
    def step(self):
        pass


class FakeDominoEnv:
    """DOMINO Base_Task surface. ``script[k]`` is what happens during action ``k`` (1-based).

    Events: ``z`` (the object's height), ``success``, ``contact`` (gripper touches the
    moving object), ``oob`` (the object is off the table), ``fail`` (``eval_fail``).
    """

    def __init__(self, script=None, config=None, motion_ok=True, step_lim=400):
        self.script = script or {}
        self.config = config
        self.motion_ok = motion_ok
        self.step_lim_cfg = step_lim
        self.setups, self.instructions, self.closes, self.calls = [], [], [], []
        self.motions = []

    def setup_demo(self, now_ep_num, seed, is_test, **args):
        assert is_test and args["eval_mode"]
        self.setups.append((now_ep_num, seed))
        self.scene, self.robot = FakeScene(), FakeArms()
        self.take_action_cnt, self.step_lim = 0, self.step_lim_cfg
        self.eval_success = self.eval_fail = False
        self._saved_dynamic_motion_info = None
        self._dynamic_object_stopped = False
        self._metrics_tracker = None
        self.actor = FakeActor()
        self.contact = self.oob = False

    def set_instruction(self, instruction):
        self.instructions.append(instruction)

    def init_dynamic_motion_for_eval(self):
        self.motions.append(self._saved_dynamic_motion_info)
        return self.motion_ok

    def get_dynamic_motion_config(self):
        if self.config is None:
            return None
        return {"target_actor": self.actor, **self.config}

    def take_action(self, action, action_type="qpos"):
        a = np.asarray(action, dtype=float)
        self.take_action_cnt += 1
        self.robot.left, self.robot.right = a[:7].tolist(), a[7:].tolist()
        self.scene.step()
        ev = self.script.get(self.take_action_cnt, {})
        if "z" in ev:
            self.actor.z = ev["z"]
        self.eval_success = self.eval_success or ev.get("success", False)
        self.eval_fail = self.eval_fail or ev.get("fail", False)
        self.contact = ev.get("contact", False)
        self.oob = ev.get("oob", False)
        if self._metrics_tracker is not None:  # DOMINO's _record_metrics_step
            self._metrics_tracker.on_step()

    def get_obs(self):
        img = np.zeros((240, 320, 3), dtype=np.uint8)
        left, right = self.robot.left, self.robot.right
        pose = [0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0]
        return {
            "observation": {c: {"rgb": img} for c in CAMERAS},
            "joint_action": {"left_arm": left[:6], "left_gripper": left[6],
                             "right_arm": right[:6], "right_gripper": right[6],
                             "vector": np.array(left + right)},
            "endpose": {"left_endpose": pose, "right_endpose": pose},
        }

    def check_gripper_contact_dynamic_object(self):
        self.calls.append("contact")
        return self.contact

    def stop_dynamic_object_motion(self):
        self.calls.append("stop")
        self._dynamic_object_stopped = True
        return True

    def check_dynamic_object_boundary(self):
        self.calls.append("boundary")
        return not self.oob

    def close_env(self, clear_cache=False):
        self.closes.append(clear_cache)

    def release_episode_resources(self):
        self.closes.append("release")


class FakeTracker:
    """The part of DOMINO's ``EvalMetricsTracker`` the driver uses, with its scoring rule.

    Route completion: 100 on success, else ``progress`` (set by the test); the
    Manipulation Score is that times 0.5 per out-of-bounds record and 0.8 per clutter hit.
    """

    instances: ClassVar[list] = []

    def __init__(self, env, args):
        self.env, self.args = env, args
        self.steps, self.out_of_bounds, self.clutter_hits = 0, 0, 0
        self.progress, self.started, self.calls = 0.0, 0, []
        FakeTracker.instances.append(self)

    def on_episode_start(self):
        self.started += 1

    def on_step(self):
        self.steps += 1

    def record_out_of_bounds(self):
        self.out_of_bounds += 1

    def get_episode_metrics(self, success, fail_reason=None, seed=None):
        self.calls.append((success, fail_reason, seed))
        rc = 100.0 if success else self.progress
        factor = 0.5 ** self.out_of_bounds * 0.8 ** self.clutter_hits
        return SimpleNamespace(route_completion=rc, manipulation_score=rc * factor)


def fake_describe(task_name, infos, n):
    (info,) = infos
    return [{"seen": [f"seen {info['A']}"], "unseen": [f"unseen {info['A']}"]}]


def write_manifest(base, task="adjust_bottle", config="demo_clean_dynamic", seeds=SEEDS,
                   metadata=None, version=MANIFEST_FORMAT_VERSION):
    """A DOMINO manifest (pickle plus JSON summary) the way ``EpisodeManifest.save`` writes it."""
    meta = {"format_version": version, "task_name": task, "task_config": config,
            "embodiment": ["aloha-agilex"], "cli_seed": 0, "st_seed": 100000,
            "test_num": len(seeds), "use_dynamic": True, "dynamic_level": 1,
            "dynamic_coefficient": 0.1, **(metadata or {})}
    entries = [{"seed": s, "episode_info": {"info": {"A": f"bottle{s}"}},
                "dynamic_motion_info": {"seed": s, "end_position": [0.1, 0.0, 0.75]}}
               for s in seeds]
    path = Path(base) / task / config / "seed0.pkl"
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as f:
        pickle.dump({"metadata": meta, "entries": entries, "rejected": []}, f)
    with open(path.with_suffix(".json"), "w") as f:
        json.dump({"metadata": meta, "accepted_seeds": list(seeds), "rejected": []}, f)
    return path


@pytest.fixture
def domino_root(tmp_path, monkeypatch):
    """A stand-in DOMINO checkout; RoboTwin's arg resolution returns :data:`ARGS`."""
    root = tmp_path / "DOMINO"
    (root / "script").mkdir(parents=True)
    (root / "script" / "eval_metrics.py").write_text("")
    (root / "envs").mkdir()
    (root / "envs" / "_base_task.py").write_text("")

    def load_args(self):
        self._root = root
        return dict(ARGS, task_name=self.task_name, task_config=self.task_config)

    def load_upstream(self, _root):
        self._describe, self._tracker_cls = fake_describe, FakeTracker

    monkeypatch.setattr(RoboTwinRobot, "_load_args", load_args)
    monkeypatch.setattr(DominoRobot, "_load_upstream", load_upstream)
    FakeTracker.instances = []
    return root


def fake_robot(root, env, seeds=SEEDS, **kw):
    path = write_manifest(root / "eval_manifest", seeds=seeds, **kw)
    robot = DominoRobot("adjust_bottle", "demo_clean_dynamic", path, seeds=seeds,
                        root=str(root))
    robot._create_env = lambda: env
    robot.connect()
    return robot


def step(robot, n=1):
    for _ in range(n):
        robot.idle_step()


# ----------------------------------------------------------------- manifests


def test_load_and_check_manifest(tmp_path):
    path = write_manifest(tmp_path)
    payload = load_manifest(path)
    assert [e["seed"] for e in payload["entries"]] == SEEDS
    check_manifest(payload["metadata"], ARGS)
    with pytest.raises(ValueError, match="dynamic_level"):
        check_manifest(payload["metadata"], dict(ARGS, dynamic_level=2))
    with pytest.raises(ValueError, match="task_config"):
        check_manifest(payload["metadata"], dict(ARGS, task_config="demo_random_dynamic"))
    with pytest.raises(ValueError, match="use_dynamic"):
        check_manifest(payload["metadata"], {k: v for k, v in ARGS.items() if k != "use_dynamic"})
    with pytest.raises(ValueError, match="format"):
        load_manifest(write_manifest(tmp_path / "old", version=0))


def test_connect_checks_manifest_against_config_and_summary(domino_root):
    with pytest.raises(ValueError, match="dynamic_coefficient"):
        fake_robot(domino_root, FakeDominoEnv(), metadata={"dynamic_coefficient": 0.2})
    path = write_manifest(domino_root / "other", seeds=[100000, 100002, 100003])
    robot = DominoRobot("adjust_bottle", "demo_clean_dynamic", path, seeds=SEEDS)
    robot._create_env = FakeDominoEnv
    with pytest.raises(ValueError, match="do not match"):
        robot.connect()
    (domino_root / "script" / "eval_metrics.py").unlink()
    with pytest.raises(RuntimeError, match="not a DOMINO checkout"):
        fake_robot(domino_root, FakeDominoEnv())


# -------------------------------------------------------------------- driver


def test_reset_restores_motion_draws_instruction_and_starts_tracker(domino_root):
    env = FakeDominoEnv()
    robot = fake_robot(domino_root, env)
    robot.reset(100001)
    assert env.setups == [(1, 100001)]
    assert env.motions == [{"seed": 100001, "end_position": [0.1, 0.0, 0.75]}]
    assert robot.instruction == "unseen bottle100001" and env.instructions == [robot.instruction]
    tracker = FakeTracker.instances[-1]
    assert tracker.started == 1 and env._metrics_tracker is tracker
    step(robot, 2)
    assert tracker.steps == 2  # on_step runs inside take_action


def test_seen_instructions_and_unknown_seed(domino_root):
    path = write_manifest(domino_root / "eval_manifest")
    robot = DominoRobot("adjust_bottle", "demo_clean_dynamic", path, seeds=SEEDS,
                        instruction_kind="seen")
    env = FakeDominoEnv()
    robot._create_env = lambda: env
    robot.connect()
    robot.reset(100000)
    assert robot.instruction == "seen bottle100000"
    with pytest.raises(ValueError, match="not in the episode manifest"):
        robot.reset(100002)
    with pytest.raises(ValueError, match="instruction_kind"):
        DominoRobot("adjust_bottle", "demo_clean_dynamic", path, seeds=SEEDS,
                    instruction_kind="both")


def test_motion_that_does_not_start_raises(domino_root):
    robot = fake_robot(domino_root, FakeDominoEnv(motion_ok=False))
    with pytest.raises(RuntimeError, match="did not start"):
        robot.reset(100000)


def test_close_and_release_between_episodes(domino_root):
    env = FakeDominoEnv()
    robot = fake_robot(domino_root, env)
    robot.reset(100000)
    robot.reset(100001)
    assert env.closes == [False, "release"]
    tracker = FakeTracker.instances[0]
    assert tracker.calls == [(False, None, 100000)]  # scored before close_env
    robot.disconnect()
    assert env.closes == [False, "release", True, "release"]


def test_success_ends_the_episode(domino_root):
    env = FakeDominoEnv(script={2: {"success": True}})
    robot = fake_robot(domino_root, env)
    robot.reset(100000)
    step(robot)
    assert not robot.done
    step(robot)
    assert robot.success and robot.done and robot.fail_reason is None
    assert robot.episode_scores() == {"manipulation_score": 100.0, "route_completion": 100.0}


def test_lift_check_turns_success_without_lift_into_failure(domino_root):
    config = {"check_z_threshold": 0.05}
    env = FakeDominoEnv(script={1: {"success": True}}, config=config)
    robot = fake_robot(domino_root, env)
    robot.reset(100000)
    step(robot)
    assert robot.done and not robot.success and robot.reward == 0.0
    assert robot.fail_reason == "object_not_lifted"
    # Lifted once, earlier: success stands even if the object came down again.
    env2 = FakeDominoEnv(script={1: {"z": 0.85}, 2: {"z": 0.75}, 3: {"success": True}},
                         config=config)
    robot2 = fake_robot(domino_root, env2)
    robot2.reset(100000)
    step(robot2, 3)
    assert robot2.success and robot2.done
    # The lift is judged on the check actor when the config names one.
    other = FakeActor(z=0.5)
    env3 = FakeDominoEnv(script={1: {"z": 0.9, "success": True}},
                         config={"check_z_threshold": 0.05, "check_z_actor": other})
    robot3 = fake_robot(domino_root, env3)
    robot3.reset(100000)
    step(robot3)
    assert robot3.done and not robot3.success and robot3.fail_reason == "object_not_lifted"


def test_success_is_checked_before_bounds(domino_root):
    env = FakeDominoEnv(script={1: {"success": True, "oob": True, "contact": True}})
    robot = fake_robot(domino_root, env)
    robot.reset(100000)
    step(robot)
    assert robot.success and env.calls == []
    assert FakeTracker.instances[-1].out_of_bounds == 0


def test_out_of_bounds_fails_and_is_penalised(domino_root):
    env = FakeDominoEnv(script={2: {"oob": True}})
    robot = fake_robot(domino_root, env)
    robot.reset(100000)
    step(robot)
    assert not robot.done and env.calls == ["contact", "boundary"]
    tracker = FakeTracker.instances[-1]
    tracker.progress = 40.0
    step(robot)
    assert robot.done and not robot.success and env.eval_fail
    assert robot.fail_reason == "out_of_bounds" and tracker.out_of_bounds == 1
    assert robot.episode_scores() == {"manipulation_score": 20.0, "route_completion": 40.0}
    assert tracker.calls == [(False, "out_of_bounds", 100000)]


def test_contact_stops_the_object_so_bounds_no_longer_apply(domino_root):
    env = FakeDominoEnv(script={1: {"contact": True}, 2: {"oob": True}})
    robot = fake_robot(domino_root, env)
    robot.reset(100000)
    step(robot)
    assert env.calls == ["contact", "stop"] and env._dynamic_object_stopped
    step(robot)
    assert not robot.done and robot.fail_reason is None


def test_contact_does_not_stop_when_the_task_says_so(domino_root):
    env = FakeDominoEnv(script={1: {"contact": True, "oob": True}},
                        config={"stop_on_contact": False})
    robot = fake_robot(domino_root, env)
    robot.reset(100000)
    step(robot)
    assert "stop" not in env.calls
    assert robot.done and robot.fail_reason == "out_of_bounds"


def test_eval_fail_ends_the_episode(domino_root):
    env = FakeDominoEnv(script={1: {"fail": True}})
    robot = fake_robot(domino_root, env)
    robot.reset(100000)
    step(robot)
    assert robot.done and not robot.success and robot.fail_reason == "eval_fail"


def test_step_limit_and_scores_without_an_episode(domino_root):
    env = FakeDominoEnv(step_lim=2)
    robot = fake_robot(domino_root, env)
    assert robot.episode_scores() == {"manipulation_score": 0.0, "route_completion": 0.0}
    robot.reset(100000)
    FakeTracker.instances[-1].progress = 12.5
    step(robot, 2)
    assert robot.done and not robot.success and robot.fail_reason is None
    assert robot.episode_scores() == {"manipulation_score": 12.5, "route_completion": 12.5}
    robot.reset(100001)  # the finished episode's scores are not carried over
    assert robot.episode_scores()["route_completion"] == 0.0


# ----------------------------------------------------------------- benchmark


def test_tasks_and_settings():
    tasks = DominoBenchmark().tasks()
    assert len(tasks) == 35 == len(TASKS)
    assert [t.name for t in tasks] == sorted(t.name for t in tasks)
    assert tasks[0].name == "adjust_bottle" and tasks[0].max_steps == 400
    assert tasks[0].trials == TRIALS == 100
    assert tasks[0].tags == {"setting": "easy", "scale": "L2", "interface": "position"}
    assert max(t.max_steps for t in tasks) == 1700
    hard = DominoBenchmark(setting="hard", trials=3, max_steps=9)
    assert hard.task_config == SETTINGS["hard"] == "demo_random_dynamic"
    assert hard.tasks()[4].max_steps == 9 and hard.tasks()[0].tags["setting"] == "hard"
    assert DominoBenchmark().metrics() == {"manipulation_score": True, "route_completion": True}
    for bad in ({"setting": "medium"}, {"trials": 0}, {"instruction": "both"}):
        with pytest.raises(ValueError):
            DominoBenchmark(**bad)


def test_manifest_path_and_seeds(tmp_path):
    write_manifest(tmp_path)
    bench = DominoBenchmark(manifest_dir=str(tmp_path), trials=2)
    task = bench.task(0)
    assert bench.manifest_path(task) == tmp_path / "adjust_bottle" / "demo_clean_dynamic" / "seed0.pkl"
    assert [bench.episode_seed(task, k) for k in range(2)] == SEEDS[:2]
    with pytest.raises(ValueError, match="holds 3 episodes, 4 trials"):
        DominoBenchmark(manifest_dir=str(tmp_path), trials=4).seeds(task)
    with pytest.raises(FileNotFoundError, match="screen_episodes.py --task_name beat_block_hammer"):
        bench.seeds(bench.task(1))
    other = DominoBenchmark(manifest_dir=str(tmp_path), manifest_seed=3)
    assert other.manifest_path(task).name == "seed3.pkl"


class FakeDomino(DominoBenchmark):
    def __init__(self, script=None, **options):
        super().__init__(**options)
        self.script, self.envs = script, []

    def make_robot(self, task):
        robot = super().make_robot(task)
        env = FakeDominoEnv(script=self.script)
        self.envs.append(env)
        robot._create_env = lambda: env
        return robot


def test_idle_run_through_the_evaluator_records_metrics(domino_root, tmp_path):
    write_manifest(tmp_path)
    bench = FakeDomino(manifest_dir=str(tmp_path), trials=3, max_steps=4, root=str(domino_root))
    result = run_benchmark(bench, IdlePolicy(), task_ids=[0])
    assert result.num_episodes == 3 and result.success_rate == 0.0
    assert [e.seed for e in result.episodes] == SEEDS
    assert all(e.ended == "max_steps" and e.steps == 4 for e in result.episodes)
    assert all(e.metrics == {"manipulation_score": 0.0, "route_completion": 0.0}
               for e in result.episodes)
    env = bench.envs[0]
    assert env.setups == [(0, 100000), (1, 100001), (2, 100003)]
    assert env.closes == [False, "release", False, "release", True, "release"]


def test_success_and_out_of_bounds_through_the_evaluator(domino_root, tmp_path):
    write_manifest(tmp_path)
    bench = FakeDomino(script={2: {"success": True}}, manifest_dir=str(tmp_path), trials=1,
                       root=str(domino_root))
    ep = run_benchmark(bench, IdlePolicy(), task_ids=[0]).episodes[0]
    assert ep.success and ep.ended == "success" and ep.steps == 2
    assert ep.metrics == {"manipulation_score": 100.0, "route_completion": 100.0}
    bench = FakeDomino(script={3: {"oob": True}}, manifest_dir=str(tmp_path), trials=1,
                       root=str(domino_root))
    ep = run_benchmark(bench, IdlePolicy(), task_ids=[0]).episodes[0]
    assert not ep.success and ep.ended == "done" and ep.steps == 3
    assert ep.metrics == {"manipulation_score": 0.0, "route_completion": 0.0}
    assert FakeTracker.instances[-1].out_of_bounds == 1


def test_missing_task_module_fails_cleanly(monkeypatch):
    import importlib

    def no_module(name, *a, **kw):
        raise ImportError(name)

    monkeypatch.setattr(importlib, "import_module", no_module)
    robot = DominoRobot("adjust_bottle", "demo_clean_dynamic", "m.pkl", seeds=[1])
    with pytest.raises(ImportError, match=r"domino benchmark.*hibench\[robotwin\]"):
        robot._create_env()


# -------------------------------------------------------------- real sim


def _domino_root():
    root = os.environ.get("DOMINO_ROOT")
    if not root or not os.path.isdir(os.path.join(root, "assets", "embodiments")):
        return None
    try:
        import sapien  # noqa: F401
    except ImportError:
        return None
    return root


@pytest.mark.skipif(_domino_root() is None,
                    reason="DOMINO not available (set DOMINO_ROOT, install sapien)")
def test_real_sim_smoke():
    """adjust_bottle x 1 trial x 2 steps on the checkout's screened manifest."""
    bench = DominoBenchmark(trials=1, max_steps=2, root=_domino_root())
    seen = []

    def act(obs, episode):
        seen.append(obs)
        return Action(mode=ControlMode.POSITION, joint_target=obs.joint_pos, gripper=obs.gripper)

    result = run_benchmark(bench, Policy(act), task_ids=[0])
    ep = result.episodes[0]
    assert ep.seed == bench.episode_seed(bench.task(0), 0) and ep.steps <= 2
    assert seen[0].images["head_camera"].shape == (240, 320, 3)
    assert set(ep.metrics) == {"manipulation_score", "route_completion"}
