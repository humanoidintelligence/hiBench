"""vla_eval bridge: fake StepBenchmarks for the plain env, one real SimplerEnv smoke test."""

import importlib.util
import os

import numpy as np
import pytest
from hirobot import Action, ControlMode

from hibench import IdlePolicy, Policy, run_benchmark
from hibench.benchmarks.vla_eval import PROFILES, VlaEvalBenchmark, VlaEvalRobot


class _Result:
    def __init__(self, obs, reward=0.0, done=False, info=None):
        self.obs, self.reward, self.done, self.info = obs, reward, done, info or {}


class _Env:
    def __init__(self):
        self.seeds = []

    def seed(self, s):
        self.seeds.append(s)


class FakeBench:
    """A vla-eval StepBenchmark: the scene is the episode index, success when x reaches 3."""

    step_dt = 0.2

    def __init__(self, horizon=10, done_on_success=True, **params):
        self.params = params
        self.horizon = horizon
        self.done_on_success = done_on_success
        self.env_seed = params.get("seed")
        self._env = _Env()
        self.actions = []
        self.cleaned = False

    def get_tasks(self):
        return [{"name": "pick"}, {"name": "place"}]

    def reset(self, task):
        self.episode = task["episode_idx"]
        self.task = task
        self.x = float(self.episode)
        self.t = 0
        return {"x": self.x}

    def step(self, action):
        a = np.asarray(action["actions"])
        assert a.shape == (7,)
        self.actions.append(a.copy())
        self.x += a[0]
        self.t += 1
        hit = self.x >= 3.0
        return _Result({"x": self.x}, reward=float(hit), done=hit and self.done_on_success,
                       info={"truncated": self.t >= self.horizon, "hit": hit})

    def make_obs(self, raw, task):
        return {"images": {"primary": np.full((4, 4, 3), int(raw["x"]), np.uint8)},
                "task_description": f"{task['name']} #{task['episode_idx']}",
                "states": [raw["x"], 0.0]}

    def check_done(self, r):
        return r.done or r.info["truncated"]

    def get_step_result(self, r):
        return {"success": bool(r.info["hit"])}

    def cleanup(self):
        self.cleaned = True


def fake_factory(**kw):
    made = []

    def factory(profile, params, render):
        bench = FakeBench(**{**params, **kw})
        made.append(bench)
        return bench

    factory.made = made
    return factory


def robot(name="libero", gripper="openness", task="pick", **kw):
    p = PROFILES[name]
    factory = fake_factory(**kw)
    r = VlaEvalRobot(p, dict(p.params), task=task, gripper=gripper, factory=factory)
    r.connect()
    return r, factory.made[0]


def delta(dx=0.0, g=1.0):
    return Action(mode=ControlMode.CARTESIAN_DELTA,
                  ee_targets={"eef": np.array([dx, 0, 0, 0, 0, 0.0])}, gripper={"eef": g})


# ----------------------------------------------------------------- mapping


@pytest.mark.parametrize("name, opening, raw", [
    ("libero", 1.0, -1.0), ("libero", 0.0, 1.0), ("libero_plus", 0.25, 0.5),
    ("simpler_widowx", 1.0, 1.0), ("simpler_widowx", 0.0, 0.0),
    ("calvin", 1.0, 1.0), ("calvin", 0.0, -1.0),
])
def test_action_and_gripper_mapping(name, opening, raw):
    r, bench = robot(name, task=None if PROFILES[name].tasks else "pick")
    r.reset(0)
    r.send_action(Action(mode=ControlMode.CARTESIAN_DELTA,
                         ee_targets={"eef": np.arange(6.0) / 10}, gripper={"eef": opening}))
    np.testing.assert_allclose(bench.actions[-1], list(np.arange(6.0) / 10) + [raw])


def test_raw_gripper_passes_through():
    r, bench = robot(gripper="raw")
    r.reset(0)
    r.send_action(delta(g=-0.3))
    assert bench.actions[-1][6] == pytest.approx(-0.3)


def test_bad_actions_are_refused():
    r, _ = robot()
    r.reset(0)
    with pytest.raises(ValueError, match="CARTESIAN_DELTA"):
        r.send_action(Action(mode=ControlMode.POSITION, joint_target=np.zeros(7)))
    with pytest.raises(ValueError, match="needs"):
        r.send_action(Action(mode=ControlMode.CARTESIAN_DELTA, ee_targets={"eef": np.zeros(6)}))
    with pytest.raises(ValueError, match="7 dims"):
        r.send_action(Action(mode=ControlMode.CARTESIAN_DELTA,
                             ee_targets={"eef": np.zeros(7)}, gripper={"eef": 1.0}))
    with pytest.raises(ValueError, match="gripper"):
        VlaEvalRobot(PROFILES["libero"], gripper="closedness")


def test_observation_mapping():
    r, _ = robot()
    r.reset(2)
    obs = r.get_observation()
    assert set(obs.images) == {"primary"} and obs.images["primary"][0, 0, 0] == 2
    assert obs.instruction == "pick #2" == r.instruction
    np.testing.assert_allclose(obs.extra["states"], [2.0, 0.0])


def test_seed_is_episode_index_and_libero_reseeds_every_reset():
    r, bench = robot()
    r.reset(1)
    assert bench.episode == 1 and r.get_observation().images["primary"][0, 0, 0] == 1
    r.reset(None)
    assert bench.episode == 0
    assert bench.env_seed == 7 and bench._env.seeds == [7, 7]
    w, wbench = robot("simpler_widowx", task=None)
    w.reset(3)
    assert wbench.episode == 3 and wbench._env.seeds == []


def test_task_selection_by_name():
    r, bench = robot(task="place")
    r.reset(0)
    assert bench.task["name"] == "place"
    with pytest.raises(KeyError, match="nope"):
        robot(task="nope")


# ------------------------------------------------------------ success / done


def test_success_and_done():
    r, _ = robot()
    r.reset(1)
    r.send_action(delta(1.0))
    assert not r.success and not r.done and r.reward == 0.0
    r.send_action(delta(1.0))
    assert r.success and r.done and r.result == {"success": True}


def test_success_counts_only_on_the_ending_step():
    # SimplerEnv's truncation mode: the env is "terminated" midway, success is read at the end.
    r, _ = robot("simpler_widowx", task=None, horizon=3, done_on_success=False)
    r.reset(2)
    r.send_action(delta(1.0))  # x=3: hit, but not done
    assert r.result["success"] and not r.done and not r.success
    r.send_action(delta(-1.0))  # x=2
    r.send_action(delta(0.0))  # truncated, not hit
    assert r.done and not r.success


def test_hold_sends_nothing_and_idle_step_keeps_gripper():
    r, bench = robot()
    r.reset(0)
    r.hold()
    assert bench.actions == []
    r.send_action(delta(0.5, g=0.0))
    r.idle_step()
    np.testing.assert_allclose(bench.actions[-1], [0, 0, 0, 0, 0, 0, 1.0])
    assert r.now() == pytest.approx(2 * 0.2)
    r.reset(0)
    r.idle_step()  # before any action: the gripper starts open
    assert bench.actions[-1][6] == -1.0 and r.now() == pytest.approx(0.2)


def test_idle_step_on_sticky_gripper_is_no_change():
    p = PROFILES["simpler_google_robot"]
    factory = fake_factory()
    r = VlaEvalRobot(p, {"gripper_mode": "sticky"}, factory=factory)
    r.connect()
    r.reset(0)
    r.send_action(delta(g=0.0))
    r.idle_step()
    assert factory.made[0].actions[-1][6] == 0.5


def test_disconnect_cleans_up():
    r, bench = robot()
    r.disconnect()
    assert bench.cleaned and r.bench is None


# ---------------------------------------------------------------- benchmark


def test_profiles_follow_reference_configs():
    widowx = VlaEvalBenchmark().tasks()
    assert [t.name for t in widowx][:2] == ["stack_green_cube", "put_carrot_on_plate"]
    assert all(t.trials == 24 and t.max_steps == 0 for t in widowx)
    google = VlaEvalBenchmark(suite="simpler_google_robot").tasks()
    assert len(google) == 6
    assert PROFILES["libero"].budget("libero_10") == 520
    assert PROFILES["libero_pro"].budget("libero_goal_swap") == 300
    assert PROFILES["libero_mem"].budget("libero_mem") == 1000
    with pytest.raises(ValueError, match="unknown"):
        VlaEvalBenchmark(suite="nope")
    with pytest.raises(ValueError, match="no splits"):
        VlaEvalBenchmark(suite="simpler_widowx", split="x")


def test_robocasa_profile_follows_eval_yaml():
    b = VlaEvalBenchmark(suite="robocasa")
    tasks = b.tasks()
    assert len(tasks) == 24 and tasks[0].name == "PnPCounterToCab"
    assert tasks[-1].name == "TurnOffMicrowave"
    assert "NavigateKitchen" not in {t.name for t in tasks}
    # Each episode ends at the task's own registry horizon: no hiBench step cut.
    assert all(t.trials == 50 and t.max_steps == 0 for t in tasks)
    assert {t.tags["suite"] for t in tasks} == {"robocasa"}
    r = b.make_robot(tasks[8])
    assert r.params == {"robot": "PandaOmron", "camera_size": 128, "obj_instance_split": "B",
                        "eval_scenes": True, "seed": 0, "send_state": True,
                        "tasks": ["OpenSingleDoor"]}
    assert r.task_name is None and not PROFILES["robocasa"].reseed_env
    assert [c.name for c in r.embodiment.cameras] == ["robot0_agentview_left",
                                                       "robot0_eye_in_hand"]


@pytest.mark.parametrize("opening, raw", [(1.0, -1.0), (0.0, 1.0), (0.75, -0.5)])
def test_robocasa_gripper_is_panda_sign(opening, raw):
    # robosuite's Panda gripper reads the sign: -1 opens.
    r, bench = robot("robocasa", task=None)
    r.reset(4)
    r.send_action(delta(0.1, g=opening))
    assert bench.episode == 4
    np.testing.assert_allclose(bench.actions[-1], [0.1, 0, 0, 0, 0, 0, raw])


def test_params_option_reaches_the_benchmark():
    b = VlaEvalBenchmark(params={"success_mode": "early_stop"})
    r = b.make_robot(b.tasks()[1])
    assert r.params == {"success_mode": "early_stop", "task_name": "widowx_carrot_on_plate"}
    lib = VlaEvalBenchmark(suite="libero", split="libero_10")
    assert lib.params["suite"] == "libero_10" and lib.params["seed"] == 7


class FakeVlaEval(VlaEvalBenchmark):
    def __init__(self, **options):
        super().__init__(**options)
        self.factory = fake_factory()

    def _task_list(self):
        return [("pick", "pick", {}), ("place", "place", {})]

    def make_robot(self, task):
        return VlaEvalRobot(self.profile, self.params, task=task.name, factory=self.factory)


def test_run_benchmark_idle_policy_through_evaluator():
    bench = FakeVlaEval(suite="libero", trials=2, max_steps=4)
    result = run_benchmark(bench, IdlePolicy())
    assert result.num_episodes == 4 and result.success_rate == 0.0
    assert all(r.ended == "max_steps" and r.steps == 4 for r in result.episodes)
    assert all(r.sim_s == pytest.approx(0.8) for r in result.episodes)
    assert [b.episode for b in bench.factory.made] == [1, 1]


def test_run_benchmark_pushing_policy_succeeds():
    bench = FakeVlaEval(suite="libero", trials=3, max_steps=10)
    result = run_benchmark(bench, Policy(act=lambda obs, ep: delta(1.0)))
    steps = [r.steps for r in result.episodes if r.task_id == 0]
    assert result.success_rate == 1.0 and steps == [3, 2, 1]


# ------------------------------------------------------------------- CALVIN


class FakeChain(FakeBench):
    """CALVIN-like: 5 chained subtasks, each done when x gains 2 since it began; 3 steps each."""

    ep_len = 3

    def get_tasks(self):
        return [{"name": f"seq_{i:04d}", "eval_sequence": [f"sub{k}" for k in range(5)]}
                for i in range(int(self.params.get("num_sequences", 2)))]

    def reset(self, task):
        self.task, self.x, self.t, self.start, self.done_n = task, 0.0, 0, 0.0, 0
        self.restart = False
        return {"x": 0.0}

    def step(self, action):
        a = np.asarray(action["actions"])
        self.actions.append(a.copy())
        self.x += a[0]
        self.t += 1
        if self.x - self.start >= 2.0:
            self.done_n += 1
            if self.done_n == 5:
                return _Result({"x": self.x}, reward=1.0, done=True, info={"success": True})
            self.start, self.t, self.restart = self.x, 0, True
            return _Result({"x": self.x}, info={"completed": self.done_n})
        if self.t >= self.ep_len:
            return _Result({"x": self.x}, done=True,
                           info={"success": False, "completed": self.done_n})
        return _Result({"x": self.x})

    def make_obs(self, raw, task):
        obs = {"images": {"rgb_static": np.zeros((2, 2, 3), np.uint8)},
               "task_description": task["eval_sequence"][min(self.done_n, 4)]}
        if self.restart:
            obs["episode_restart"], self.restart = True, False
        return obs

    def check_done(self, r):
        return r.done

    def get_step_result(self, r):
        return {"success": r.info.get("success", False),
                "completed_subtasks": r.info.get("completed", self.done_n)}


class FakeCalvin(VlaEvalBenchmark):
    def __init__(self, **options):
        super().__init__(suite="calvin", **options)
        self.made = []

    def make_robot(self, task):
        def factory(profile, params, render):
            self.made.append(FakeChain(**params))
            return self.made[-1]
        return VlaEvalRobot(self.profile, self.params, task=task.name, factory=factory)


def test_calvin_profile_protocol(monkeypatch):
    bench = VlaEvalBenchmark(suite="calvin")
    tasks = bench.tasks()
    assert len(tasks) == 1000 and tasks[0].name == "seq_0000" and tasks[-1].name == "seq_0999"
    assert all(t.trials == 1 and t.max_steps == 1800 for t in tasks)
    assert tasks[0].tags["suite"] == "calvin"
    assert bench.options["split"] == "abc_d"  # named in the run spec
    assert bench.params == {"num_sequences": 1000, "seed": 0, "send_wrist_image": True,
                            "send_state": True}
    assert set(bench.metrics()) == {"completed_subtasks", "avg_len",
                                    *(f"success_at_{k}" for k in range(1, 6))}
    with pytest.raises(ValueError, match="only split 'abc_d'"):
        VlaEvalBenchmark(suite="calvin", split="d_d")
    monkeypatch.setenv("CALVIN_DATASET_PATH", "/data/calvin/validation")
    assert bench.make_robot(tasks[3]).params["dataset_path"] == "/data/calvin/validation"
    explicit = VlaEvalBenchmark(suite="calvin", params={"dataset_path": "/x"})
    assert explicit.make_robot(tasks[0]).params["dataset_path"] == "/x"
    assert VlaEvalBenchmark().metrics() == {}


def test_calvin_instruction_follows_the_chain():
    bench = FakeCalvin(params={"num_sequences": 1})
    r = bench.make_robot(bench.tasks()[0])
    r.connect()
    r.reset(0)
    assert r.get_observation().instruction == "sub0"
    r.send_action(delta(1.0))
    r.send_action(delta(1.0))
    obs = r.get_observation()
    assert obs.instruction == "sub1" and obs.extra["episode_restart"] is True
    assert r.completed_subtasks == 1 and not r.done
    assert "episode_restart" not in r.get_observation().extra


def _chain_policy(subtasks):
    """Pushes until ``subtasks`` subtasks are done, then idles."""
    def act(obs, ep):
        return delta(1.0 if int(obs.instruction[3:]) < subtasks else 0.0)
    return Policy(act=act)


@pytest.mark.parametrize("subtasks, ended, success", [
    (0, "done", False), (2, "done", False), (5, "success", True)])
def test_calvin_chain_metric(subtasks, ended, success):
    bench = FakeCalvin(params={"num_sequences": 1})
    rec = run_benchmark(bench, _chain_policy(subtasks)).episodes[0]
    assert rec.ended == ended and rec.success is success
    assert rec.metrics["completed_subtasks"] == rec.metrics["avg_len"] == subtasks
    assert [rec.metrics[f"success_at_{k}"] for k in range(1, 6)] == [
        float(k <= subtasks) for k in range(1, 6)]


def test_calvin_budget_cut_keeps_completed_subtasks():
    bench = FakeCalvin(params={"num_sequences": 2})
    result = run_benchmark(bench, _chain_policy(5), max_steps=5)
    assert all(r.ended == "max_steps" for r in result.episodes)
    assert result.metrics["avg_len"] == 2.0 and result.success_rate == 0.0


# ------------------------------------------------------------------ real sim


@pytest.mark.skipif(importlib.util.find_spec("simpler_env") is None
                    or importlib.util.find_spec("vla_eval") is None,
                    reason="SimplerEnv / vla-eval not installed")
def test_real_simpler_widowx_smoke():
    os.environ.setdefault("MUJOCO_GL", "egl")
    bench = VlaEvalBenchmark(suite="simpler_widowx", trials=1, max_steps=3)
    result = run_benchmark(bench, IdlePolicy(), task_ids=[0])
    rec = result.episodes[0]
    assert rec.ended == "max_steps" and rec.steps == 3 and rec.sim_s == pytest.approx(0.6)


@pytest.mark.skipif(importlib.util.find_spec("robocasa") is None
                    or importlib.util.find_spec("vla_eval") is None,
                    reason="RoboCasa v0.2 / vla-eval not installed")
def test_real_robocasa_smoke():
    os.environ.setdefault("MUJOCO_GL", "egl")
    bench = VlaEvalBenchmark(suite="robocasa", trials=1, max_steps=3)
    result = run_benchmark(bench, IdlePolicy(), task_ids=[0])
    rec = result.episodes[0]
    assert rec.ended == "max_steps" and rec.steps == 3 and rec.sim_s == pytest.approx(0.15)


@pytest.mark.skipif(importlib.util.find_spec("calvin_env") is None
                    or importlib.util.find_spec("vla_eval") is None
                    or not os.environ.get("CALVIN_DATASET_PATH"),
                    reason="CALVIN / vla-eval not installed, or CALVIN_DATASET_PATH unset")
def test_real_calvin_smoke():
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "1")
    bench = VlaEvalBenchmark(suite="calvin")
    result = run_benchmark(bench, IdlePolicy(), task_ids=[0], max_steps=20)
    rec = result.episodes[0]
    assert rec.ended == "max_steps" and rec.steps == 20 and rec.sim_s == pytest.approx(20 / 30)
    assert rec.metrics["completed_subtasks"] == 0.0
