"""A method in its own process, the environment in hiBench's.

Two remote shapes, both against a fake method server started as a subprocess (standard library only):

* VLA shape: the rollout thread asks the server for an action per observation (``POST /act``).
* agent shape: the rollout starts an episode on the server (``POST /episodes``) and the server
  calls back into a robot-tools server that the policy opens for the episode. The callbacks are
  answered on the rollout thread, the one that created the scene, through a call queue: LIBERO's
  EGL renders garbage from any other thread (measured 2026-12-11).

The Evaluator stays the judge in both: seed, step budget and success are the protocol's, whatever
the server says.
"""

import json
import queue
import subprocess
import sys
import textwrap
import threading
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import numpy as np
import pytest
from hirobot import Action, ControlMode

from hibench import Policy, SelfReport, SuiteResult, make_benchmark, run_benchmark, run_spec
from hibench.evaluator import EpisodeOver

# The fake method: /act answers a joint target that reaches the goal ("good") or stays put
# ("idle"); /episodes plays an agent that reads the observation and sends actions through the
# tools URL it is given until a tool says the episode is over, then reports "finished".
SERVER = textwrap.dedent('''
    import json, sys, threading, urllib.request
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

    MODE = sys.argv[1]
    episodes = []
    lock = threading.Lock()

    def call(url, tool, args=None):
        req = urllib.request.Request(url, data=json.dumps({"tool": tool, "args": args or {}}).encode(),
                                     headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=30) as r:
            return json.loads(r.read())

    def target(obs):
        return obs["goal"] if MODE == "good" else obs["joint_pos"]

    class H(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def reply(self, obj):
            body = json.dumps(obj).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_POST(self):
            req = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            if self.path == "/act":
                return self.reply({"joint_target": target(req["observation"])})
            if self.path == "/episodes":
                with lock:
                    episodes.append(req["episode"])
                steps = 0
                while True:
                    obs = call(req["tools_url"], "get_observation")
                    if not obs["ok"]:
                        break
                    res = call(req["tools_url"], "send_action", {"joint_target": target(obs["data"])})
                    steps += 1
                    if not res["ok"]:
                        break
                return self.reply({"stop_reason": "episode_over", "steps": steps,
                                   "answer": "done", "claimed_success": True,
                                   "usage": {"llm_calls": steps, "input_tokens": 100 * steps}})
            self.send_error(404)

        def do_GET(self):
            if self.path == "/episodes":
                with lock:
                    return self.reply(list(episodes))
            self.send_error(404)

    srv = ThreadingHTTPServer(("127.0.0.1", 0), H)
    print(srv.server_address[1], flush=True)
    srv.serve_forever()
''')


@pytest.fixture
def method_server():
    """Start the fake method in its own process; yields ``start(mode) -> endpoint``."""
    procs = []

    def start(mode):
        p = subprocess.Popen([sys.executable, "-c", SERVER, mode], stdout=subprocess.PIPE, text=True)
        procs.append(p)
        return f"http://127.0.0.1:{int(p.stdout.readline())}"

    yield start
    for p in procs:
        p.kill()
        p.wait(timeout=10)


def post(url, obj, timeout=30.0):
    req = urllib.request.Request(url, data=json.dumps(obj).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


def obs_dict(obs):
    return {"joint_pos": obs.joint_pos.tolist(), "goal": obs.extra["goal"].tolist()}


def position(target):
    return Action(mode=ControlMode.POSITION, joint_target=np.asarray(target, dtype=float))


class RemoteVlaPolicy(Policy):
    """The VLA shape: one ``/act`` request per step, from the rollout thread."""

    def act(self, observation, episode):
        reply = post(self.options["endpoint"] + "/act", {"observation": obs_dict(observation)})
        return position(reply["joint_target"])


class RemoteAgentPolicy(Policy):
    """The agent shape: start the episode on the server, answer its tool calls on this thread."""

    def rollout(self, robot, episode):
        robot.connect()
        rollout_thread = threading.get_ident()
        calls: queue.Queue = queue.Queue()
        threads_used = set()

        def run_tool(tool, args):
            threads_used.add(threading.get_ident())
            if tool == "get_observation":
                return obs_dict(robot.get_observation())
            if tool == "send_action":
                robot.send_action(position(args["joint_target"]))
                return None
            raise ValueError(f"unknown tool {tool}")

        class Tools(BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def do_POST(self):
                req = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                done = queue.Queue(maxsize=1)
                calls.put((req["tool"], req.get("args", {}), done))
                ok, data = done.get()
                body = json.dumps({"ok": ok, "data": data}).encode()
                self.send_response(200)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

        tools = ThreadingHTTPServer(("127.0.0.1", 0), Tools)
        threading.Thread(target=tools.serve_forever, daemon=True).start()
        result: dict = {}

        def start_episode():
            try:
                result["reply"] = post(self.options["endpoint"] + "/episodes", {
                    "tools_url": f"http://127.0.0.1:{tools.server_address[1]}",
                    "instruction": episode.instruction,
                    "episode": {"task": episode.task.task_id, "trial": episode.trial, "seed": episode.seed},
                })
            except Exception as exc:  # noqa: BLE001
                result["error"] = exc
            finally:
                calls.put(None)

        try:
            robot.reset(episode.seed)
            threading.Thread(target=start_episode, daemon=True).start()
            while (item := calls.get(timeout=60)) is not None:
                tool, args, done = item
                try:
                    done.put((True, run_tool(tool, args)))
                except EpisodeOver:
                    done.put((False, "episode_over"))
            if "error" in result:
                raise result["error"]
        finally:
            tools.shutdown()
            tools.server_close()
            robot.disconnect()
        assert threads_used <= {rollout_thread}
        reply = result["reply"]
        return SelfReport(success=reply["claimed_success"], summary=reply["stop_reason"],
                          metrics={"agent_steps": reply["steps"], "usage": reply["usage"]})


def test_remote_vla_is_judged_by_the_evaluator(method_server):
    bench = make_benchmark("reach", trials=2)
    good = run_benchmark(bench, RemoteVlaPolicy(endpoint=method_server("good")))
    assert good.num_episodes == 6
    assert good.success_rate == 1.0
    idle = run_benchmark(make_benchmark("reach", trials=1, max_steps=5),
                         RemoteVlaPolicy(endpoint=method_server("idle")), task_ids=[0])
    assert idle.success_rate == 0.0
    assert [e.steps for e in idle.episodes] == [5]


def test_remote_agent_callbacks_run_on_the_rollout_thread(method_server):
    endpoint = method_server("good")
    result = run_benchmark(make_benchmark("reach", trials=2), RemoteAgentPolicy(endpoint=endpoint))
    assert result.success_rate == 1.0
    assert all(e.ended == "success" for e in result.episodes)
    with urllib.request.urlopen(endpoint + "/episodes", timeout=10) as r:
        seen = json.loads(r.read())
    # The server saw each episode's protocol seed, from hiBench, never a seed of its own choosing.
    assert [(s["task"], s["trial"], s["seed"]) for s in seen] == \
        [(e.task_id, e.trial, e.seed) for e in result.episodes]


def test_remote_agent_claim_is_recorded_not_scored(method_server):
    bench = make_benchmark("reach", trials=1, max_steps=4)
    result = run_benchmark(bench, RemoteAgentPolicy(endpoint=method_server("idle")), task_ids=[1])
    (ep,) = result.episodes
    assert ep.success is False and ep.ended == "max_steps"
    assert ep.steps == 4
    assert (ep.self_success, ep.self_summary) == (True, "episode_over")
    # What the method measured about itself rides along, structured, and is not scored.
    # (5 sends by its own count: the fifth hit the 4-step budget and was refused.)
    assert ep.self_metrics == {"agent_steps": 5, "usage": {"llm_calls": 5, "input_tokens": 500}}


def test_endpoint_is_not_part_of_the_run_identity(method_server):
    bench = make_benchmark("reach", trials=1)
    a_url, b_url = method_server("good"), method_server("good")
    a = run_benchmark(bench, RemoteVlaPolicy(endpoint=a_url, ckpt="m.pt"), task_ids=[0])
    b = run_benchmark(bench, RemoteVlaPolicy(endpoint=b_url, ckpt="m.pt"), task_ids=[1, 2])
    assert a.meta["spec"]["policy_options"] == {"ckpt": "m.pt"}
    assert a.meta["policy_location"] == {"endpoint": a_url}
    assert run_spec(bench, RemoteVlaPolicy(endpoint="http://elsewhere:1", ckpt="m.pt")) == \
        run_spec(bench, RemoteVlaPolicy(ckpt="m.pt"))
    merged = SuiteResult.merge([a, b])  # one model behind two servers is one run
    assert merged.num_episodes == 3 and merged.success_rate == 1.0
    assert merged.meta["policy_locations"] == [{"endpoint": a_url}, {"endpoint": b_url}]
    assert "policy_location" not in merged.meta
    c = run_benchmark(bench, RemoteVlaPolicy(endpoint=b_url, ckpt="other.pt"), task_ids=[1])
    with pytest.raises(ValueError, match="policy_options"):
        SuiteResult.merge([a, c])  # a different model still is not


def test_cli_passes_endpoint_to_the_policy(method_server, tmp_path, capsys):
    from hibench import register_policy
    from hibench.cli import main
    from hibench.registry import _POLICIES

    if "remote_vla_test" not in _POLICIES.names():
        register_policy("remote_vla_test")(RemoteVlaPolicy)
    endpoint = method_server("good")
    out = tmp_path / "w0.json"
    assert main(["run", "reach", "--policy", "remote_vla_test", "-p", f"endpoint={endpoint}",
                 "-p", "ckpt=m.pt", "-o", "trials=1", "--tasks", "0", "--out", str(out)]) == 0
    meta = json.loads(out.read_text())["meta"]
    assert meta["spec"]["policy_options"] == {"ckpt": "m.pt"}
    assert meta["policy_location"] == {"endpoint": endpoint}
    assert "success=True" in capsys.readouterr().out
