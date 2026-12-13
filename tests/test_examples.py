"""Every file in ``examples/`` loads and runs on ``reach`` (TEAM-CONVENTIONS: CI runs each example once)."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from typing import ClassVar

import pytest

from hibench import Policy, SuiteResult, make_benchmark, run_benchmark, run_meta
from hibench.registry import make_policy

ROOT = Path(__file__).resolve().parents[1]
EXAMPLES = ROOT / "examples"


def test_every_example_is_listed_in_the_readme():
    readme = (EXAMPLES / "README.md").read_text()
    files = sorted(p.name for p in EXAMPLES.iterdir() if p.name != "README.md" and p.is_file())
    assert files, "examples/ is empty"
    for name in files:
        assert f"`{name}`" in readme, f"{name} has no line in examples/README.md"


def test_my_policy_solves_reach_zero():
    policy = make_policy(f"{EXAMPLES / 'my_policy.py'}:MyPolicy")
    assert isinstance(policy, Policy) and policy.name == "my_policy"
    result = run_benchmark(make_benchmark("reach"), policy, task_ids=[0, 1], trials=2)
    rates = [t.success_rate for t in result.tasks]
    assert rates == [1.0, 0.0]


class _FakeServer(BaseHTTPRequestHandler):
    calls: ClassVar[list[str]] = []

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}")
        type(self).calls.append(self.path)
        reply = {"joint_target": [0.0] * len(body["joint_pos"])} if self.path == "/act" else {}
        data = json.dumps(reply).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def log_message(self, *args):
        pass


@pytest.fixture
def fake_server():
    _FakeServer.calls = []
    server = HTTPServer(("127.0.0.1", 0), _FakeServer)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_address[1]}"
    finally:
        server.shutdown()
        server.server_close()


def test_remote_policy_template_against_a_fake_server(fake_server):
    policy = make_policy(f"{EXAMPLES / 'hibench_policy.py'}:RemotePolicy",
                         endpoint=fake_server, model="fake", timeout="5")
    bench = make_benchmark("reach")
    meta = run_meta(bench, policy, task_ids=[0], trials=1)
    assert meta["spec"]["policy"] == "remote_example"
    assert meta["spec"]["policy_options"] == {"model": "fake"}
    assert meta["policy_location"] == {"endpoint": fake_server, "timeout": "5"}

    result = run_benchmark(bench, policy, task_ids=[0], trials=1)
    assert result.tasks[0].success_rate == 1.0
    assert _FakeServer.calls[0] == "/reset" and set(_FakeServer.calls[1:]) == {"/act"}


def test_remote_policy_template_needs_an_endpoint():
    policy = make_policy(f"{EXAMPLES / 'hibench_policy.py'}:RemotePolicy", model="fake")
    with pytest.raises(ValueError, match="endpoint"):
        policy.setup()


@pytest.mark.skipif(shutil.which("bash") is None, reason="needs bash")
def test_split_and_merge_script(tmp_path):
    env = dict(os.environ, OUT_DIR=str(tmp_path), HIBENCH=f"{sys.executable} -m hibench.cli",
               PYTHONPATH=os.pathsep.join(filter(None, [str(ROOT / "src"), os.environ.get("PYTHONPATH")])))
    proc = subprocess.run(["bash", str(EXAMPLES / "split_and_merge.sh")], cwd=ROOT, env=env,
                          check=False, capture_output=True, text=True, timeout=120)
    assert proc.returncode == 0, proc.stderr
    merged = SuiteResult.from_dict(json.loads((tmp_path / "summary.json").read_text()))
    assert [t.task_id for t in merged.tasks] == [0, 1, 2]
    assert not list(EXAMPLES.glob("*.json*")), "the script wrote output into examples/"
