"""CPU integration of the Rigd listeners, local operator, and hardware collector."""

import json
import selectors
import stat
import subprocess
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from http.client import HTTPConnection
from pathlib import Path

import pytest

from mrrobo.harbor.agentic_tasks import generate
from mrrobo.rigd.__main__ import collect, main, request
from mrrobo.rigd.bus import claim
from mrrobo.rigd.client import control_path, local_request
from mrrobo.rigd.direct_judge import Judge
from mrrobo.rigd.endpoints import StatusServer, serving
from mrrobo.rigd.server import Server

TOKEN = "unit-test-token"
CONTROL = (
    ("POST", "/end"),
    ("GET", "/result"),
    ("GET", "/log"),
    ("GET", "/safety"),
    ("POST", "/judge"),
    ("POST", "/reset"),
    ("POST", "/estop"),
    ("POST", "/park"),
    ("POST", "/hold"),
    ("POST", "/cancel"),
    ("POST", "/release"),
)


@pytest.fixture
def sockets(monkeypatch):
    # Keep Linux sockaddr_un names short, even with a long pytest temp directory.
    with tempfile.TemporaryDirectory(dir="/tmp") as directory:
        root = Path(directory)
        monkeypatch.setenv("RIG_CONTROL_DIR", str(root / "operator"))
        monkeypatch.setenv("RIG_COLLECT_DIR", str(root / "collector"))
        monkeypatch.setenv("RIG_ADMIN_TOKEN", TOKEN)
        monkeypatch.setenv("RIG_TASK", "lift-tube")
        yield root / "collector/collect.sock"


def public(http, method, path, data=None):
    client = HTTPConnection(*http.server_address, timeout=3)
    try:
        client.request(method, path, body=data, headers={"Authorization": f"Bearer {TOKEN}"})
        with client.getresponse() as response:
            return response.status, response.read()
    finally:
        client.close()


def test_public_listener_only_observes_status(tmp_path, sockets):
    http = StatusServer(("127.0.0.1", 0))
    http.publish(True)
    owner = Judge(tmp_path)
    with serving(http, owner):
        assert not sockets.exists()  # No collector socket on simulated rigs.
        assert not hasattr(http, "owner")
        assert public(http, "GET", "/health")[0] == 200
        assert public(http, "GET", "/safety")[0] == 403
        for method, path in CONTROL:
            assert public(http, method, path)[0] == 403
        assert public(http, "POST", "/health")[0] == 403
        assert public(http, "GET", "/health", b"{}")[0] == 400
        assert not owner.ended
        assert owner.result is None
        assert stat.S_IMODE(control_path().stat().st_mode) == 0o600
        for method, path in CONTROL:
            with pytest.raises(PermissionError):
                local_request(control_path(), method, path, token="wrong")
        assert not owner.ended
    assert not control_path().exists()


def test_never_reuse_a_rigd_handoff_or_camera_volume(tmp_path):
    claim(tmp_path)
    with pytest.raises(ValueError, match="empty Rigd volume"):
        claim(tmp_path)
    other = tmp_path / "other"
    other.mkdir()
    (other / "top.jpg").touch()
    with pytest.raises(ValueError, match="empty Rigd volume"):
        claim(other)


def run_verifier(task, export, out):
    test = (task / "tests/test.sh").read_text()
    test = test.replace("/rig-export", str(export)).replace("/logs/verifier", str(out))
    subprocess.run(["sh"], input=test, check=True, text=True, timeout=5)
    return json.loads((out / "reward.json").read_text())


@pytest.mark.parametrize(("record", "field", "bad"), [
    ("result", "backend", "sim"), ("result", "episode", ""), ("result", "seed", True),
    ("result", "reward", True), ("result", "reward", "1"), ("result", "reward", 2),
    ("result", "task", "lift"), ("result", "seconds", -1), ("start", "kind", "motion"),
    ("start", "episode", "different-trial"), ("start", "seed", 4), ("start", "task", "lift"),
    ("end", "kind", "running"), ("end", "seconds", 13),
])
def test_inconsistent_private_evidence_has_no_reward(tmp_path, record, field, bad):
    task = tmp_path / "task"
    generate(task, "rig-fake", cpu_only=True)
    identity = {"episode": "trial", "backend": "fake", "seed": 1, "task": "touch"}
    evidence = {
        "start": dict(identity, kind="start"),
        "end": {"kind": "end", "seconds": 12},
        "result": dict(identity, reward=1, seconds=12),
    }
    evidence[record][field] = bad
    (tmp_path / "episode.jsonl").write_text("\n".join(json.dumps(evidence[k]) for k in ("start", "end")))
    (tmp_path / "result.json").write_text(json.dumps(evidence["result"]))
    with pytest.raises(subprocess.CalledProcessError):
        run_verifier(task, tmp_path, tmp_path)
    assert not (tmp_path / "reward.json").exists()


def test_hardware_collector_has_no_judging_authority(tmp_path, sockets):
    task = tmp_path / "task"
    export = tmp_path / "export"
    generate(task, "rig-direct")
    judge = Judge(tmp_path)
    with serving(StatusServer(("127.0.0.1", 0)), judge, hardware=True):
        for method, path in CONTROL:
            if path not in ("/end", "/result"):
                with pytest.raises(PermissionError):
                    local_request(sockets, method, path, token=TOKEN)
        assert local_request(sockets, "GET", "/result")[0] == 202
        assert local_request(sockets, "POST", "/end")[0] == 200
        assert judge.ended and judge.result is None
        assert request("judge", {"success": True})[0] == 200
        script = (task / "environment/rig/collect.py").read_text()
        script = script.replace("/run/rigd/collect.sock", str(sockets)).replace("/rig-export", str(export))
        subprocess.run(["python3", "-I", "-S", "-"], input=script, check=True, text=True, timeout=5)
        assert run_verifier(task, export, tmp_path) == {"reward": 1}
        assert not (export / "episode.jsonl").exists()
    assert not sockets.exists()


class NoDevices:
    def __init__(self):
        self.poll = selectors.DefaultSelector()

    def close(self):
        self.poll.close()


def test_fake_owner_private_collection_and_reset(tmp_path, sockets):
    task = tmp_path / "task"
    generate(task, "rig-fake", cpu_only=True)
    server = Server("127.0.0.1", 0, TOKEN.encode(), buses=NoDevices(), root=tmp_path)
    with ThreadPoolExecutor(max_workers=1) as worker:
        future = worker.submit(server.run)
        try:
            deadline = time.monotonic() + 5
            while not control_path().exists():
                if future.done():
                    future.result()
                assert time.monotonic() < deadline
                time.sleep(0.01)
            assert not sockets.exists()
            assert json.loads(request("safety")[1])["phase"] == "running"
            assert request("result")[0] == 202
            assert public(server.http, "POST", "/end")[0] == 403
            assert request("result")[0] == 202
            collect(tmp_path / "export")
            assert run_verifier(task, tmp_path / "export", tmp_path) == {"reward": 0}
            for path in ("/result", "/log"):
                assert public(server.http, "GET", path)[0] == 403
            main(["reset", "--seed", "8"])
            assert server.episode.seed == 8 and request("result")[0] == 202
        finally:
            server.shutdown = True
            future.result(timeout=10)


def test_private_socket_fails_closed(tmp_path, sockets, monkeypatch):
    operator = control_path().parent
    operator.mkdir(mode=0o755)
    operator.chmod(0o755)
    with pytest.raises(PermissionError), serving(StatusServer(("127.0.0.1", 0)), Judge(tmp_path)):
        pytest.fail("accepted world-readable operator directory")
    operator.chmod(0o700)
    control_path().write_text("keep")
    with pytest.raises(OSError), serving(StatusServer(("127.0.0.1", 0)), Judge(tmp_path)):
        pytest.fail("replaced an existing file")
    assert control_path().read_text() == "keep"
    control_path().unlink()
    monkeypatch.setenv("RIG_COLLECT_DIR", str(operator))
    with (
        pytest.raises(PermissionError),
        serving(StatusServer(("127.0.0.1", 0)), Judge(tmp_path), hardware=True),
    ):
        pytest.fail("accepted shared operator and collector directory")
    assert not control_path().exists()


def test_operator_cli_refuses_a_remote_endpoint(sockets):
    with pytest.raises(SystemExit):
        main(["judge", "--success", "yes", "--url", "http://127.0.0.1:7400"])
    with pytest.raises(ValueError):
        request("end", url="http://127.0.0.1:7400")
