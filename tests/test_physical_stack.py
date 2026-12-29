"""Docker smoke test uses a synthetic state endpoint and static images only."""

import json
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

import pytest
from PIL import Image

from mrrobo.harbor.physical_stack import compose, stack, turn
from mrrobo.harbor.physical_tasks import inspect_scene
from mrrobo.rebot.physical import STATE, TARGET
from mrrobo.rigd.geometry import BenchLayout


def test_render_physical_stack(tmp_path, monkeypatch):
    import shutil

    if not shutil.which("docker"):
        pytest.skip("Docker Compose required")
    monkeypatch.setenv("RIG_ADMIN_TOKEN", "host-only")
    monkeypatch.setenv("MRROBO_BASE_URL", "http://host-only")
    result = compose(
        tmp_path, "config", "--format", "json", capture_output=True, check=True
    )
    assert b"host-only" not in result.stdout
    services = json.loads(result.stdout)["services"]
    assert set(services) == {"main", "inspect"}
    for service in services.values():
        assert service["user"] == f"{os.getuid()}:{os.getgid()}"
        assert service["network_mode"] == "none"
        assert service["cap_drop"] == ["ALL"]
        assert not service.get("devices") and not service.get("privileged")
        assert service["security_opt"] == ["no-new-privileges:true"]
    (policy,) = services["main"]["volumes"]
    assert (
        policy["type"] == "volume"
        and policy["source"] == "policy"
        and policy["read_only"]
    )
    assert policy["target"] == "/policy"
    sockets, bench = services["inspect"]["volumes"]
    assert sockets["source"] == "policy" and sockets["target"] == "/policy"
    assert bench["read_only"] and bench["source"] == str(tmp_path / "bench")
    assert bench["target"] == "/bench"


@pytest.mark.skipif(
    os.getenv("MRROBO_PHYSICAL_SMOKE") != "1",
    reason="explicit Docker integration check",
)
def test_container_turn_without_hardware():
    from mrrobo.harbor.agentic_tasks import generate

    with TemporaryDirectory() as directory:
        root = Path(directory)
        task = root / "place-bottle"
        generate(task, "rig-real", "place-bottle", instruction="Move the bottle.")
        scene = inspect_scene(task)
        with stack(root, scene, BenchLayout()) as listener:
            listener.settimeout(18)
            with ThreadPoolExecutor(1) as pool:
                first = pool.submit(turn, root, b"null")
                conn, _ = listener.accept()
                with conn:
                    conn.settimeout(10)
                    assert TARGET.unpack(conn.recv(TARGET.size + 1))[0] == 0
                    frames = root / "bench" / "frames"
                    frames.mkdir()
                    for name in ["left", "right", "top"]:
                        Image.new("RGB", (300, 300), "green").save(
                            frames / (name + ".jpg")
                        )
                    conn.sendall(STATE.pack(*([0.0] * 14)))
                    body = first.result(timeout=15)
                    assert scene.instruction in json.dumps(body)
                    assert json.dumps(body).count("data:image/") == 3
                    tool = {"name": "done", "arguments": "{}"}
                    msg = {
                        "role": "assistant",
                        "content": None,
                        "tool_calls": [
                            {"id": "call1", "type": "function", "function": tool}
                        ],
                    }
                    reply = {
                        "choices": [{"message": msg, "finish_reason": "tool_calls"}]
                    }
                    assert turn(root, json.dumps(reply).encode()) is None


def test_inspect_protocol_without_devices(tmp_path):
    import socket
    import subprocess
    import sys
    import time
    from dataclasses import asdict

    from mrrobo.harbor.agentic_tasks import generate
    from mrrobo.harbor.physical_stack import TURN
    from mrrobo.rebot.physical import serve

    with (
        TemporaryDirectory() as directory,
        ThreadPoolExecutor(2) as pool,
        socket.socket(socket.AF_UNIX, socket.SOCK_SEQPACKET) as listener,
    ):
        root = Path(directory)
        generate(
            tmp_path / "task",
            "rig-real",
            "place-bottle",
            instruction="Move the bottle.",
        )
        scene = inspect_scene(tmp_path / "task")
        (root / "scene.json").write_text(scene.to_json())
        (root / "layout.json").write_text(json.dumps(asdict(BenchLayout())))
        (root / "policy").mkdir()
        path = root / "policy" / "agent.sock"
        listener.bind(str(root / "arm.sock"))
        listener.listen()
        listener.settimeout(5)
        worker = pool.submit(serve, root, path, str(root / "logs"))
        for _ in range(100):
            if path.exists() or worker.done():
                break
            time.sleep(0.02)

        def policy_turn(reply, endpoint):
            # Exercise the exact stdin/stdout client shipped to the offline main.
            return subprocess.run(
                [
                    sys.executable,
                    "-I",
                    "-S",
                    "-c",
                    TURN.replace("/policy/agent.sock", str(endpoint)),
                ],
                input=reply + b"\n",
                capture_output=True,
                timeout=8,
                check=True,
            ).stdout

        first = pool.submit(policy_turn, b"null", path)
        conn, _ = listener.accept()
        with conn:
            conn.settimeout(5)
            assert TARGET.unpack(conn.recv(TARGET.size + 1))[0] == 0
            (root / "frames").mkdir()
            for name in ("top", "left", "right"):
                Image.new("RGB", (300, 300), "green").save(
                    root / "frames" / (name + ".jpg")
                )
            conn.sendall(STATE.pack(*([0.0] * 14)))
            body = first.result(timeout=5)
            assert body.count(b"data:image/") == 3
            msg = {
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {
                        "id": "call1",
                        "type": "function",
                        "function": {"name": "done", "arguments": "{}"},
                    }
                ],
            }
            reply = {"choices": [{"message": msg, "finish_reason": "tool_calls"}]}
            assert json.loads(policy_turn(json.dumps(reply).encode(), path)) is None
            worker.result(timeout=5)


def test_cancel_build_never_connects_hardware(tmp_path, monkeypatch):
    from unittest.mock import MagicMock, Mock

    from mrrobo.harbor import physical_stack
    from mrrobo.harbor.agentic_tasks import generate

    task = tmp_path / "place-bottle"
    generate(task, "rig-real", "place-bottle", instruction="Move the bottle.")
    build = MagicMock()
    build.__enter__.return_value = build
    build.poll.return_value = None
    monkeypatch.setattr(physical_stack.subprocess, "Popen", Mock(return_value=build))
    teardown = Mock()
    monkeypatch.setattr(physical_stack, "compose", teardown)
    with (
        TemporaryDirectory() as tmp,
        pytest.raises(RuntimeError, match="cancelled"),
        stack(Path(tmp), inspect_scene(task), BenchLayout(), lambda: True),
    ):
        pytest.fail("No hardware access after cancellation")
    build.terminate.assert_called_once()
    assert teardown.call_args.args[1] == "down"
    assert "--volumes" in teardown.call_args.args


def test_host_relay_only_forwards_chat(tmp_path, monkeypatch):
    from unittest.mock import Mock

    import httpx

    from mrrobo.harbor import physical_stack

    request = {"messages": [{"role": "user", "content": "Look at the frame"}]}
    reply = {"choices": [{"message": {"role": "assistant", "content": "Looking"}}]}
    turns = Mock(side_effect=[request, None])
    monkeypatch.setattr(physical_stack, "turn", turns)
    monkeypatch.setenv("MRROBO_BASE_URL", "http://127.0.0.1:8800/private/v1")
    monkeypatch.setenv("RIG_ADMIN_TOKEN", "private-admin")

    def respond(req):
        assert str(req.url) == "http://127.0.0.1:8800/private/v1/chat/completions"
        assert json.loads(req.content) == request
        return httpx.Response(200, json=reply)

    client = httpx.Client(transport=httpx.MockTransport(respond))
    monkeypatch.setattr(physical_stack.httpx, "Client", Mock(return_value=client))
    physical_stack.relay(tmp_path)
    assert json.loads(turns.call_args.args[1]) == reply
    assert "Looking" in (tmp_path / "operator.json").read_text()
