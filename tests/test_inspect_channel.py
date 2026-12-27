"""Protocol tests with actual Unix sockets and an in-process trusted worker."""

import json
import socket
import threading
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from pathlib import Path
from tempfile import TemporaryDirectory

import httpx
import pytest

from mrrobo.embodiments.scene_spec import SceneSpec
from mrrobo.harbor import inspect_channel as channel
from mrrobo.harbor import oracle_episode

URL = "http://policy/v1/chat/completions"


@pytest.fixture
def socket_path():
    # AF_UNIX pathname lengths are bounded independently of pytest's base path.
    with TemporaryDirectory(dir="/tmp") as directory:
        yield Path(directory) / "agent.sock"


def _ready(monkeypatch):
    ready = threading.Event()
    original = channel.AgentChannel.receive

    def receive(self):
        self.listener.settimeout(5)
        ready.set()
        return original(self)

    monkeypatch.setattr(channel.AgentChannel, "receive", receive)
    return ready


def test_turn_returns_body_only(monkeypatch, socket_path):
    path = socket_path
    ready = _ready(monkeypatch)
    body = {"model": "mrrobo", "messages": [{"role": "user", "content": "line\n2"}]}
    answer = {"choices": [{"message": {"content": "hold"}}]}

    def worker():
        with channel.session(path) as transport:
            request = httpx.Request("POST", URL, headers={"authorization": "secret"}, json=body)
            return transport.handle_request(request).json()

    with ThreadPoolExecutor(1) as executor:
        result = executor.submit(worker)
        assert ready.wait(2)
        prompt = channel.turn(b"null", path)
        assert json.loads(prompt) == body
        assert b"secret" not in prompt
        assert channel.turn(json.dumps(answer).encode(), path) == b"null\n"
        assert result.result(timeout=2) == answer
    assert not path.exists()
    with pytest.raises(ValueError, match="empty policy"), channel.session(path):
        pytest.fail("reused a completed trial volume")


def test_no_agent_supplied_settings(monkeypatch, socket_path):
    path = socket_path
    ready = _ready(monkeypatch)

    def worker():
        with channel.session(path):
            pytest.fail("settings must never be accepted")

    with ThreadPoolExecutor(1) as executor:
        result = executor.submit(worker)
        assert ready.wait(2)
        with pytest.raises(RuntimeError, match="closed"):
            channel.turn(b'{"seed":0,"agent":{"teacher":true}}', path)
        with pytest.raises(ValueError, match="start"):
            result.result(timeout=2)
    assert not path.exists()


@pytest.mark.parametrize("bad", [b"", b"null", b" " * channel.MAX_REPLY + b"\n"])
def test_invalid_frames(bad):
    sender, receiver = socket.socketpair()
    with sender, receiver:
        if bad:
            sender.sendall(bad)
        sender.shutdown(socket.SHUT_WR)
        with pytest.raises(ValueError, match="bounded"):
            channel._read_reply(receiver)


@pytest.mark.parametrize("bad", [b"null\n", b"null\nnull", b" " * channel.MAX_REPLY])
def test_client_checks_framing_before_connect(bad, tmp_path):
    with pytest.raises(ValueError, match="bounded"):
        channel.turn(bad, tmp_path / "agent.sock")


@pytest.mark.parametrize(
    ("method", "url"),
    [("GET", URL), ("POST", URL + "?extra"), ("POST", "http://other/v1/chat/completions"),
     ("POST", "http://policy/jobs/next")],
)
def test_only_chat_requests_are_public(method, url):
    with socket.socket(socket.AF_UNIX) as listener, pytest.raises(ValueError, match="unexpected model request"):
        channel.AgentChannel(listener).handle_request(httpx.Request(method, url))


@pytest.mark.parametrize("binding", ["franka", "rebot"])
def test_reference_mode_keeps_correct_embodiment_private(binding, tmp_path, monkeypatch):
    scene = SceneSpec.load(Path(__file__).parents[1] / "harbor/droid/banana_in_bowl")
    monkeypatch.setattr(SceneSpec, "load", lambda _: scene)
    monkeypatch.setattr(channel, "EXPORT", tmp_path / "export")
    monkeypatch.setattr(channel, "SETTINGS", tmp_path / "settings")
    monkeypatch.setattr(channel, "session", lambda _: nullcontext())
    monkeypatch.setenv("MRROBO_ORACLE", "1")
    monkeypatch.setenv("MRROBO_EMBODIMENT", binding)
    monkeypatch.setenv("MRROBO_SEED", "13")
    calls = []

    def reference(args, *, close=True):
        assert not close
        calls.append(args)

    monkeypatch.setattr(oracle_episode, "main", reference)
    channel.serve()
    [args] = calls
    assert args[:2] == ["--seed", "13"]
    assert ("--rebot" in args) == (binding == "rebot")
    assert str(channel.EXPORT) in args
