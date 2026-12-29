"""Exercise the real quit protocol with a private socket and synthetic CAN."""

import os
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from mrrobo.harbor import console
from mrrobo.rigd.client import local_request
from mrrobo.rigd.protocol import STOP, Feedback
from mrrobo.rigd.server import Server


@pytest.mark.parametrize(
    "disconnect,missing", [(False, False), (True, False), (False, True)]
)
def test_private_quit(tmp_path, monkeypatch, disconnect, missing):
    root = tmp_path / "control"
    address = root / "control.sock"
    monkeypatch.setenv("RIG_CONTROL_DIR", str(root))
    monkeypatch.delenv("RIG_COLLECT_DIR", raising=False)
    buses = Mock()
    owner = Server("127.0.0.1", 0, b"test", backend="real", buses=buses, root=tmp_path)
    ep = owner.episode
    ep.guard.phase = "holding"
    ep.ever_enabled = True
    sent = []
    replies = []

    def send(real, bus, frame):
        if frame.kind == STOP:
            sent.append((bus, frame.dest))
            if not missing or (bus, frame.dest) != (1, 7):
                replies.append((bus, Feedback(0, mode=0).encode(frame.dest, 253)))

    def poll(delay):
        while replies:
            bus, frame = replies.pop()
            ep.receive(True, bus, frame.pack(), time.monotonic() - ep.start)
        time.sleep(delay)
        return []

    buses.send.side_effect = send
    buses.poll.select.side_effect = poll
    if disconnect:
        owner.operator_alive = lambda: False
    with ThreadPoolExecutor(1) as executor:
        done = executor.submit(owner.run)
        try:
            deadline = time.monotonic() + 4
            while not address.exists() or (disconnect and not owner.recovery_file):
                assert time.monotonic() < deadline
                time.sleep(0.01)
            token = "test"
            if disconnect:
                assert ep.guard.phase == "holding" and not sent
                token = (root / "recover").read_text()
                assert token != "test"
                assert (root / "recover").stat().st_mode & 0o077 == 0
            assert (
                local_request(
                    address, "POST", "/estop", {"quit": True}, token, timeout=2
                )[0]
                == 200
            )
            done.result(timeout=6)
            assert sorted(sent) == [(b, i) for b in range(2) for i in range(1, 8)]
            assert ep.ended and not ep.result
            assert not address.exists() and not (root / "recover").exists()
            assert (root / "disabled").exists() is not missing
            if missing:
                with pytest.raises(SystemExit, match="unconfirmed"):
                    console.check_quit(address)
            else:
                console.check_quit(address)
            buses.close.assert_called_once()
        finally:
            if not done.done():
                owner.quit_deadline = 0
                owner.shutdown = True


def test_active_quit_is_one_chord(monkeypatch):
    screen = Mock()
    screen.getmaxyx.return_value = (24, 100)
    for name in ("raw", "set_escdelay", "has_colors"):
        monkeypatch.setattr(console.curses, name, lambda *a: False)
    monkeypatch.setattr(console, "recover_controller", lambda _: False)
    monkeypatch.setattr(console.backends, "mode_of", lambda _: "rig-real")
    monkeypatch.setattr(console.backends, "missing", lambda *_: "")
    monkeypatch.setattr(console, "authorize_rigd", Mock())
    monkeypatch.setattr(console, "ensure_camera_pool", Mock())
    monkeypatch.setattr(
        console, "review_inputs", lambda *a: ("preview", [("name", "task")])
    )
    monkeypatch.setattr(console, "confirm_attendance", lambda *a: True)
    trial = SimpleNamespace(
        status={"phase": "holding"},
        stop=threading.Event(),
        refresh=Mock(),
        close=Mock(),
        notice="",
        graded=False,
        feed=[],
        socket="socket",
        dispatch=Mock(),
    )
    trial.close.side_effect = lambda **kw: trial.stop.set()
    monkeypatch.setattr(console, "Trial", lambda *a: trial)
    screen.get_wch.side_effect = iter("q\rQq\x1b\x0b\x11\x1b\x0b\x11")
    screen.getch.side_effect = iter(b"[200~[201~")
    console.run(screen, "task", [], ["-m", "mock"])
    trial.dispatch.assert_called_once_with("disable")
    assert screen.get_wch.call_count == 10
    assert trial.close.call_args_list[0].kwargs == {"deliberate": True}


def test_kill_only_owned_simulation_group():
    with subprocess.Popen(
        [sys.executable, "-c", "import time;time.sleep(20)"], start_new_session=True
    ) as p:
        try:
            assert os.getpgid(p.pid) != os.getpgrp()
            console.stop_group(p)
            assert p.poll() is not None
        finally:
            p.kill()


def test_bridge_cancels_only_its_clients():
    from mrrobo.harbor.account_models import Clients

    clients = Clients()
    with clients.launch([sys.executable, "-c", "import time; time.sleep(20)"]) as proc:
        try:
            clients.close()
            assert proc.wait(timeout=3) < 0
        finally:
            proc.kill()
    with pytest.raises(OSError, match="ended"), clients.launch(["unused"]):
        pytest.fail("new command after shutdown")


def test_explicit_quit_reaps_stalled_launcher_without_claiming_disable(
    tmp_path, monkeypatch
):
    trial = object.__new__(console.Trial)
    trial.stop = threading.Event()
    trial.bridge = None
    trial.socket = tmp_path / "control.sock"
    trial.token = "test"
    trial.process = Mock()
    trial.process.poll.return_value = None
    trial.process.wait.side_effect = subprocess.TimeoutExpired("launcher", 8)
    request = Mock(return_value=(200, b"{}"))
    stop = Mock()
    monkeypatch.setattr(console, "local_request", request)
    monkeypatch.setattr(console, "stop_group", stop)
    with pytest.raises(SystemExit, match="unconfirmed"):
        trial.close(deliberate=True)
    request.assert_called_once_with(
        trial.socket, "POST", "/estop", {"quit": True}, "test", timeout=1
    )
    stop.assert_called_once_with(trial.process, graceful=False)


def test_disconnect_does_not_force_disable():
    trial = object.__new__(console.Trial)
    trial.stop = threading.Event()
    trial.socket = "active"
    trial.bridge = Mock()
    trial.process = Mock()
    trial.close()
    assert not trial.process.mock_calls
    trial.bridge.close.assert_called_once()


def test_quit_after_grade_waits_for_collector(tmp_path, monkeypatch):
    trial = object.__new__(console.Trial)
    trial.stop = threading.Event()
    trial.socket = tmp_path / "control.sock"
    trial.process = Mock()
    trial.graded = True
    trial.refresh = Mock()
    request = Mock()
    monkeypatch.setattr(console, "local_request", request)
    trial.close(deliberate=True)
    trial.process.wait.assert_called_once()
    trial.refresh.assert_called_once()
    request.assert_not_called()
