import json
import socket
from unittest.mock import Mock

import httpx
import numpy as np
import pytest
from PIL import Image

ir = pytest.importorskip("inspect_robots")
pytest.importorskip("inspect_robots_agent")

from mrrobo.harbor import backends, console, physical_prompt
from mrrobo.harbor.inspect_real import InspectServer
from mrrobo.harbor.physical_tasks import PROMPTS, initialize, inspect_scene
from mrrobo.rebot.physical import (
    STATE,
    TARGET,
    OperatorGrade,
    PhysicalReBot,
    motor_pose,
)
from mrrobo.rigd.geometry import BenchLayout, Layout
from mrrobo.rigd.limits import simulation_pose
from mrrobo.rigd.protocol import ENABLE, MIT, Feedback
from mrrobo.train.worker import make_agent

TASK = backends.INSPECT_ROOT / "banana_in_bowl"


@pytest.fixture
def physical(tmp_path, monkeypatch):
    monkeypatch.setattr(console, "TASK_ROOT", tmp_path)
    return initialize(tmp_path / "physical")


def test_select_real(monkeypatch, physical):
    assert backends.mode_of(TASK) == "inspect-robots"
    choices = dict(console.task_choices(TASK, "inspect-real"))
    assert {p.name for p in choices} == set(PROMPTS)
    assert choices == dict(console.task_choices(TASK, "rig-real"))
    with pytest.raises(ValueError, match="physical"):
        console.preview(TASK, [], "inspect-real")
    assert "Physical" in console.preview(physical, [], "inspect-real")[0]
    assert backends.launch_args("inspect-real", ["-m", "unused"]) == []
    monkeypatch.delenv("RIG_OPERATOR_PRESENT", raising=False)
    monkeypatch.setattr(backends.shutil, "which", lambda _: "/usr/bin/docker")
    assert not backends.missing("inspect-real", [])
    from mrrobo.harbor.inspect_real import preflight

    with pytest.raises(ValueError, match="RIG_OPERATOR_PRESENT"):
        preflight()


def test_real_inspect_episode(tmp_path, physical):
    # Run the real Inspect library with synthetic cameras and a local mock model.
    (tmp_path / "frames").mkdir()
    for view in ("top", "left", "right"):
        Image.new("RGB", (1280, 720), "green").save(tmp_path / "frames" / f"{view}.jpg")
    channel = Mock()
    channel.recv.return_value = STATE.pack(*(Layout().rest * 2))
    robot = PhysicalReBot(inspect_scene(physical), Layout(), channel, tmp_path)
    assert not robot.info.is_simulated
    requests = []

    def reply(req):
        body = json.loads(req.content)
        requests.append(body)
        tool = {"name": "done", "arguments": "{}"}
        message = {
            "role": "assistant",
            "content": None,
            "tool_calls": [{"id": "call1", "type": "function", "function": tool}],
        }
        return httpx.Response(
            200, json={"choices": [{"message": message, "finish_reason": "tool_calls"}]}
        )

    policy = make_agent(
        "http://local", "test", {}, transport=httpx.MockTransport(reply)
    )
    scene = ir.Scene(id="test", instruction="Test")
    ir.eval(
        ir.Task("test", [scene], scorer=OperatorGrade(), max_steps=3),
        policy,
        robot,
        log_dir=str(tmp_path / "logs"),
        fail_on_error=True,
    )
    assert len(requests) == 1
    assert "data:image/" in json.dumps(requests[0])
    assert TARGET.unpack(channel.sendall.call_args.args[0])[0] == 0


def test_physical_step(tmp_path, physical):
    channel = Mock()
    layout = Layout()
    channel.recv.return_value = STATE.pack(*(layout.rest * 2))
    robot = PhysicalReBot(inspect_scene(physical), layout, channel, tmp_path)
    obs = robot.reset(ir.Scene(id="test", instruction="Test"))
    np.testing.assert_allclose(motor_pose(simulation_pose(layout.rest)), layout.rest)
    x = obs.state["eef_state"].copy()
    x[4] = 0.8
    robot.step(ir.Action(x))
    assert TARGET.unpack(channel.sendall.call_args.args[0])[0] == 0
    x[:5] = [0.32, 0.3, 0.18, -1.5, 0]
    robot.step(ir.Action(x))
    mask, *values = TARGET.unpack(channel.sendall.call_args.args[0])
    assert mask == 1 and values[6] > 4
    assert values[7:] == list(layout.rest)
    with pytest.raises(ValueError):
        robot.step(ir.Action(np.full(10, np.nan)))
    assert channel.sendall.call_count == 3
    with pytest.raises(RuntimeError):
        robot.reset(ir.Scene(id="test", instruction="Test"))


@pytest.mark.parametrize("stop", ["operator", "disconnect", "worker_exit", "invalid"])
def test_guarded_control(tmp_path, stop):
    buses = Mock()
    server = InspectServer(
        "127.0.0.1",
        0,
        b"token",
        buses=buses,
        root=tmp_path,
        backend="real",
        motion_limits=True,
    )
    ep = server.episode
    ep.cameras.ready.update(["top", "left", "right"])
    for m in ep.guard.motors.values():
        m.mit_confirmed = m.last_feedback = 0
    server.channel, peer = socket.socketpair(type=socket.SOCK_SEQPACKET)
    server.channel.setblocking(False)
    peer.settimeout(1)
    try:
        peer.send(TARGET.pack(0, *([0] * 14)))
        server.control(ep, 0)
        values = STATE.unpack(peer.recv(200))
        assert values == Layout().rest * 2
        buses.send.assert_not_called()
        peer.send(TARGET.pack(1, 0.2, *values[1:]))
        server.control(ep, 0.02)
        assert buses.send.call_count == 7
        # Wait for the entire arm to acknowledge ENABLE before sending MIT.
        for i, position in enumerate(values[:6], 1):
            ep.guard.observe((0, i), Feedback(position, mode=2), 0.025)
        server.control(ep, 0.025)
        assert buses.send.call_count == 7
        ep.guard.observe((0, 7), Feedback(values[6], mode=2), 0.029)
        server.control(ep, 0.03)
        frames = [c.args for c in buses.send.call_args_list]
        assert all(real and b == 0 for real, b, f in frames)
        assert [f.kind for _, _, f in frames] == [ENABLE] * 7 + [MIT] * 7
        assert server.goals[0, 0] == pytest.approx(0.05)
        server.control(ep, 0.04)
        assert server.goals[0, 0] == pytest.approx(0.05)
        with pytest.raises(TimeoutError):
            server.control(ep, 0.15)
        buses.reset_mock()
        server.worker = Mock()
        server.worker.poll.return_value = None
        if stop == "operator":
            ep.guard.operator_hold(0.05)
        elif stop == "worker_exit":
            server.worker.poll.return_value = 1
        elif stop == "disconnect":
            peer.close()
        else:
            peer.send(TARGET.pack(3, *values[:-1], np.nan))
        server.advance(ep, 0.06)
        if stop == "operator":
            server.worker.terminate.assert_called_once()
        else:
            assert ep.ending
        assert ep.guard.phase == "holding"
        assert not any(
            call.args[2].kind == ENABLE for call in buses.send.call_args_list
        )
    finally:
        server.http.server_close()
        server.channel.close()
        peer.close()
        ep.finish()


def test_console_round_trip(monkeypatch, physical):
    monkeypatch.setattr(backends.shutil, "which", lambda _: "/usr/bin/docker")
    screen = Mock()
    screen.getmaxyx.return_value = (30, 120)
    for attr in ("raw", "set_escdelay", "has_colors"):
        monkeypatch.setattr(console.curses, attr, lambda *a: False)
    keys = iter(
        [
            "b",
            "j",
            "enter",
            "t",
            "a",
            *"my-task",
            "enter",
            *"Test",
            19,
            "t",
            "e",
            *" edit",
            19,
            "enter",
            "y",
            "b",
            "k",
            "enter",
            "quit",
        ]
    )
    monkeypatch.setattr(console, "keypress", lambda _: next(keys))
    monkeypatch.delenv("RIG_OPERATOR_PRESENT", raising=False)
    monkeypatch.setattr(
        "mrrobo.harbor.inspect_real.check_devices",
        Mock(side_effect=ValueError("CAN disconnected")),
    )
    start = Mock()
    monkeypatch.setattr(console, "Trial", start)
    console.run(screen, TASK, [], [])
    start.assert_not_called()
    lines = [c.args[2] for c in screen.addnstr.call_args_list]
    assert any("Physical launch blocked" in line for line in lines)
    initialize(physical.parent)
    custom = physical.parent / "my-task"
    assert inspect_scene(custom).instruction == "Test edit"
    rig = dict(console.preview(custom, [])[1])
    label = f"Physical Rigd prompt v{physical_prompt.VERSION}"
    assert rig[label] == physical_prompt.render("Test edit")
    inspect = dict(console.preview(custom, [], "inspect-real")[1])
    assert inspect["Physical task"] == "Test edit"
    assert any("1 / 4" in line and "Physical ReBot" in line for line in lines)
    assert "Isaac simulation" in [line for line in lines if "INPUTS" in line][-1]


def test_attended_preset_without_measurements(monkeypatch, tmp_path):
    from mrrobo.harbor import inspect_real

    monkeypatch.delenv("RIG_CALIBRATION", raising=False)
    monkeypatch.setenv("RIG_OPERATOR_PRESENT", "yes")
    monkeypatch.setenv("RIG_ADMIN_TOKEN", "test")
    monkeypatch.setenv("RIG_BENCH_PRESET", "confirmed")
    monkeypatch.setattr(inspect_real, "check_devices", lambda: ([], []))
    assert inspect_real.preflight()[0] == backends.bench_layout() == BenchLayout()
    invalid = tmp_path / "invalid.json"
    invalid.write_text("{}")
    monkeypatch.setenv("RIG_CALIBRATION", str(invalid))
    with pytest.raises(ValueError):
        inspect_real.preflight()


def test_physical_action_range_covers_full_reach(tmp_path, physical):
    from mrrobo.rebot.physical import ORIGINS

    layout = BenchLayout()
    robot = PhysicalReBot(inspect_scene(physical), layout, Mock(), tmp_path)
    reach = sum(np.linalg.norm(offset) for offset in ORIGINS)
    for i, base in enumerate(layout.bases):
        xyz = slice(i * 5, i * 5 + 3)
        assert np.all(robot.low[xyz] <= np.asarray(base) - reach)
        assert np.all(robot.high[xyz] >= np.asarray(base) + reach)
