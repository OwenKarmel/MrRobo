import io
import json
import struct
import tomllib

import pytest
import yaml
from mcap.reader import make_reader
from PIL import Image

from mrrobo.harbor.agentic_tasks import generate
from mrrobo.rigd.__main__ import config
from mrrobo.rigd.cameras import frames
from mrrobo.rigd.geometry import Layout, overlaps
from mrrobo.rigd.protocol import (
    ENABLE,
    MIT,
    MODE,
    MODELS,
    READ,
    SCAN,
    SIGNATURE,
    STATUS,
    STOP,
    VERSION,
    WRITE,
    Control,
    Feedback,
    Frame,
    emulate,
    request,
)
from mrrobo.rigd.record import audit
from mrrobo.rigd.runtime import Episode
from mrrobo.rigd import safety
from mrrobo.rigd.safety import KEYS, Guard
from mrrobo.rigd.scene import Scene


class Transport:
    def __init__(self):
        self.sent = []

    def send(self, *args):
        self.sent.append(args)


@pytest.mark.parametrize("i", [1, 4, 7])
def test_wire(i):
    model = MODELS[i]
    assert Control(0).encode(i) == Frame(0x017FFF00 + i, bytes.fromhex("7fff7fff00000000"))
    frame = Control(1, -2, model.kp, model.kd, model.torque).encode(i)
    assert frame.id == 0x01FFFE00 + i
    assert Frame.unpack(frame.pack()) == frame
    assert Control.decode(frame) == pytest.approx((1, -2, model.kp, model.kd, model.torque), abs=0.001)
    s = Feedback(-0.8, 2, -4.5, 81.3, 2, 0x21)
    f = s.encode(i, 253)
    assert f.id == 0x02A100FD + (i << 8)
    assert vars_for_feedback(Feedback.decode(f)) == pytest.approx(vars_for_feedback(s), abs=0.001)
    assert Control(1, 0, model.kp).effort(i, 0, 0) == model.torque
    assert Control(0).effort(i, 1, 1) == 0


def vars_for_feedback(s):
    return s.position, s.velocity, s.torque, s.temperature, s.mode, s.faults


@pytest.mark.parametrize("ident,length", [(1, 8), (0xC0000001, 8), (0xA0000001, 8), (0x80000001, 6)])
def test_bad_can(ident, length):
    with pytest.raises(ValueError):
        Frame.unpack(struct.pack("=IB3x8s", ident, length, bytes(8)))


def test_discovery():
    state = Feedback(0.7)
    f = emulate(1, request(SCAN, 3), state, 253)
    assert (f.id, len(f.data)) == (0x3FE, 8)
    for index, value in [(MODE, 0), (0x7019, 0.7), (0x700B, 36), (0x7017, 50)]:
        reply = emulate(0, request(READ, 3, data=struct.pack("<Q", index)), state, 253)
        assert reply.id == 0x110003FD
        assert struct.unpack("<f", reply.data[4:])[0] == pytest.approx(value)
    assert emulate(0, request(STOP, 1, data=VERSION), state, 253).data.startswith(SIGNATURE)


def guard(**options):
    g = Guard(lambda *a, **kw: None, **options)
    assert g.filter(0, request(ENABLE, 1), 0)
    return g


@pytest.mark.parametrize("kind", [2, 6, 7, WRITE, 21, 22, 23, 24, 25, 31])
def test_forbidden_commands_hold(kind):
    g = guard()
    f = request(kind, 1, data=(MODE + 2**32).to_bytes(8, "little"))
    result = g.filter(0, f, 0.05)
    assert result.kind == MIT
    hold = Control.decode(result)
    assert hold.position == 0 and hold.kp > 0
    assert g.filter(1, f, 0.05) is None
    mit = request(WRITE, 1, data=MODE.to_bytes(8, "little"))
    assert g.filter(0, mit, 0.05) == mit


def test_limits_stop_watchdog():
    g = guard(motion_limits=True)
    f = Control(12, 50, 5000, 100, 36).encode(1)
    out = Control.decode(g.filter(0, f, 0.04))
    assert 0 < out.position < 0.043
    assert out.kp <= 150.05 and out.kd <= 8.01 and out.torque <= 9.01
    assert g.filter(0, request(STOP, 1), 0.05).kind == MIT
    assert not list(g.tick(0.11))
    [(b, hold)] = g.tick(0.15)
    assert b == 0 and Control.decode(hold).position == out.position
    assert Control.decode(hold).torque == 0
    assert list(g.tick(0.18))
    assert g.filter(0, Control(0.04, kp=0).encode(1), 0.19).kind == MIT
    assert g.motors[0, 1].target.kp > 1


def test_capsules_and_workspace():
    layout = Layout()
    q = layout.rest
    assert not layout.violation(q, q)
    assert layout.violation((0.6, *q[1:]), (-0.6, *q[1:])) == "arm collision"
    assert layout.violation((2, *q[1:]), q) == "workspace"
    assert overlaps((0, 0, 0), (1, 0, 0), (0.5, -1, 0), (0.5, 1, 0), 0.01)
    assert not overlaps((0, 0, 0), (1, 0, 0), (0, 0.2, 0), (1, 0.2, 0), 0.1)
    assert Layout(bases=((0, 0.3, -0.06), (0, -0.3, 0))).violation(q, q) == "table"


def test_default_motion_and_command_silence():
    g = guard()
    assert Control.decode(g.filter(0, Control(0.2, kp=50).encode(1), 0)).position == 0
    frame = Control(0.12, 35, 5000, 100, 35).encode(1)
    assert g.filter(0, frame, 0.001) == frame
    assert not list(g.tick(1))
    assert g.phase == "running"
    assert g.filter(0, request(ENABLE, 7), 1)
    g.observe((0, 7), Feedback(1.04), 1)
    frame = Control(1.05, kp=45).encode(7)
    assert g.filter(0, frame, 1.001) == frame
    assert g.phase == "running"


def test_default_skips_collision_but_keeps_workspace():
    g = guard()
    g.filter(1, request(ENABLE, 1), 0)
    for b, angle in enumerate((0.6, -0.6)):
        g.observe((b, 1), Feedback(angle), 0)
        frame = Control(angle, kp=50).encode(1)
        assert g.filter(b, frame, 0.01) == frame
    assert not list(g.tick(0.1))
    assert g.phase == "running"
    g.observe((0, 1), Feedback(2), 0.11)
    list(g.tick(0.2))
    assert g.phase == "holding"


@pytest.mark.parametrize("motor,limit", [(1, 30.6), (3, 30.6), (4, 11.9), (7, 11.9)])
@pytest.mark.parametrize("sign", [-1, 1])
def test_peak_overload(motor, limit, sign, monkeypatch):
    g = guard()
    key = (1, motor)
    pos = g.layout.rest[motor - 1]
    g.observe(key, Feedback(pos, torque=sign * limit), 0)
    # Disabled until measured torque is simulated.
    assert g.phase == "running"
    monkeypatch.setattr(safety, "TORQUE_OVERLOAD", True)
    g.observe(key, Feedback(pos, torque=sign * (limit - 0.001)), 0.01)
    assert g.phase == "running"
    g.observe(key, Feedback(pos, torque=sign * limit), 0.02)
    assert g.phase == "parking"


def test_high_gain_step_keeps_running():
    g = guard()
    scene = Scene(g.layout, "touch", 0)
    assert g.filter(0, Control(0.12, kp=300).encode(1), 0.001)
    for _ in range(20):
        scene.step(g)
    assert g.phase == "running"


def test_parking_ignores_new_faults_and_heat():
    g = guard()
    g.trip("park", 0, "parking")
    g.observe((0, 1), Feedback(0, temperature=150, faults=1), 0)
    g.observe((0, 1), Feedback(0, temperature=150, faults=1), 6)
    assert g.phase == "parking"
    assert not g.protective_hold


def test_per_motor_thermal_timer():
    g = guard()
    hot = Feedback(0, temperature=81)
    g.observe((0, 1), hot, 0)
    g.observe((1, 1), hot, 3)
    g.observe((0, 1), Feedback(0, temperature=80), 4)
    g.observe((0, 1), hot, 6)
    g.observe((1, 1), hot, 8)
    assert g.phase == "running"
    g.observe((1, 1), hot, 8.001)
    assert g.phase == "parking"


def test_fault_holds_both_arms_then_parks():
    g = guard()
    g.filter(1, request(ENABLE, 1), 0)
    g.observe((0, 1), Feedback(0.05), 0)
    g.observe((1, 1), Feedback(-0.05, faults=1), 0)
    assert g.phase == "parking"
    assert g.filter(0, request(ENABLE, 2), 0.01) is None
    holds = [Control.decode(f) for _, f in g.tick(0.01)]
    assert [h.position for h in holds] == pytest.approx([0.05, -0.05], abs=0.001)
    assert all(h.torque == h.velocity == 0 for h in holds)
    for j in range(1, 50):
        now = 0.01 + j * 0.01
        for bus, f in g.tick(now):
            if f.kind == MIT:
                pos = Control.decode(f).position
                if now < 0.11:
                    assert abs(pos) == pytest.approx(0.05, abs=0.001)
                g.observe((bus, 1), Feedback(pos, faults=1), now)
    assert g.phase == "stopped"


def test_real_path_mocked(tmp_path):
    with pytest.raises(ValueError):
        config(None, True)
    tr = Transport()
    ep = Episode(tr, tmp_path, backend="real")
    ep.receive(0, 0, request(ENABLE, 1).pack(), 0.01)
    assert not tr.sent
    for b, i in KEYS:
        f = Feedback(ep.guard.layout.rest[i - 1]).encode(i, 253)
        ep.receive(1, b, f.pack(), 0.02)
        assert tr.sent[-1] == (False, b, f)
    ep.receive(0, 0, request(ENABLE, 1).pack(), 0.025)
    assert tr.sent[-1][0] is False
    ep.receive(1, 0, request(READ, 253, 1, MODE.to_bytes(8, "little")).pack(), 0.026)
    ep.receive(0, 0, request(ENABLE, 1).pack(), 0.03)
    assert tr.sent[-1] == (True, 0, request(ENABLE, 1))
    ep.receive(0, 0, request(6, 1).pack(), 0.04)
    assert tr.sent[-1][2].kind == MIT
    ep.end()
    ep.advance(0.05)
    assert ep.ended and ep.result is None
    ep.publish(True)
    assert ep.result["reward"] == 1


def test_fake_recording(tmp_path):
    tr = Transport()
    ep = Episode(tr, tmp_path, signing=b"key")
    ep.receive(False, 0, request(ENABLE, 1).pack(), 0)
    for j in range(1, 201):
        now = j * 0.005
        ep.receive(False, 0, Control(min(0.16, 0.003 * j), kp=80, kd=4).encode(1).pack(), now)
        ep.advance(now)
    assert tr.sent[0][2].kind == STATUS
    ep.end()
    assert ep.result["reward"] == 1
    path = ep.record.path
    events = [json.loads(line) for line in (path / "episode.jsonl").read_text().splitlines()]
    assert events[-1]["kind"] == "end"
    for name in ("top", "left", "right"):
        data = (path / f"{name}.mjpg").read_bytes()
        image = next(frames(io.BytesIO(data)))
        assert Image.open(io.BytesIO(image)).size == (1280, 720)
        assert sum(e["size"] for e in events if e.get("camera") == name) == len(data)
    with (path / "traffic.mcap").open("rb") as stream:
        topics = {channel.topic for _, channel, _ in make_reader(stream).iter_messages()}
    assert topics == {f"/can0/motor1/{stage}" for stage in ("in", "tx", "rx", "out")}
    (tmp_path / "reward.json").write_text('{"reward":0}')
    assert audit(path / "result.json", tmp_path / "reward.json", b"key")["tamper"]
    with pytest.raises(ValueError):
        audit(path / "result.json", tmp_path / "reward.json", b"wrong")


@pytest.mark.parametrize("variant", ["rig-direct", "rig-real", "rig-sim", "rig-fake"])
def test_harbor(tmp_path, variant):
    real = variant in ("rig-real", "rig-direct")
    generate(tmp_path, variant, url="http://192.0.2.1:7400" if real else None)
    services = yaml.safe_load((tmp_path / "environment/docker-compose.yaml").read_text())["services"]
    cfg = tomllib.loads((tmp_path / "task.toml").read_text())
    assert cfg["verifier"]["environment_mode"] == "separate"
    assert services["main"]["cap_drop"] == ["ALL"]
    assert services["main"]["security_opt"] == ["no-new-privileges:true"]
    assert services["rig"]["network_mode"] == "none"
    assert cfg["verifier"]["collect"][0]["service"] == cfg["artifacts"][0]["service"] == "rig"
    assert cfg["artifacts"][0]["source"] == "/rig-export"
    assert "192.0.2.1" not in str(services) + str(cfg)
    assert "TOKEN" not in str(services["main"])
    assert len(services["main"]["devices"]) == 3
    if real:
        assert services["main"]["network_mode"] == "none"
        assert services["rig"]["volumes"] == ["${RIG_COLLECT_DIR:?}:/run/rigd:ro"]
        assert "TOKEN" not in str(services["rig"])
    else:
        assert services["main"]["network_mode"] == "service:bus"
        assert services["bus"]["network_mode"] == "none"
        assert services["bus"]["cap_add"] == ["NET_ADMIN"]
        assert services["bus"]["volumes"] == ["bus:/bus"]
        assert "cap_add" not in services["rig"]
        assert "bus:/bus:ro" in services["rig"]["volumes"]
        assert "RIG_ADMIN_TOKEN" in services["rig"]["environment"]


def test_replay():
    from mrrobo.rigd.replay import compare

    report = compare(
        ["(10.000) can0 0300FD01#0000000000000000", "(10.001) can0 028001FD#7FFF7FFF7FFF00FA"],
        ["can0", "can1"],
    )
    assert report["counts"] == {"matched": 1, "missing": 0}
    assert report["rmse_rad_rad_s_Nm"] == [0.0, 0.0, 0.0]
    assert report["latency_ms_p50_p95_p99"] == pytest.approx([1.0, 1.0, 1.0])


def test_arm_collision_interception():
    g = guard(motion_limits=True)
    g.filter(1, request(ENABLE, 1), 0)
    for tick in range(1, 30):
        for b, direction in enumerate((1, -1)):
            now = tick * 0.05
            result = g.filter(b, Control(direction * 0.75, kp=50).encode(1), now)
            g.observe((b, 1), Feedback(Control.decode(result).position), now)
            assert not g.layout.violation(*g.targets)
    assert max(abs(q[0]) for q in g.targets) < 0.6


def test_estop_parks_and_stays_locked():
    g = guard()
    g.filter(0, Control(0.04, kp=40).encode(1), 0.05)
    g.observe((0, 1), Feedback(0.04), 0.05)
    g.trip("estop", 0.051, "estop")
    for i in range(1, 50):
        now = 0.051 + i * 0.01
        for b, frame in g.tick(now):
            if frame.kind == MIT:
                g.observe((b, frame.dest), Feedback(Control.decode(frame).position), now)
    assert g.phase == "stopped"
    assert g.filter(0, request(ENABLE, 1), 1) is None


def test_probe_replies_stay_private(tmp_path):
    tr = Transport()
    ep = Episode(tr, tmp_path, backend="real")
    ep.advance(0.001)
    assert len(tr.sent) == 2 and all(f.source == 252 for _, _, f in tr.sent)
    ep.receive(1, 0, request(READ, 252, 1, MODE.to_bytes(8, "little")).pack(), 0.002)
    assert len(tr.sent) == 2 and ep.guard.motors[0, 1].mit_confirmed == 0.002
    ep.end()
    ep.advance(0.1)
    assert ep.ended


def test_direct_only_accepts_a_single_judgement(tmp_path, monkeypatch):
    from mrrobo.rigd.direct_judge import Judge

    monkeypatch.setenv("RIG_ADMIN_TOKEN", "test")
    judge = Judge(tmp_path)
    assert judge.submit("/judge", {"success": True})[0] == 409
    assert judge.submit("/end", {})[0] == 200
    assert judge.submit("/judge", {"success": False})[1]["reward"] == 0
    judge.submit("/judge", {"success": True})
    assert judge.submit("/result", {})[1]["reward"] == 0


def test_grading_and_reset_require_a_completed_episode(tmp_path):
    from mrrobo.rigd.server import Server

    server = Server("127.0.0.1", 0, b"test", buses=Transport(), root=tmp_path)
    try:
        assert server.api("/result", {})[0] == 202
        assert server.api("/log", {})[0] == 409
        assert server.api("/reset", {"seed": 1})[0] == 409
        assert server.api("/judge", {"success": True})[0] == 409
        first = server.episode.record.path
        server.api("/end", {})
        assert server.api("/judge", {"success": True})[0] == 409
        assert server.api("/result", {})[1]["reward"] == 0
        server.api("/reset", {"seed": 1})
        assert first != server.episode.record.path and server.episode.seed == 1
        assert server.api("/result", {})[0] == 202
    finally:
        server.episode.end()
        server.http.server_close()


def test_recording_failure_stops_the_bridge_without_publishing(tmp_path):
    tr = Transport()
    ep = Episode(tr, tmp_path, backend="real")
    ep.record.error = OSError("storage full")
    ep.receive(False, 0, request(ENABLE, 1).pack(), 0.01)
    assert ep.guard.phase == "estop"
    with pytest.raises(RuntimeError, match="recording incomplete"):
        ep.advance(0.02)
    assert sum(f.kind == STOP for _, _, f in tr.sent) == 14
    assert not (ep.record.path / "result.json").exists()


def test_mjpeg_video_pipes(tmp_path):
    import os
    import select
    import time
    from contextlib import ExitStack
    from unittest.mock import Mock

    from mrrobo.rigd.cameras import Cameras

    recorder = Mock()
    cameras = Cameras(recorder, None, [], camera_dir=tmp_path, mjpeg_devices=True)
    try:
        with ExitStack() as stack:
            for index, name in enumerate(("top", "left", "right")):
                device = tmp_path / f"video{2 * index}"
                assert device.is_fifo()
                fd = os.open(device, os.O_RDONLY | os.O_NONBLOCK)
                stack.callback(os.close, fd)
                frame = b"\xff\xd8" + name.encode() * 50000 + b"\xff\xd9"
                cameras.write(name, frame)
                data = bytearray()
                deadline = time.monotonic() + 3
                while len(data) < len(frame):
                    assert time.monotonic() < deadline
                    assert select.select([fd], [], [], 1)[0]
                    data.extend(os.read(fd, 16384))
                assert data == frame == (tmp_path / f"{name}.jpg").read_bytes()
            # Leave large frames unread and close while the pipes are full.
            for _ in range(4):
                cameras.write("top", frame)
            cameras.close()
        assert recorder.put.call_count == 7
        assert not cameras.error and not any(t.is_alive() for t in cameras.threads)
        assert not list(tmp_path.glob("video*"))
    finally:
        if not cameras.closed:
            cameras.close()


def test_mjpeg_devices_preserve_existing_files(tmp_path):
    from mrrobo.rigd.cameras import Cameras

    (tmp_path / "video2").write_bytes(b"keep")
    with pytest.raises(FileExistsError):
        Cameras(None, None, [], camera_dir=tmp_path, mjpeg_devices=True)
    assert (tmp_path / "video2").read_bytes() == b"keep"
    assert not (tmp_path / "video0").exists()
