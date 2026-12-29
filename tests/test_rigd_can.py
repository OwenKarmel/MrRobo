"""CPU-only checks at the byte, state-commit and transport boundaries."""

from pathlib import Path
from unittest.mock import Mock

import pytest

from mrrobo.rigd import protocol as can
from mrrobo.rigd import wire
from mrrobo.rigd.runtime import Episode
from mrrobo.rigd.safety import Guard


@pytest.fixture(params=["fake", "real"])
def episode(request, tmp_path):
    # The real backend uses the same guard with a recording test double.
    ep = Episode(Mock(), tmp_path, backend=request.param)
    try:
        yield ep
    finally:
        ep.finish()


def test_socketcan_decoding():
    command = can.request(can.SCAN, 1)
    for flags in range(8):
        for size in range(256):
            raw = can.CAN.pack(flags << 29 | command.id, size, bytes(8))
            if flags == 4 and size == 8:
                assert can.Frame.unpack(raw) == command
            else:
                with pytest.raises(ValueError):
                    can.Frame.unpack(raw)


def test_wrong_lengths_and_buses_never_reach_motors(episode):
    raw = can.request(can.SCAN, 1).pack()
    for size in (0, 1, 15, 17, 72):
        episode.receive(False, 0, raw[:size].ljust(size, b"\0"), 0)
    for bus in (-1, 2):
        episode.receive(False, bus, raw, 0)
    episode.buses.send.assert_not_called()
    assert not episode.pending
    assert episode.guard.phase == "running"


def test_sdk_setup_and_simulated_registers():
    guard = Guard(lambda *args, **kwargs: None)
    for bus in (0, 1):
        for motor in range(1, 8):
            for host in (0xFD, 0xFE, 0xFF):
                for index in (
                    0x3016,
                    0x3017,
                    0x302C,
                    0x7005,
                    0x700B,
                    0x7017,
                    0x7018,
                    0x7019,
                    0x701B,
                    0x701C,
                    0x7029,
                ):
                    frame = can.request(can.READ, motor, host, index.to_bytes(8, "little"))
                    assert guard.filter(bus, frame, 0) == frame
                    reply = can.emulate(bus, frame, can.Feedback(0.0), host)
                    assert not reply.id & 0xFF0000  # Emulator recognized the register.
                for kind, data in (
                    (can.SCAN, bytes(8)),
                    (can.WRITE, can.MODE.to_bytes(8, "little")),
                    (can.STOP, can.VERSION),
                    (can.ENABLE, bytes(8)),
                    (can.STOP, bytes(8)),
                ):
                    frame = can.request(kind, motor, host, data)
                    assert guard.filter(bus, frame, 0) == frame


def test_simulated_broadcast_scan_is_expanded_before_transmit(episode):
    episode.receive(False, 1, can.request(can.SCAN, 255).pack(), 0)
    episode.buses.send.assert_not_called()
    expected = set() if episode.real else set(range(1, 8))
    assert {reply.source for _, bus, reply in episode.pending if bus == 1} == expected


def test_preflight_is_owner_only(episode):
    probe = can.request(can.READ, 1, 0xFC, can.MODE.to_bytes(8, "little"))
    episode.receive(False, 0, probe.pack(), 0)
    episode.buses.send.assert_not_called()
    assert not episode.pending
    episode.advance(0.001)
    if episode.real:
        assert [call.args for call in episode.buses.send.call_args_list] == [(True, b, probe) for b in (0, 1)]
    else:
        episode.transmit(0, probe, 0.002, probe=True)
        assert not episode.pending
        assert episode.guard.phase == "estop"


def _forbidden():
    yield can.request(can.READ, 1, 0xFC, can.MODE.to_bytes(8, "little"))
    yield can.request(can.READ, 1, data=(0x7019 + (1 << 16)).to_bytes(8, "little"))
    yield can.request(can.READ, 1, data=(0x7010).to_bytes(8, "little"))
    yield can.request(can.WRITE, 1, data=(can.MODE + (1 << 32)).to_bytes(8, "little"))
    yield can.request(can.WRITE, 1, data=(0x7019).to_bytes(8, "little"))
    yield can.request(can.ENABLE, 1, 1)
    yield can.request(can.SCAN, 1, 0x1FD)
    yield can.request(can.STOP, 1, data=b"\x01" + bytes(7))


def test_rejections_preserve_holds():
    guard = Guard(lambda *args, **kwargs: None)
    guard.filter(0, can.request(can.ENABLE, 1), 0)
    for bad in _forbidden():
        held = guard.filter(0, bad, 0.01)
        assert held == can.Control(0, kp=60, kd=3).encode(1)
        assert wire.allowed(0, held)
        assert guard.motors[0, 1].enabled
        assert guard.motors[0, 1].host == 0xFD
        assert guard.filter(1, bad, 0.01) is None


def test_output_gate_covers_both_transports(episode, monkeypatch):
    # A bug in an upstream filter must not reach emulation or the bus.
    for bad in (*_forbidden(), can.request(can.SCAN, 9)):
        monkeypatch.setattr(episode.guard, "filter", lambda *_, frame=bad: frame)
        episode.receive(False, 0, can.request(can.SCAN, 1).pack(), 0)
        episode.buses.send.assert_not_called()
        assert not episode.pending
        assert episode.guard.phase == "estop"


def test_fault_report_locks_real_bridge(tmp_path):
    episode = Episode(Mock(), tmp_path, backend="real")
    try:
        fault = can.request(can.FAULT, 0xFD, 4, bytes.fromhex("0100000000000000"))
        episode.receive(True, 1, fault.pack(), 0.01)
        assert episode.guard.phase == "holding"
        assert episode.events[-1]["motor"] == (1, 4)
    finally:
        episode.finish()


def test_optional_wire_caps(episode):
    frame = can.Control(0.02, 30, 4000, 90, 32).encode(1)
    assert wire.allowed(0, frame)
    episode.guard.motion_limits = True
    episode.transmit(0, frame, 0.01)
    assert episode.guard.phase == "estop"
    episode.buses.send.assert_not_called()
    assert not episode.pending


def test_target_commit_checks_encoded_frame(monkeypatch):
    guard = Guard(lambda *args, **kwargs: None, motion_limits=True)
    guard.filter(0, can.request(can.ENABLE, 1), 0)
    before = guard.motors[0, 1].target
    invalid = can.Control(0, kp=5000).encode(1)
    monkeypatch.setattr(can.Control, "encode", lambda *_: invalid)
    assert guard.hold((0, 1), 0.1) is None
    assert guard.motors[0, 1].target == before
    assert guard.phase == "estop"


def test_proof_rejects_an_extra_register(monkeypatch):
    pytest.importorskip("z3")
    from verification.rigd_can import verify

    verify()
    monkeypatch.setattr(wire, "_READS", (*wire._READS, 0))
    with pytest.raises(AssertionError, match="ordinary frame language"):
        verify()


def test_direct_rule_proof_rejects_changed_command_classes():
    pytest.importorskip("z3")
    from verification.rigd_can import verify_direct

    original = (Path(__file__).resolve().parents[1] / "scripts/rigd-real.sh").read_text()
    verify_direct(original)
    for old, new in [("80 81 83 84", "80 81 83"), ("DF000000", "9F000000")]:
        with pytest.raises(AssertionError, match="direct class filter"):
            verify_direct(original.replace(old, new))
    with pytest.raises(ValueError, match="gateway commands"):
        verify_direct(original + "\ncangw -L\n")


def test_periodic_feedback_trips_without_forwarding(tmp_path):
    episode = Episode(Mock(), tmp_path, backend="real")
    try:
        motor = episode.guard.motors[0, 7]
        motor.enabled = True
        motor.last_feedback = 0
        status = can.Feedback(.5, torque=8, mode=2).encode(7, 253)
        periodic = can.Frame((can.AUTO_STATUS << 24) | (status.id & 0xffffff), status.data)
        episode.receive(True, 0, periodic.pack(), .01)
        assert episode.guard.termination["reason"] == "instantaneous torque"
        episode.buses.send.assert_not_called()
    finally:
        episode.finish()
