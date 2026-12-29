"""Replay the B601-RS folded startup without opening either CAN interface."""

import struct
import time
from unittest.mock import Mock

import pytest

from mrrobo.rigd.__main__ import config
from mrrobo.rigd.geometry import ZERO_REST
from mrrobo.rigd.protocol import (
    ENABLE,
    MIT,
    MODE,
    READ,
    STOP,
    Control,
    Feedback,
    request,
)
from mrrobo.rigd.server import Server
from mrrobo.rigd.wire import allowed

# First full position sweep in place-bottle 1f027ed1, radians.
START = (
    (-0.036602, -0.000128, 0.000597, 0.005982, 0.078885, 0.020364, -0.041072),
    (-0.045892, 0.000043, -0.001364, -0.000307, -0.003605, 0.102738, -0.074820),
)


@pytest.fixture
def server(tmp_path):
    layout, _ = config(None, True, bench_defaults=True)
    assert layout.rest == ZERO_REST
    owner = Server(
        "127.0.0.1",
        0,
        b"test",
        layout=layout,
        backend="real",
        startup_park=True,
        root=tmp_path,
        buses=Mock(),
        motion_limits=True,
    )
    ep = owner.episode
    ep.cameras.ready.update(["top", "left", "right"])
    try:
        yield owner
    finally:
        owner.http.server_close()
        ep.finish()


def answer(ep, positions, now, skip=None, drop_stop=False, residual=None):
    frames = [call.args for call in ep.buses.send.call_args_list]
    ep.buses.send.reset_mock()
    for physical, b, f in frames:
        i = f.dest
        assert physical and allowed(
            b, f, real=True, motion_limits=True, probe=f.kind == READ
        )
        if (b, i) == skip or (drop_stop and f.kind == STOP):
            continue
        if f.kind == READ:
            value = (
                bytes(4)
                if f.data[:2] == MODE.to_bytes(2, "little")
                else struct.pack("<f", positions[b][i - 1])
            )
            reply = request(READ, 0xFC, i, f.data[:4] + value)
        else:
            if f.kind == MIT:
                target = Control.decode(f).position
                assert abs(target - positions[b][i - 1]) < 0.0023
                positions[b][i - 1] = target
            measured = positions[b][i - 1]
            if residual is not None and (b, i) == (0, 5):
                measured = max(measured, residual)
            reply = Feedback(
                measured, mode=0 if f.kind == STOP else 2
            ).encode(i, 253)
        ep.receive(True, b, reply.pack(), now)
    return frames


# Initial motor readings from the place-bottle trial that was rejected at J1.
OFFSET_START = (
    (-0.2347, -0.0009, 0.0006, 0.0023, 0.065, 0.02, -0.041),
    (-0.126, 0, -0.0015, -0.0007, -0.0016, -0.002, -0.0746),
)


@pytest.mark.parametrize(
    "initial, expected",
    [
        (START, {(0, 5), (1, 6)}),
        (OFFSET_START, {(0, 1), (0, 5), (1, 1)}),
        ((ZERO_REST, ZERO_REST), set()),
        ((ZERO_REST, (0, 0, 0, 0.0261, 0, 0, 0)), set()),
    ],
)
def test_park_before_agent_and_verify_disabled_feedback(server, initial, expected):
    ep = server.episode
    pos = list(map(list, initial))
    enabled = set()
    stopped = set()
    for n in range(1000):
        t = n * 0.003
        assert not server.ready(ep, t)
        ep.receive(False, 0, request(ENABLE, 2).pack(), t)
        ep.advance(t)
        assert ep.guard.termination is None
        for _, b, f in answer(ep, pos, t):
            if f.kind == ENABLE:
                assert t >= 0.1
                enabled.add((b, f.dest))
            elif f.kind == STOP:
                stopped.add((b, f.dest))
        if server.ready(ep, t):
            break
    assert server.ready(ep, t)
    assert all(ep.guard.at_rest(b, t) for b in (0, 1))
    assert not any(m.enabled for m in ep.guard.motors.values())
    assert enabled == stopped == expected
    assert ep.guard.phase == "running"


@pytest.mark.parametrize(
    "case", ["missing", "limit", "cancel", "lost", "camera", "no_ack"]
)
def test_incomplete_or_interrupted_start_cannot_run(server, case):
    ep = server.episode
    pos = list(map(list, START))
    if case == "limit":
        pos[0][0] = -2.6
    if case == "camera":
        ep.cameras.ready.clear()
    for n in range(500):
        t = n * 0.003
        ep.advance(t)
        assert not server.ready(ep, t)
        frames = answer(
            ep,
            pos,
            t,
            skip={
                "missing": (1, 7),
                "lost": (0, 1) if t > 0.16 else None,
            }.get(case),
            drop_stop=case == "no_ack",
        )
        if case in ("limit", "missing", "camera"):
            assert all(f.kind == READ for _, _, f in frames)
        if ep.guard.phase == "aligning" and case == "cancel":
            assert server.api("/cancel", {})[0] == 200
        if ep.guard.phase == "holding":
            break
    if case in ("missing", "camera", "no_ack"):
        assert not ep.guard.termination
        ep.advance(12.2)
        assert ep.guard.termination["reason"] == "startup park timeout"
    assert ep.guard.phase == "holding"
    reason = ep.guard.termination
    assert server.api("/cancel", {}) == (200, {"phase": "holding"})
    assert ep.guard.termination == reason
    assert not server.ready(ep, t)


def test_table_bounds_only_apply_in_simulation(server):
    from mrrobo.rigd.geometry import Layout

    pose = (2, 1.55, 1.1, -0.2, 0, 0, 0.8)
    assert Layout().violation(pose, pose) == "workspace"
    assert server.episode.guard.violation((pose, pose)) is None


def test_park_timeout_reports_residual_before_hold(server):
    ep = server.episode
    positions = list(map(list, START))
    for n in range(2003):
        now = n * 0.006
        ep.cameras.last_frame.update(dict.fromkeys(ep.cameras.ready, time.monotonic()))
        ep.advance(now)
        assert not server.ready(ep, now)
        if ep.guard.phase == "holding":
            break
        answer(ep, positions, now, residual=0.061)
    assert ep.guard.phase == "holding"
    assert positions[0][4] == pytest.approx(0)
    status = server.api("/safety", {})[1]
    assert status["termination"]["detail"] == "bus 0 J5 rest error 0.0610 > 0.05 rad"


@pytest.mark.parametrize("cancel", [False, True])
def test_operator_park_after_agent_disabled_away_from_rest(server, cancel):
    ep = server.episode
    g = ep.guard
    g.phase = "running"
    pos = [list(ZERO_REST), list(ZERO_REST)]
    # Last position probes before operator park in place-bottle 44f2b0a3.
    pos[1] = [-0.847823, 2.481129, 0.921241, 1.456400, 0.024045, 0.017679, 1.856730]
    for key, m in g.motors.items():
        b, i = key
        g.observe(key, Feedback(pos[b][i - 1]), 125)
    g.motors[0, 1].target = Control(0.5)
    ep.start -= 125
    assert server.api("/park", {})[0] == 200
    assert server.api("/safety", {})[1]["phase"] == "parking"
    enabled = set()
    for n in range(4000):
        t = 125 + n * 0.003
        ep.cameras.last_frame.update(dict.fromkeys(ep.cameras.ready, time.monotonic()))
        ep.advance(t)
        assert g.phase != "running"
        assert not g.termination
        for _, bus, f in answer(ep, pos, t):
            if f.kind == ENABLE:
                assert t >= 125.1
                enabled.add((bus, f.dest))
        if cancel and enabled:
            assert server.api("/cancel", {})[0] == 200
            ep.advance(t + 0.01)
            assert g.phase == "holding"
            return
        if ep.ended:
            break
    assert not cancel and enabled == {(1, i) for i in (1, 2, 3, 4, 7)}
    assert ep.ended and g.phase == "stopped"
    assert all(g.at_rest(bus, t) for bus in (0, 1))
    assert all(not m.enabled and m.off_confirmed for m in g.motors.values())


def test_operator_park_blocks_entire_sweep_on_out_of_range_joint(server):
    ep = server.episode
    g = ep.guard
    g.phase = "running"
    pos = list(map(list, START))
    pos[1][5] = 1.7
    for (bus, i) in g.motors:
        g.observe((bus, i), Feedback(pos[bus][i - 1]), 0)
    assert g.operator_park(0)
    for n in range(100):
        t = n * 0.003
        ep.advance(t)
        assert all(f.kind == READ for _, _, f in answer(ep, pos, t))
        if g.phase == "holding":
            break
    assert g.termination["reason"] == "operator park joint limit"
