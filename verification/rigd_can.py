"""Prove the guarded Rigd transmit policy against an independent wire grammar.

Run with `python -m verification.rigd_can`. No CAN device or GPU is used.
"""

import re
from pathlib import Path

import z3

from mrrobo.rigd.protocol import CAN, EFF
from mrrobo.rigd.wire import wire_allowed

# Frozen wire-code limits in motor order. The implementation computes its
# bounds via the codec and geometry. This specification imports neither.
POSITIONS = (
    (
        (26292, 39364),
        (32819, 40485),
        (32819, 40955),
        (29143, 36861),
        (28673, 36855),
        (28673, 36833),
        (32767, 35375),
    ),
    ((0, 65535),) * 7,  # Full physical position field.
)
# Velocity, proportional gain, derivative gain, feed-forward torque.
RS06 = ((32079, 33455), (0, 1966), (0, 5243), (24575, 40959))
RS00 = ((31724, 33810), (0, 6554), (0, 39321), (25746, 39788))
READABLE = (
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
)


def _little_endian(payload):
    return z3.Concat(*(z3.Extract(i + 7, i, payload) for i in range(0, 64, 8)))


def _spec(bus, ident, size, payload, motion_limits, real):
    motor = z3.Extract(7, 0, ident)
    prefix = z3.Extract(31, 8, ident)
    fields = [z3.Extract(i + 15, i, payload) for i in (48, 32, 16, 0)]
    fields.append(z3.Extract(23, 8, ident))
    controls = []
    for number, position in enumerate(POSITIONS[real], 1):
        limits = (position, *(RS06 if number <= 3 else RS00))
        controls.append(
            z3.And(
                motor == number,
                *(
                    z3.And(z3.UGE(v, lo), z3.ULE(v, hi))
                    for v, (lo, hi) in list(zip(fields, limits, strict=True))[
                        : 5 if motion_limits else 1
                    ]
                ),
            )
        )
    mit = z3.And(z3.Extract(31, 24, ident) == 1, z3.Or(*controls))

    def command(op):
        return z3.Or(*(prefix == (op << 16) + host for host in (0xFD, 0xFE, 0xFF)))

    param = _little_endian(payload)
    address = z3.And(bus >= 0, bus < 2, size == 8, z3.UGE(motor, 1), z3.ULE(motor, 7))
    normal = z3.And(
        address,
        z3.Or(
            mit,
            z3.And(command(0), payload == 0),  # Scan one motor.
            z3.And(command(3), payload == 0),  # Enable.
            z3.And(command(4), z3.Or(param == 0, param == 0xC400)),  # Stop or version.
            z3.And(command(17), z3.Or(*(param == i for i in READABLE))),
            z3.And(command(18), param == 0x7005),  # Set MIT mode only.
        ),
    )
    probe = z3.And(address, prefix == 0x1100FC, z3.Or(param == 0x7005, param == 0x7019))
    return normal, probe


def _prove(name, theorem):
    solver = z3.Solver()
    solver.add(z3.Not(theorem))
    status = solver.check()
    if status != z3.unsat:
        evidence = solver.model() if status == z3.sat else solver.reason_unknown()
        raise AssertionError(f"{name} failed ({status})\n{evidence}")


def verify_direct(script):
    """Check the identifier masks in the supervisor's cangw invocation.

    The direct profile deliberately has no guarded payload or motion contract.
    This check concerns the *declared* gateway rules, never the live hardware.
    """
    lines = [line.strip() for line in script.splitlines()]
    commands = [line for line in lines if "cangw" in line]
    if len(commands) != 3 or commands[:2] != [
        "cangw -L >/dev/null",
        'cangw -A -s "$phy" -d "rigvx$i"',
    ]:
        raise ValueError("unrecognized direct gateway commands")
    index = lines.index(commands[-1])
    loop = re.fullmatch(
        r"for type in ([0-9A-F]{2}(?: [0-9A-F]{2})*); do", lines[index - 1]
    )
    rule = re.fullmatch(
        r'cangw -A -s "rigvx\$i" -d "\$phy" -f "\$\{type\}000000:([0-9A-F]{8})"',
        commands[-1],
    )
    if loop is None or rule is None or lines[index + 1] != "done":
        raise ValueError("unrecognized direct gateway filter")
    ids = [int(t, 16) << 24 for t in loop[1].split()]
    mask = int(rule[1], 16)
    # CAN_ERR_FLAG in an id or mask has special filter semantics. Only
    # ordinary positive receive filters are supported by this extraction.
    if any(value & 0x20000000 for value in [mask, *ids]):
        raise ValueError("expected ordinary CAN filters")
    ident = z3.BitVec("direct_id", 32)
    match = z3.Or(*(ident & mask == value & mask for value in ids))
    kind = z3.Extract(28, 24, ident)
    expected = z3.And(
        z3.Extract(31, 30, ident) == 2,  # extended, no remote request
        z3.Or(kind == 0, kind == 1, kind == 3, kind == 4),
    )
    _prove("direct class filter on ordinary CAN identifiers", match == expected)


def verify():
    verify_direct(
        (Path(__file__).resolve().parents[1] / "scripts/rigd-real.sh").read_text()
    )
    if CAN.format != "=IB3x8s":
        raise ValueError("the classic CAN frame layout changed")
    bus, size = z3.Ints("bus size")
    ident = z3.BitVec("identifier", 32)
    payload = z3.BitVec("payload", 64)
    real = z3.Bool("real")
    # An extra zero sign bit gives Python's nonnegative shifts/comparisons.
    inputs = (bus, z3.ZeroExt(1, ident), size, z3.ZeroExt(1, payload))
    for device in (False, True):
        for motion_limits in (False, True):
            normal = wire_allowed(*inputs, real=device, motion_limits=motion_limits)
            normal_spec, probe_spec = _spec(
                bus, ident, size, payload, motion_limits, device
            )
            _prove("ordinary frame language", normal == normal_spec)
    # The default language includes all motion frames from both profiles.
    normal = z3.If(real, wire_allowed(*inputs, real=True), wire_allowed(*inputs))
    probe = wire_allowed(*inputs, probe=True, real=real)
    _prove("owner probe language", probe == z3.And(real, probe_spec))
    _prove("disjoint addresses for parameter requests", z3.Not(z3.And(normal, probe)))

    # Abstract away all prefilter and actuator state. At every step a wholly
    # arbitrary candidate may be presented, including a hold or shutdown frame.
    attempted, owner_probe = z3.Bools("attempted owner_probe")
    emitted = z3.And(attempted, z3.If(owner_probe, probe, normal))
    packed = ident | EFF  # Frame.pack
    canonical = z3.And(
        z3.Extract(31, 29, packed) == 4, packed & 0x1FFFFFFF == ident, size == 8
    )
    _prove("extended classic data frame", z3.Implies(emitted, canonical))

    # Induction for an arbitrary 16-bit parameter register. Project only
    # explicit parameter-write effects in the wire history, not firmware.
    tracked_bus = z3.Int("tracked_bus")
    tracked_motor = z3.BitVec("tracked_motor", 8)
    index = z3.BitVec("index", 16)
    initial, current = z3.BitVecs("initial current", 32)
    param = _little_endian(payload)
    writes = z3.And(
        emitted,
        bus == tracked_bus,
        z3.Extract(7, 0, ident) == tracked_motor,
        z3.Extract(31, 24, ident) == 18,
        z3.Extract(15, 0, param) == index,
    )
    following = z3.If(writes, z3.Extract(63, 32, param), current)

    def invariant(value):
        return z3.Or(value == initial, z3.And(index == 0x7005, value == 0))

    _prove("initial parameter state", invariant(initial))
    _prove(
        "parameter integrity after every prefix",
        z3.Implies(invariant(current), invariant(following)),
    )
    print(
        "Rigd CAN proved guarded commands, probes, flags and parameter integrity, plus direct identifier masks."
    )


if __name__ == "__main__":
    verify()
