"""Final authorization of motor commands in the guarded bridge.

The comparisons use & and | so the very same predicate runs on both Python
integers and symbolic wire fields in verification.rigd_can. There is no solver
dependency on the bus path.
"""

from .geometry import LIMITS as SIM_LIMITS
from .geometry import MOTOR_LIMITS
from .protocol import (
    ENABLE,
    MIT,
    MODE,
    MODELS,
    READ,
    RS06,
    SCAN,
    STOP,
    VERSION,
    WRITE,
    Control,
)


def control_caps(motor):
    """kp, kd, absolute feed-forward torque."""
    return (150, 8, 9) if MODELS[motor] == RS06 else (50, 3, 3)


def _codes(motor, position, velocity, kp, kd, torque):
    frame = Control(position, velocity, kp, kd, torque).encode(motor)
    return _fields((frame.id >> 8) & 65535, int.from_bytes(frame.data, "big"))


def _fields(extra, data):
    return data >> 48, (data >> 32) & 65535, (data >> 16) & 65535, data & 65535, extra


def _bounds(motor, limits):
    lo, hi = limits[motor - 1]
    kp, kd, torque = control_caps(motor)
    return _codes(motor, lo, -1.05, 0, 0, -torque), _codes(
        motor, hi, 1.05, kp, kd, torque
    )


def _register(index):
    # Compare all 8 bytes, including the zero reserved and value fields.
    return int.from_bytes(index.to_bytes(8, "little"), "big")


_BOUNDS = tuple(
    tuple(_bounds(i, limits) for i in range(1, 8))
    for limits in (SIM_LIMITS, MOTOR_LIMITS)
)
_READS = tuple(
    _register(i)
    for i in (
        MODE,
        0x700B,
        0x7017,
        0x7018,
        0x7019,
        0x701B,
        0x701C,
        0x3016,
        0x3017,
        0x302C,
        0x7029,
    )
)


def within_position(frame, real):
    if real:
        return True
    lower, upper = _BOUNDS[real][frame.dest - 1]
    return lower[0] <= int.from_bytes(frame.data[:2], "big") <= upper[0]


def _mit(motor, extra, data, real, motion_limits):
    fields = _fields(extra, data)
    allowed = False
    for number, (lower, upper) in enumerate(_BOUNDS[real], 1):
        match = motor == number
        for j in range(1 if real else 0, 5 if motion_limits else 1):
            match &= (lower[j] <= fields[j]) & (fields[j] <= upper[j])
        allowed = match | allowed
    return allowed


def wire_allowed(
    bus, ident, size, data, *, probe=False, real=False, motion_limits=False
):
    """Unflagged identifier and big-endian payload integer. Only the owner sets probe."""
    kind, extra, motor = ident >> 24, (ident >> 8) & 65535, ident & 255
    address = ((bus == 0) | (bus == 1)) & (size == 8) & (1 <= motor) & (motor <= 7)
    if probe:
        register = (data == _register(MODE)) | (data == _register(0x7019))
        return address & (kind == READ) & (extra == 0xFC) & register & real

    readable = False
    for register in _READS:
        readable = (data == register) | readable
    setup = (
        (((kind == SCAN) | (kind == ENABLE) | (kind == STOP)) & (data == 0))
        | ((kind == STOP) & (data == int.from_bytes(VERSION, "big")))
        | ((kind == READ) & readable)
        | ((kind == WRITE) & (data == _register(MODE)))
    )
    # MotorBridge and RobStride SDK host addresses. MIT uses all 16 bits
    # for torque instead. In particular its low byte is not a host address.
    host = (0xFD <= extra) & (extra <= 0xFF)
    motion = kind == MIT
    motion &= _mit(motor, extra, data, real, motion_limits)
    return address & ((host & setup) | motion)


def allowed(bus, frame, *, probe=False, real=False, motion_limits=False):
    payload = int.from_bytes(frame.data, "big")
    return wire_allowed(
        bus,
        frame.id,
        len(frame.data),
        payload,
        probe=probe,
        real=real,
        motion_limits=motion_limits,
    )
