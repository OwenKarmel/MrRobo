"""RobStride private CAN 2.0B protocol. Ranges and midpoint follow MotorBridge
7aabc985, motor_vendors/robstride/src/{motor,protocol}.rs. MIT is big endian,
parameter traffic little endian. IDs here exclude the Linux CAN_EFF_FLAG.
"""

import math
import struct
from dataclasses import dataclass
from typing import NamedTuple

SCAN, MIT, STATUS, ENABLE, STOP, READ, WRITE, FAULT = 0, 1, 2, 3, 4, 17, 18, 21
AUTO_STATUS = 24  # Periodic RobStride status uses the same fields as a command reply.
MODE = 0x7005
VERSION = b"\0\xc4" + bytes(6)
SIGNATURE = b"\0\xc4V"
POSITION = 4 * math.pi
CAN = struct.Struct("=IB3x8s")
EFF = 1 << 31


class Model(NamedTuple):
    velocity: float
    torque: float
    kp: float
    kd: float


RS06 = Model(50, 36, 5000, 100)
RS00 = Model(33, 14, 500, 5)
MODELS = {i: RS06 if i <= 3 else RS00 for i in range(1, 8)}


class Frame(NamedTuple):
    id: int
    data: bytes = bytes(8)

    @property
    def kind(self):
        return self.id >> 24

    @property
    def dest(self):
        return self.id & 255

    @property
    def source(self):
        return (self.id >> 8) & 255

    def pack(self):
        return CAN.pack(self.id | EFF, len(self.data), self.data)

    @classmethod
    def unpack(cls, raw):
        if len(raw) != CAN.size:
            raise ValueError("expected a classic CAN frame")
        ident, size, data = CAN.unpack(raw)
        if ident >> 29 != 4 or size != 8:
            raise ValueError("expected extended 8-byte CAN data frame")
        return cls(ident ^ EFF, data)

    def dump(self):
        return f"{self.id:08X}#{self.data.hex().upper()}"


def request(kind, motor, host=0xFD, data=bytes(8)):
    return Frame(kind << 24 | host << 8 | motor, data)


def _encode(value, limit):
    return round(32767 * (1 + max(-1, min(1, value / limit))))


def _decode(value, limit):
    return (value / 32767 - 1) * limit


class Control(NamedTuple):
    position: float
    velocity: float = 0
    kp: float = 0
    kd: float = 0
    torque: float = 0

    def encode(self, motor):
        model = MODELS[motor]
        return request(
            MIT,
            motor,
            _encode(self.torque, model.torque),
            struct.pack(
                ">4H",
                _encode(self.position, POSITION),
                _encode(self.velocity, model.velocity),
                round(65535 * max(0, min(1, self.kp / model.kp))),
                round(65535 * max(0, min(1, self.kd / model.kd))),
            ),
        )

    @classmethod
    def decode(cls, frame):
        model = MODELS[frame.dest]
        p, v, k, d = struct.unpack(">4H", frame.data)
        return cls(
            _decode(p, POSITION),
            _decode(v, model.velocity),
            k * model.kp / 65535,
            d * model.kd / 65535,
            _decode((frame.id >> 8) & 65535, model.torque),
        )

    def effort(self, motor, position, velocity):
        peak = MODELS[motor].torque
        tau = self.kp * (self.position - position) + self.kd * (self.velocity - velocity) + self.torque
        return max(-peak, min(peak, tau))


@dataclass(slots=True)
class Feedback:
    position: float
    velocity: float = 0
    torque: float = 0
    temperature: float = 25
    mode: int = 0
    faults: int = 0

    def encode(self, motor, host):
        m = MODELS[motor]
        return request(
            STATUS,
            host,
            motor | self.faults << 8 | self.mode << 14,
            struct.pack(
                ">4H",
                _encode(self.position, POSITION),
                _encode(self.velocity, m.velocity),
                _encode(self.torque, m.torque),
                round(self.temperature * 10),
            ),
        )

    @classmethod
    def decode(cls, frame):
        m = MODELS[frame.source]
        p, v, t, temp = struct.unpack(">4H", frame.data)
        return cls(
            _decode(p, POSITION),
            _decode(v, m.velocity),
            _decode(t, m.torque),
            temp / 10,
            frame.id >> 22 & 3,
            frame.id >> 16 & 63,
        )


def emulate(bus, frame, state, host):
    """Reply to an accepted frame. The controller owns enable and setpoint state."""
    i = frame.dest
    if frame.kind == SCAN:
        return request(SCAN, 0xFE, i, struct.pack("<Q", 0xB6010000 + bus * 256 + i))
    if frame.kind == STOP and frame.data == VERSION:
        return request(STATUS, host, i, SIGNATURE + bytes([0, 6, 0, 11, 0]))
    if frame.kind in (READ, WRITE):
        index = int.from_bytes(frame.data[:2], "little")
        model = MODELS[i]
        values = {
            MODE: 0,
            0x700B: model.torque,
            0x7017: model.velocity,
            0x7018: 57 if i <= 3 else 15.5,
            0x7019: state.position,
            0x701B: state.velocity,
            0x701C: 48,
            0x3016: state.position,
            0x3017: state.velocity,
            0x302C: state.torque,
            0x7029: 0,
        }
        return request(
            frame.kind,
            host,
            i | (int(index not in values) << 8),
            frame.data[:4] + struct.pack("<f", values.get(index, 0)),
        )
    return state.encode(i, host)
