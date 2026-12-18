"""Single-owner safety state machine shared by all device transports."""

import math
from dataclasses import dataclass

from .geometry import LIMITS, Layout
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
    Feedback,
    Frame,
    request,
)

KEYS = tuple((bus, i) for bus in range(2) for i in MODELS)
WATCHDOG = 0.100
CONTACT_TIME = 0.050
REST_TOL = 0.025


@dataclass
class Motor:
    target: Control
    state: Feedback
    enabled: bool = False
    host: int = 253
    last_command: float = 0
    last_feedback: float = -math.inf
    mit_confirmed: float = -math.inf
    last_sent: float = 0
    contact_since: float | None = None
    alarm: bool = False
    stale: bool = False


class Guard:
    def __init__(self, event, layout=Layout(), real=False):
        self.layout = layout
        self.real = real
        self.event = event
        self.motors = {
            (b, i): Motor(Control(p), Feedback(p)) for b in range(2) for i, p in enumerate(layout.rest, 1)
        }
        self.targets = [list(layout.rest), list(layout.rest)]
        self.measured = [list(layout.rest), list(layout.rest)]
        self.phase = "running"
        self.changed = 0
        self.next_tick = 0
        self.last_check = 0

    def at_rest(self, bus, now):
        return all(
            abs(m.state.position - self.layout.rest[i - 1]) <= REST_TOL
            and abs(m.state.velocity) < 0.1
            and abs(m.target.position - self.layout.rest[i - 1]) <= REST_TOL
            and (not self.real or now - m.last_feedback < WATCHDOG)
            for (b, i), m in self.motors.items()
            if b == bus
        )

    def trip(self, reason, now, phase="holding"):
        priority = ["running", "holding", "parking", "estop", "disable", "stopped"]
        if priority.index(phase) > priority.index(self.phase):
            self.phase = phase
            self.changed = now
            self.next_tick = 0
            self.event(reason, phase=phase)

    def _set(self, key, cmd, now):
        b, i = key
        m = self.motors[key]
        out = cmd.encode(i)
        m.target = Control.decode(out)
        self.targets[b][i - 1] = m.target.position
        m.last_sent = now
        return out

    def hold(self, key, now):
        m = self.motors[key]
        if m.enabled:
            kp, kd = (60, 3) if key[1] <= 3 else (20, 1)
            return self._set(key, Control(m.target.position, 0, kp, kd), now)
        return None

    def filter(self, b, f: Frame, now):
        key = (b, f.dest)
        m = self.motors.get(key)
        if not m or len(f.data) != 8 or not 0 <= f.id < 1 << 29:
            self.event("invalid frame", bus=b, frame=f.dump())
            return None
        if self.phase != "running":
            self.event("locked", bus=b, frame=f.dump(), phase=self.phase)
            return None

        def reject(reason):
            self.event(reason, bus=b, frame=f.dump())
            return self.hold(key, now)

        if f.kind == MIT:
            if not m.enabled:
                return reject("disabled")
            return self.control(key, f, now)
        if f.id & 0xFF0000:
            return reject("reserved bits")
        if self.real and f.source == 0xFC:
            return reject("reserved probe address")
        if f.kind == READ and not any(f.data[2:]):
            return f
        if f.kind == SCAN and not any(f.data):
            return f
        if f.kind == WRITE and f.data == MODE.to_bytes(8, "little"):
            return f
        if f.kind == STOP and f.data == VERSION:
            if self.real and not self.at_rest(b, now):
                return reject("version request away from rest")
            return f
        if f.kind == STOP and f.data == bytes(8):
            if not self.at_rest(b, now):
                return reject("disable away from rest")
            m.enabled = False
            m.target = Control(m.target.position)
        elif f.kind == ENABLE and f.data == bytes(8):
            if not m.enabled:
                if self.real and (not self.at_rest(b, now) or now - m.mit_confirmed > WATCHDOG):
                    return reject("enable needs fresh rest measurements")
                m.enabled = True
                m.stale = False
                m.last_command = now
                m.last_sent = now
        else:
            return reject("forbidden command")
        m.host = f.source
        return f

    def control(self, key, f, now):
        b, i = key
        m = self.motors[key]
        raw = Control.decode(f)
        lo, hi = LIMITS[i - 1]
        old = m.target.position
        # Rate limit by elapsed time as well as frame count. Leave one wire
        # quantum of clearance at each limit for the subsequent re-encoding.
        dt = max(0, min(now - m.last_command, 0.05))
        up = min(1.05, max(0, (hi - old) * 8))
        down = min(1.05, max(0, (old - lo) * 8))
        p = max(lo + 0.0002, min(hi - 0.0002, max(old - down * dt, min(old + up * dt, raw.position))))
        kp, kd, tau = (150, 8, 9) if MODELS[i] == RS06 else (50, 3, 3)
        cmd = Control(
            p,
            max(-down, min(up, raw.velocity)),
            min(kp, raw.kp),
            min(kd, raw.kd),
            max(-tau, min(tau, raw.torque)),
        )
        if abs(cmd.position - m.state.position) > 0.15:
            reason = "tracking error"
        elif cmd.kp < 1 and (
            not self.at_rest(b, now)
            or abs(cmd.torque) > 0.01
            or abs(cmd.velocity) > 0.01
            or abs(p - self.layout.rest[i - 1]) > REST_TOL
        ):
            reason = "limp away from rest"
        else:
            self.targets[b][i - 1] = Control.decode(cmd.encode(i)).position
            reason = self.layout.violation(*self.targets)
            self.targets[b][i - 1] = old
        if reason:
            self.event(reason, bus=b, frame=f.dump())
            return self.hold(key, now)
        if cmd != raw:
            self.event("clamp", bus=b, frame=f.dump(), target=cmd)
        m.last_command = now
        m.stale = False
        return self._set(key, cmd, now)

    def observe(self, key, state, now):
        m = self.motors[key]
        m.state = state
        m.last_feedback = now
        self.measured[key[0]][key[1] - 1] = state.position
        lo, hi = LIMITS[key[1] - 1]
        if state.position < lo - 0.005 or state.position > hi + 0.005:
            self.trip("measured joint limit", now)
        if state.temperature >= 80 and not m.alarm:
            self.event("temperature alarm", motor=key, celsius=state.temperature)
        m.alarm = state.temperature >= 80
        if state.temperature >= 140:
            self.trip("thermal shutdown", now, "disable")
        elif state.temperature >= 125:
            self.trip("thermal park", now, "parking")
        if state.faults:
            self.trip("motor fault", now)
        if abs(state.torque) > MODELS[key[1]].torque * 0.65:
            if m.contact_since is None:
                m.contact_since = now
            if now - m.contact_since >= CONTACT_TIME:
                self.trip("sustained torque", now)
        else:
            m.contact_since = None

    def tick(self, now):
        """Yield autonomous bus writes even when both agent buses go silent."""
        if now < self.next_tick or self.phase == "stopped":
            return
        self.next_tick = now + 0.005
        if now - self.last_check >= 0.02:
            self.last_check = now
            reason = self.layout.violation(*self.measured)
            if reason:
                self.trip("measured " + reason, now)
        for key, m in self.motors.items():
            if self.real and m.enabled and now - m.last_feedback > WATCHDOG:
                self.trip("feedback timeout", now)
            if m.enabled and now - m.last_command > WATCHDOG and not m.stale:
                self.event("watchdog hold", motor=key)
                m.stale = True
                m.last_sent = -math.inf
        parking = self.phase in ("parking", "estop")
        if parking and (
            not any(m.enabled for m in self.motors.values()) or all(self.at_rest(b, now) for b in range(2))
        ):
            self.phase = "disable"
        for key, m in self.motors.items():
            b, i = key
            if self.phase == "disable":
                m.enabled = False
                yield b, request(STOP, i, m.host)
            elif not m.enabled:
                continue
            elif parking and now - self.changed >= 0.1:
                # Do not advance blindly if a drive stops reporting or following.
                if (self.real and now - m.last_feedback > WATCHDOG) or abs(
                    m.state.position - m.target.position
                ) > 0.08:
                    yield b, self.hold(key, now)
                    continue
                delta = self.layout.rest[i - 1] - m.target.position
                p = m.target.position + min(0.002, max(-0.002, delta))
                self.targets[b][i - 1] = p
                if self.layout.violation(*self.targets):
                    self.targets[b][i - 1] = m.target.position
                    self.event("park path blocked", motor=key)
                m.target = Control(self.targets[b][i - 1])
                yield b, self.hold(key, now)
            elif (self.phase != "running" or m.stale) and (
                now - m.last_sent >= 0.02 or m.last_sent <= self.changed
            ):
                yield b, self.hold(key, now)
        if self.phase == "disable":
            self.phase = "stopped"
            self.event("disabled")
