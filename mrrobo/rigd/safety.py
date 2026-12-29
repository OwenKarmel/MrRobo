"""Single-owner safety state machine shared by all device transports."""

import math
from dataclasses import dataclass, field

from .geometry import CLOSED_DEADBAND, MOTOR_LIMITS, ZERO_REST, Layout
from .geometry import LIMITS as SIM_LIMITS
from .limits import WATCHDOG, Load
from .protocol import (
    ENABLE,
    MIT,
    MODELS,
    POSITION,
    READ,
    SCAN,
    STOP,
    VERSION,
    WRITE,
    Control,
    Feedback,
    Frame,
    request,
)
from .wire import allowed, control_caps, within_position

KEYS = tuple((bus, i) for bus in range(2) for i in MODELS)
ENABLE_TIMEOUT = 0.010
HOT_SECONDS = 5.0
REST_TOL = 0.025
PHYSICAL_REST_TOL = 0.05
STARTUP = ("preflight", "aligning", "settling")
DEFAULT_LAYOUT = Layout()


@dataclass
class Motor:
    target: Control
    state: Feedback
    enabled: bool = False
    enable_deadline: float | None = None
    host: int = 253
    last_command: float = 0
    last_feedback: float = -math.inf
    mit_confirmed: float = -math.inf
    last_sent: float = 0
    hot_since: float | None = None
    stale: bool = False
    load: Load = field(default_factory=Load)
    valid: bool = True
    off_confirmed: bool = False


class Guard:
    def __init__(
        self, event, layout=DEFAULT_LAYOUT, real=False, *, motion_limits=False
    ):
        self.layout = layout
        self.real = real
        self.motion_limits = motion_limits
        self.protective_hold = False
        self.limits = MOTOR_LIMITS if real else SIM_LIMITS
        self.termination = None
        self.collisions = False
        self.event = event
        self.motors = {
            (b, i): Motor(Control(p), Feedback(p))
            for b in range(2)
            for i, p in enumerate(layout.rest, 1)
        }
        self.targets = [list(layout.rest), list(layout.rest)]
        self.measured = [list(layout.rest), list(layout.rest)]
        self.phase = "running"
        self.changed = 0
        self.next_tick = 0
        self.last_check = 0
        self.sample = None
        self.parked_since = None
        self.startup_ready = False
        self.recovery_started = None

    def rest_error(self, i, position):
        if (
            self.real
            and self.layout.rest == ZERO_REST
            and i == 7
            and -CLOSED_DEADBAND <= position < 0
        ):
            return 0.0
        return abs(position - self.layout.rest[i - 1])

    def feedback_complete(self, now):
        return all(
            m.valid and now - m.last_feedback < WATCHDOG for m in self.motors.values()
        )

    def park_blocker(self, now):
        """Snapshot the unmet condition before protective hold changes targets."""
        if not self.startup_ready:
            return "waiting for fresh camera frames"
        for (bus, joint), m in self.motors.items():
            label = f"bus {bus} J{joint}"
            if not m.valid or now - m.last_feedback >= WATCHDOG:
                return f"{label} missing valid feedback"
            if self.phase == "settling" and not m.off_confirmed:
                return f"{label} disable unconfirmed"
            if not m.enabled and now - m.mit_confirmed >= WATCHDOG:
                return f"{label} control mode unconfirmed"
        errors = [
            (self.rest_error(joint, m.state.position), bus, joint)
            for (bus, joint), m in self.motors.items()
        ]
        error, bus, joint = max(errors)
        if error > self.rest_tolerance:
            return f"bus {bus} J{joint} rest error {error:.4f} > {self.rest_tolerance} rad"
        for (bus, joint), m in self.motors.items():
            if m.state.mode != (2 if m.enabled else 0):
                return f"bus {bus} J{joint} unexpected drive mode"
            if self.rest_error(joint, m.target.position) > self.rest_tolerance:
                return f"bus {bus} J{joint} target away from rest"
            if abs(m.state.velocity) >= 0.1:
                return f"bus {bus} J{joint} speed {m.state.velocity:.3f} rad/s"
        return f"{self.phase} stability not verified"

    def start_park(self, now):
        """Align disabled drives at startup or on an explicit operator request."""
        recovering = self.recovery_started is not None
        label = "operator" if recovering else "startup"
        if now - (self.recovery_started or 0) > 12:
            self.trip(f"{label} park timeout", now, detail=self.park_blocker(now))
            return
        if not self.startup_ready or not self.feedback_complete(now):
            if self.phase != "preflight":
                self.trip(f"{label} feedback or camera lost", now)
            self.sample = None
            return
        if any(
            m.state.faults
            or m.state.temperature > 80
            or abs(m.state.torque) >= (11 if i <= 3 else 5)
            for (_, i), m in self.motors.items()
        ):
            self.trip(f"{label} drive unsafe", now)
            return
        if any(
            now - m.mit_confirmed >= WATCHDOG
            for m in self.motors.values()
            if not m.enabled
        ):
            if self.phase == "aligning":
                self.trip(f"{label} mode lost", now)
            self.sample = None
            return
        if self.phase in ("preflight", "settling"):
            if self.phase == "settling" and not all(
                m.off_confirmed for m in self.motors.values()
            ):
                return
            if any(
                m.state.mode != 0 or abs(m.state.velocity) >= 0.1
                for m in self.motors.values()
            ):
                self.sample = None
                return
            # Check stationarity across independent sweeps, not repeated ticks on one reply.
            if self.sample is None:
                self.sample = now, {k: m.state.position for k, m in self.motors.items()}
                return
            stamp, previous = self.sample
            if now - stamp < 0.1 or any(
                m.last_feedback <= stamp for m in self.motors.values()
            ):
                return
            self.sample = None
            if any(
                abs(m.state.position - previous[k]) > 0.003
                for k, m in self.motors.items()
            ):
                return
            if self.phase == "preflight":
                # Validate the whole sweep before enabling even one drive.
                # Rest readings can lie outside the powered command range.
                for key, m in self.motors.items():
                    _, i = key
                    lo, hi = self.limits[i - 1]
                    if (
                        self.rest_error(i, m.state.position) > self.rest_tolerance
                        and not lo <= m.state.position <= hi
                    ):
                        self.trip(f"{label} park joint limit", now, motor=key)
                        return
                # Agent targets can be stale after torque was removed.
                for (bus, joint), m in self.motors.items():
                    self.targets[bus][joint - 1] = m.state.position
                    m.target = Control(m.state.position)
            if all(self.at_rest(b, now) for b in (0, 1)):
                self.phase = "stopped" if recovering else "running"
                self.event(f"{label} park verified", phase=self.phase)
                return
            if self.phase == "settling":
                self.trip(f"moved after {label} park", now)
                return
            self.phase = "aligning"
            self.changed = now
            self.event(f"{label} park", phase=self.phase)
            for key, m in self.motors.items():
                b, i = key
                if self.phase != "aligning":
                    return
                if self.rest_error(i, m.state.position) <= self.rest_tolerance:
                    continue
                m.enabled = True
                m.last_command = m.last_sent = now
                yield b, request(ENABLE, i, m.host)
            return

        # Await actual enabled feedback before sending any impedance commands.
        if any(m.enabled and m.state.mode != 2 for m in self.motors.values()):
            if now - self.changed >= WATCHDOG:
                self.trip(f"{label} enable timeout", now)
            return
        if all(self.at_rest(b, now) for b in (0, 1)):
            if self.parked_since is None:
                self.parked_since = now
            if now - self.parked_since >= 0.1:
                self.phase = "settling"
                self.event(f"{label} settling", phase=self.phase)
                for (b, i), m in self.motors.items():
                    if self.phase != "settling":
                        return
                    m.off_confirmed = not m.enabled
                    if m.enabled:
                        m.enabled = False
                        m.mit_confirmed = -math.inf
                        m.load.clear()
                        yield b, request(STOP, i, m.host)
                return
        else:
            self.parked_since = None
        for key, m in self.motors.items():
            if self.phase != "aligning":
                return
            if not m.enabled:
                continue
            b, i = key
            if abs(m.state.position - m.target.position) > 0.08:
                self.trip(f"{label} tracking error", now, motor=key)
                return
            goal = max(self.limits[i - 1][0], self.layout.rest[i - 1])
            p = m.target.position + max(-0.002, min(0.002, goal - m.target.position))
            m.last_command = now
            yield b, self.hold(key, now, p)

    @property
    def rest_tolerance(self):
        if self.real:
            return PHYSICAL_REST_TOL
        return REST_TOL

    def at_rest(self, bus, now):
        return all(
            self.rest_error(i, m.state.position) <= self.rest_tolerance
            and abs(m.state.velocity) < 0.1
            and self.rest_error(i, m.target.position) <= self.rest_tolerance
            and (not self.real or now - m.last_feedback < WATCHDOG)
            for (b, i), m in self.motors.items()
            if b == bus
        )

    def trip(self, reason, now, phase="holding", **context):
        if self.phase in ("disable", "confirming", "stopped"):
            return
        if phase not in ("holding", "estop"):
            raise ValueError("only the operator can initiate recovery")
        if self.phase == "estop" or (
            self.phase == "holding" and self.termination and phase == "holding"
        ):
            return
        self.protective_hold = True
        if self.termination is None:
            self.termination = dict(reason=reason, time=now, **context)
        self.phase = phase
        self.changed = now
        self.next_tick = 0
        self.event(reason, phase=phase, time=now, **context)

    def operator_stop(self, now):
        """Software disable request, only after the operator supports the arms."""
        self.trip("operator stop", now, "estop")
        self.protective_hold = False
        self.phase = "disable"
        self.next_tick = 0

    def operator_hold(self, now):
        if self.phase not in ("running", "parking", "releasing", "holding", *STARTUP):
            return False
        if self.phase != "holding":
            self.phase = "holding"
            self.changed = now
            self.next_tick = 0
            self.protective_hold = True
            self.event("operator hold", phase=self.phase)
        return True

    def operator_release(self, now):
        if self.phase != "holding" or not all(
            self.motors[b, 7].enabled for b in range(2)
        ):
            return False
        if not self.recovery_ready(now):
            return False
        # Preserve the original six arm targets on each side.
        self.phase = "releasing"
        self.changed = now
        self.next_tick = 0
        self.event("operator release", phase=self.phase)
        return True

    def recovery_ready(self, now):
        for key, m in self.motors.items():
            if (
                not m.valid
                or m.state.faults
                or m.state.temperature > 80
                or (
                    self.real
                    and (
                        m.enable_deadline is not None
                        or now - m.last_feedback > WATCHDOG
                        or m.state.mode != (2 if m.enabled else 0)
                    )
                )
                or (m.enabled and abs(m.state.torque) >= (11 if key[1] <= 3 else 5))
            ):
                return False
        return not self.violation(self.measured)

    def operator_park(self, now):
        if self.phase not in ("running", "holding") or not self.recovery_ready(now):
            return False
        if self.real and not any(m.enabled for m in self.motors.values()):
            self.recovery_started = now
            self.sample = self.parked_since = None
            self.phase = "preflight"
        else:
            self.phase = "parking"
        self.changed = now
        self.next_tick = 0
        self.protective_hold = self.phase == "parking"
        self.event("operator park", phase=self.phase)
        return True

    def violation(self, poses):
        if self.real:
            return None
        return self.layout.violation(*poses, collisions=self.collisions)

    def _set(self, key, cmd, now):
        b, i = key
        m = self.motors[key]
        out = cmd.encode(i)
        # The simulators consume Motor.target even without a physical send.
        if (
            out.kind != MIT
            or out.dest != i
            or not allowed(b, out, real=self.real, motion_limits=self.motion_limits)
        ):
            self.trip("invalid encoded control", now, "estop")
            return None
        m.target = Control.decode(out)
        self.targets[b][i - 1] = m.target.position
        m.last_sent = now
        return out

    def hold(self, key, now, position=None):
        m = self.motors[key]
        if m.enabled:
            kp, kd = (60, 3) if key[1] <= 3 else (20, 1)
            lo, hi = self.limits[key[1] - 1]
            p = m.target.position if position is None else position
            if not self.real:
                p = min(hi, max(lo, p))
            return self._set(key, Control(p, 0, kp, kd), now)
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
            return None if m.enable_deadline is not None else self.hold(key, now)

        if f.kind == MIT:
            if not m.enabled:
                return reject("disabled")
            if m.enable_deadline is not None:
                return reject("awaiting enable feedback")
            return self.control(key, f, now)
        if not allowed(b, f):
            return reject("forbidden command")
        if f.kind in (READ, SCAN, WRITE):
            return f
        if f.kind == STOP and f.data == VERSION:
            if self.real and not self.at_rest(b, now):
                return reject("version request away from rest")
            return f
        if f.kind == STOP and f.data == bytes(8):
            if not self.at_rest(b, now):
                return reject("disable away from rest")
            m.enabled = False
            m.enable_deadline = None
            m.load.clear()
            m.target = Control(m.target.position)
        elif f.kind == ENABLE and f.data == bytes(8):
            if not m.enabled:
                m.enabled = True
                if self.real:
                    m.enable_deadline = now + ENABLE_TIMEOUT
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
        old = m.target.position
        cmd = raw
        # Compare in wire units so a representable endpoint is inclusive.
        if not within_position(f, self.real):
            self.trip("command joint limit", now, motor=key, position=raw.position)
            return None
        if self.motion_limits:
            # Rate limit by elapsed time as well as frame count. Leave one wire
            # quantum of clearance at each limit for the subsequent re-encoding.
            lo, hi = (-POSITION, POSITION) if self.real else self.limits[i - 1]
            dt = max(0, min(now - m.last_command, 0.05))
            up = min(1.05, max(0, (hi - old) * 8))
            down = min(1.05, max(0, (old - lo) * 8))
            p = max(
                lo + 0.0002,
                min(
                    hi - 0.0002, max(old - down * dt, min(old + up * dt, raw.position))
                ),
            )
            kp, kd, tau = control_caps(i)
            cmd = Control(
                p,
                max(-down, min(up, raw.velocity)),
                min(kp, raw.kp),
                min(kd, raw.kd),
                max(-tau, min(tau, raw.torque)),
            )
        if not self.real and abs(cmd.position - m.state.position) > 0.15:
            reason = "tracking error"
        elif cmd.kp < 1 and (
            not self.at_rest(b, now)
            or abs(cmd.torque) > 0.01
            or abs(cmd.velocity) > 0.01
            or abs(cmd.position - self.layout.rest[i - 1]) > self.rest_tolerance
        ):
            reason = "limp away from rest"
        else:
            self.targets[b][i - 1] = Control.decode(cmd.encode(i)).position
            reason = self.violation(self.targets)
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
        joint = key[1]
        if not all(
            map(
                math.isfinite,
                (state.position, state.velocity, state.torque, state.temperature),
            )
        ):
            m.valid = False
            self.trip("invalid feedback", now, motor=key)
            return
        if (
            self.real and self.phase != "running"
            and m.enabled and now - m.last_feedback > WATCHDOG
        ):
            self.trip("feedback timeout", now, motor=key)
        if self.real and m.enabled and not state.faults:
            # A reply to setup can still be in flight when ENABLE is sent.
            # Only tolerate mode 0 until the first enabled status.
            if m.enable_deadline is not None and now > m.enable_deadline:
                self.trip("enable timeout", now, motor=key)
            if state.mode == 2:
                m.enable_deadline = None
            elif state.mode != 0 or m.enable_deadline is None:
                self.trip("unexpected motor mode", now, motor=key, mode=state.mode)
        m.last_feedback = now
        lo, hi = self.limits[joint - 1]
        # The command margin is not a measured hard stop. Allow departure from rest.
        if joint in (2, 3):
            lo = 0.0
        m.valid = self.real or lo - 0.005 <= state.position <= hi + 0.005
        if not m.valid:
            self.trip("measured joint limit", now, motor=key, position=state.position)
            return
        m.state = state
        self.measured[key[0]][joint - 1] = state.position
        if state.faults:
            self.protect(key, "motor fault", now)
        if m.enabled:
            reason = m.load.update(joint, state.torque, now)
            if reason:
                self.trip(reason, now, motor=key, torque=state.torque)
        else:
            m.load.clear()
        if state.temperature > 80:
            if m.hot_since is None:
                m.hot_since = now
            elif now - m.hot_since > HOT_SECONDS:
                self.trip(
                    "thermal limit", now, motor=key, temperature=state.temperature
                )
        else:
            m.hot_since = None

    def protect(self, key, reason, now):
        self.motors[key].valid = False
        self.trip(reason, now, motor=key)

    def tick(self, now):
        """Yield autonomous bus writes even when both agent buses go silent."""
        if now < self.next_tick or self.phase == "stopped":
            return
        self.next_tick = now + 0.005
        if self.phase == "confirming":
            if all(m.off_confirmed for m in self.motors.values()):
                self.phase = "stopped"
                self.event("disabled")
            return
        if self.phase in STARTUP:
            yield from self.start_park(now)
            if self.phase in STARTUP:
                return
        if not self.real and now - self.last_check >= 0.02:
            self.last_check = now
            reason = self.violation(self.measured)
            if reason:
                self.trip("measured " + reason, now)
        for key, m in self.motors.items():
            if m.enable_deadline is not None and now > m.enable_deadline:
                self.trip("enable timeout", now, motor=key)
            if (
                self.real
                and self.phase != "running"
                and (m.enabled or self.phase == "parking")
                and now - m.last_feedback > WATCHDOG
            ):
                self.trip("feedback timeout", now, motor=key)
            if (
                self.motion_limits
                and m.enabled
                and now - m.last_command > WATCHDOG
                and not m.stale
            ):
                self.event("watchdog hold", motor=key)
                m.stale = True
                m.last_sent = -math.inf
        if self.phase == "releasing":
            if not self.recovery_ready(now):
                self.trip("release interrupted", now)
            elif all(
                min(m.target.position, m.state.position) >= self.limits[6][1] - REST_TOL
                for m in (self.motors[0, 7], self.motors[1, 7])
            ):
                self.phase = "holding"
                self.event("grippers open", phase=self.phase)
        parking = self.phase == "parking"
        releasing = self.phase == "releasing"
        if self.protective_hold:
            # Snapshot once. Never walk a hold target along with a sagging arm.
            self.protective_hold = False
            for key, m in self.motors.items():
                if m.enabled:
                    yield key[0], self.hold(key, now, m.state.position)
            return
        if parking and (
            not any(m.enabled for m in self.motors.values())
            or all(self.at_rest(b, now) for b in range(2))
        ):
            self.phase = "disable"
        for key, m in self.motors.items():
            b, i = key
            if self.phase == "disable":
                m.enabled = False
                m.enable_deadline = None
                m.off_confirmed = False
                yield b, request(STOP, i, m.host)
            elif not m.enabled:
                continue
            elif (parking or releasing) and self.phase not in ("parking", "releasing"):
                return
            elif (parking or (releasing and i == 7)) and now - self.changed >= 0.1:
                # Do not advance blindly if a drive stops reporting or following.
                if (self.real and now - m.last_feedback > WATCHDOG) or abs(
                    m.state.position - m.target.position
                ) > 0.08:
                    yield b, self.hold(key, now)
                    continue
                destination = (
                    self.limits[6][1]
                    if releasing
                    else max(self.limits[i - 1][0], self.layout.rest[i - 1])
                )
                delta = destination - m.target.position
                p = m.target.position + min(0.002, max(-0.002, delta))
                self.targets[b][i - 1] = p
                if self.violation(self.targets):
                    self.targets[b][i - 1] = m.target.position
                    self.event(
                        "release path blocked" if releasing else "park path blocked",
                        motor=key,
                    )
                yield b, self.hold(key, now, self.targets[b][i - 1])
            elif (self.phase != "running" or m.stale) and (
                now - m.last_sent >= 0.02 or m.last_sent <= self.changed
            ):
                yield b, self.hold(key, now)
        if self.phase == "disable":
            self.phase = "confirming" if self.real else "stopped"
            self.event("disable requested" if self.real else "disabled")
