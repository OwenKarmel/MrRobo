"""SocketCAN bridge. Only the owner thread touches the buses and simulator."""

import collections
import heapq
import math
import os
import selectors
import socket
import struct
import time

from .cameras import Cameras
from .geometry import Layout
from .protocol import (
    AUTO_STATUS,
    ENABLE,
    FAULT,
    MIT,
    MODELS,
    READ,
    SCAN,
    SIGNATURE,
    STATUS,
    Feedback,
    Frame,
    emulate,
    request,
)
from .record import Recorder
from .safety import STARTUP, Guard
from .scene import DT, Scene
from .wire import allowed


class Buses:
    def __init__(self, agent, physical=(), *, virtual=None):
        if virtual is not None and (physical or len(agent) != 2 or len(virtual) != 2):
            raise ValueError("pre-bound channels are for two virtual buses only")
        names = (*agent, *physical)
        if len(set(names)) != len(names):
            raise ValueError("agent and physical buses must be distinct")
        self.poll = selectors.DefaultSelector()
        self.channels = {}
        try:
            for real, interfaces in enumerate((agent, physical)):
                for b, dev in enumerate(interfaces):
                    sock = virtual[b] if virtual is not None else socket.socket(
                        socket.PF_CAN, socket.SOCK_RAW, socket.CAN_RAW
                    )
                    self.channels[real, b] = sock
                    if virtual is None:
                        sock.bind((dev,))
                    sock.setblocking(False)
                    self.poll.register(sock, selectors.EVENT_READ, (real, b))
        except Exception:
            self.close()
            raise

    def send(self, physical, b, f):
        self.channels[physical, b].send(f.pack())

    def close(self):
        self.poll.close()
        for sock in self.channels.values():
            sock.close()


class Episode:
    def __init__(
        self,
        buses,
        root,
        task=None,
        seed=0,
        backend="fake",
        layout=Layout(),
        outputs=(),
        inputs=(),
        signing=None,
        limit=None,
        latency=0.0003,
        isaac=None,
        camera_dir=None,
        wall_limit=None,
        mjpeg_devices=False,
        startup_park=False,
        motion_limits=False,
    ):
        self.buses = buses
        self.backend = backend
        self.real = backend == "real"
        if task is None:
            task = "physical" if self.real else "touch"
        self.task = task
        self.seed = seed
        self.limit = limit
        self.wall_limit = wall_limit
        self.latency = latency
        self.events = collections.deque(maxlen=256)
        self.guard = Guard(self.event, layout, self.real, motion_limits=motion_limits)
        if self.real and startup_park:
            self.guard.phase = "preflight"
        self.pending = []
        self.disconnected = set()
        self.trigger = None
        self.probe_index = 0
        self.free = [0.0, 0.0]
        self.next_camera = self.next_probe = 0
        self.result = None
        self.operator_ended = False
        self.ever_enabled = False
        self.ending = False
        self.ended = False
        self.scene = None if self.real else isaac or Scene(layout, task, seed)
        self.record = Recorder(root, signing)
        self.record.put(
            "start",
            dict(
                seed=seed,
                task=task,
                backend=backend,
                harbor=os.getenv("HARBOR_VERSION"),
                episode=self.record.path.name,
            ),
        )
        try:
            self.cameras = Cameras(self.record, self.scene, outputs, inputs, camera_dir, mjpeg_devices)
        except Exception:
            self.record.close()
            raise
        self.start = time.monotonic()

    def event(self, reason, **context):
        if self.trigger:
            context.setdefault("bus", self.trigger[0])
            context.setdefault("frame", self.trigger[1].dump())
        item = dict(reason=reason, **context)
        self.events.append(item)
        self.record.put("safety", item)

    def receive(self, physical, b, raw, now):
        if self.ended:
            return
        if b not in (0, 1):
            self.event("invalid bus", bus=b)
            return
        try:
            f = Frame.unpack(raw)
        except ValueError:
            self.event("malformed CAN", bus=b, raw=raw.hex(), physical=physical)
            if physical and self.real:
                self.guard.trip("invalid feedback", now, bus=b)
            return
        if physical:
            self.reply(b, f, now)
            return
        if self.guard.phase != "running":
            return
        self.record.put("can", "in", b, f)
        if self.record.error:
            self.guard.trip("recorder failed", now, "estop")
            return
        if not self.real and self.free[b] - now > 0.1:
            self.event("bus saturated", bus=b, frame=f.dump())
            return
        if f.kind == SCAN and f.dest == 255 and not self.real and not any(f.data) and f.id >> 16 == 0:
            for i in MODELS:
                out = self.guard.filter(b, request(SCAN, i, f.source), now)
                if out:
                    self.transmit(b, out, now)
            return
        out = self.guard.filter(b, f, now)
        if out:
            self.transmit(b, out, now)

    def transmit(self, b, f, now, *, probe=False):
        # Check every path, including watchdog holds, shutdown and preflight.
        if not allowed(b, f, probe=probe, real=self.real, motion_limits=self.guard.motion_limits):
            self.event("invalid outgoing command", bus=b, frame=f.dump())
            self.guard.trip("invalid outgoing command", now, "estop")
            return
        self.record.put("can", "tx", b, f)
        if self.real:
            if f.kind == ENABLE:
                self.ever_enabled = True
            try:
                self.buses.send(True, b, f)
            except OSError as exc:
                self.event("physical write failed", bus=b, frame=f.dump(), error=str(exc))
                self.guard.trip("bus failure", now, "estop")
                if self.guard.phase == "disable":
                    raise
        else:
            m = self.guard.motors[b, f.dest]
            if f.kind == ENABLE:
                m.state.mode = 2
            elif not m.enabled:
                m.state.mode = 0
                m.state.torque = 0
            reply = emulate(b, f, m.state, m.host if f.kind == MIT else f.source)
            # One request + one reply, approximately 140 bits each at 1 Mbps.
            stamp = max(now + self.latency, self.free[b] + 0.00028)
            self.free[b] = stamp
            heapq.heappush(self.pending, (stamp, b, reply))
            if m.state.faults:
                heapq.heappush(
                    self.pending,
                    (stamp + 0.00014, b, request(FAULT, m.host, f.dest, struct.pack("<Q", m.state.faults))),
                )

    def reply(self, b, f, now):
        self.record.put("can", "rx", b, f)
        key = (b, f.source)
        self.trigger = (b, f)
        if self.real and key in self.guard.motors:
            if f.kind == AUTO_STATUS or (f.kind == STATUS and not f.data.startswith(SIGNATURE)):
                state = Feedback.decode(f)
                if state.mode == 2:
                    self.ever_enabled = True
                if self.guard.phase in ("confirming", "settling"):
                    self.guard.motors[key].off_confirmed = state.mode == 0 and not state.faults
                self.guard.observe(key, state, now)
            elif f.kind == FAULT and any(f.data):
                self.guard.protect(key, "motor fault report", now)
            elif f.kind == READ and f.data[:4] == bytes.fromhex("05700000") and not (f.id & 0xFF0000):
                m = self.guard.motors[key]
                m.mit_confirmed = now if f.data[4] == 0 else -math.inf
                if m.enabled and f.data[4] != 0:
                    self.guard.trip("unexpected mode", now)
            elif f.kind == READ and f.data[:4] == b"\x19\x70\0\0" and not (f.id & 0xFF0000):
                p = struct.unpack("<f", f.data[4:])[0]
                if not self.guard.motors[key].enabled:
                    self.guard.observe(key, Feedback(p), now)
        self.trigger = None
        # Host 0xFC is reserved for rigd's own preflight reads. main may
        # not exist yet, and SDKs should never consume these probe replies.
        if self.real and f.kind == READ and f.dest == 0xFC:
            return
        if self.guard.phase == "running" and b not in self.disconnected:
            try:
                self.buses.send(False, b, f)
            except OSError:
                if not self.real:
                    raise
                self.disconnect(b, now)
                return
            self.record.put("can", "out", b, f)

    def disconnect(self, b, now):
        # Harbor can destroy main's network namespace before /end arrives.
        self.disconnected.add(b)
        if self.guard.phase == "running":
            self.event("agent bus lost", bus=b)
            self.end()

    def advance(self, now):
        if self.ended:
            return
        if self.record.error:
            self.guard.trip("recorder failed", now, "estop")
            self.ending = True
        if (
            self.real
            and self.cameras.sources
            and now > 5
            and time.monotonic() - min(self.cameras.last_frame.values()) > 1
        ):
            self.guard.trip("camera stalled", now, "estop")
        if self.cameras.error:
            self.guard.trip("camera failure", now, "estop")
            if not self.real:
                raise RuntimeError("camera failed") from self.cameras.error
        if self.scene and self.guard.termination:
            self.finish()
            return
        if self.backend == "sim":
            self.scene.advance(self.guard, self.cameras, now)
        elif self.scene:
            # Limit catch-up work so a slow renderer cannot starve CAN or admin.
            for _ in range(8):
                if self.scene.time + DT > now:
                    break
                self.scene.step(self.guard)
                if self.guard.protective_hold:
                    break
            if self.scene.time >= self.next_camera:
                self.cameras.submit(self.guard)
                self.next_camera += 1 / 30
        elif now >= self.next_probe and self.guard.phase != "stopped":
            # Stagger reads to leave room for control frames in the TX queue.
            self.next_probe = now + 0.002
            motor = self.probe_index % 7 + 1
            register = 0x7005 if self.probe_index < 7 else 0x7019
            self.probe_index = (self.probe_index + 1) % 14
            for bus in range(2):
                if not self.guard.motors[bus, motor].enabled:
                    frame = request(READ, motor, 0xFC, register.to_bytes(8, "little"))
                    self.transmit(bus, frame, now, probe=True)
        if self.scene and self.guard.termination:
            self.finish()
            return
        if self.scene and (
            (self.limit and self.scene.time >= self.limit) or (self.wall_limit and now >= self.wall_limit)
        ):
            self.end()
            return
        if self.guard.phase in STARTUP:
            self.guard.startup_ready = (
                len(self.cameras.ready) == 3
                and time.monotonic() - min(self.cameras.last_frame.values()) < 1
            )
        for b, f in self.guard.tick(now):
            if f is not None:
                self.transmit(b, f, now)
        while self.pending and self.pending[0][0] <= now:
            _, b, reply = heapq.heappop(self.pending)
            self.reply(b, reply, now)
        if self.guard.termination:
            self.ending = True
            if self.scene:
                self.finish()
                return
        if self.ending and self.guard.phase == "stopped":
            self.finish()

    def end(self):
        if self.ended or self.ending:
            return
        self.ending = True
        if self.real:
            if self.guard.phase in ("running", *STARTUP):
                if any(m.enabled for m in self.guard.motors.values()):
                    self.guard.phase = "holding"
                    self.guard.protective_hold = True
                else:
                    self.guard.phase = "stopped"
        else:
            self.finish()

    def finish(self):
        self.ended = True
        if self.backend == "sim" and self.scene.busy:
            self.scene.receive(self.guard, self.cameras, time.monotonic() - self.start)
        self.cameras.close()
        self.duration = time.monotonic() - self.start
        self.record.put(
            "end",
            {
                "seconds": self.duration,
                "phase": self.guard.phase,
                "sim_seconds": self.scene.time if self.scene else None,
            },
        )
        self.record.close()
        if self.scene:
            self.publish(self.scene.success)

    def publish(self, success):
        result = dict(
            episode=self.record.path.name,
            task=self.task,
            seed=self.seed,
            backend=self.backend,
            seconds=self.duration,
            # Physical success is the operator's judgment. Trips remain in episode.jsonl.
            reward=int(success and (self.real or self.guard.termination is None)),
        )
        self.record.publish(result)
        self.result = result
