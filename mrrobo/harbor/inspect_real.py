"""Attended containerized Inspect worker, with Rigd as sole owner of both CAN links."""

import fcntl
import os
import select
import shutil
import signal
import struct
import subprocess
import sys
from pathlib import Path

import numpy as np

from mrrobo.harbor.bench_devices import check_ports, devices, validate
from mrrobo.harbor.physical_stack import stack
from mrrobo.harbor.physical_tasks import inspect_scene
from mrrobo.rebot.control import commands
from mrrobo.rebot.physical import STATE, TARGET
from mrrobo.rigd.__main__ import check_physical, config
from mrrobo.rigd.geometry import MOTOR_LIMITS
from mrrobo.rigd.protocol import ENABLE, request
from mrrobo.rigd.runtime import Buses
from mrrobo.rigd.safety import STARTUP
from mrrobo.rigd.server import Server


def preflight():
    if os.getenv("RIG_OPERATOR_PRESENT") != "yes" or not os.getenv("RIG_ADMIN_TOKEN"):
        raise ValueError(
            "Set RIG_OPERATOR_PRESENT=yes and RIG_ADMIN_TOKEN for attended use"
        )
    path = os.getenv("RIG_CALIBRATION")
    layout, _ = config(
        Path(path) if path else None,
        True,
        bench_defaults=os.getenv("RIG_BENCH_PRESET") == "confirmed",
    )
    return layout, *check_devices()


def check_devices():
    links, cameras = devices()
    validate(links, cameras)
    check_ports(links)
    check_physical(links)
    for tool in ("ffmpeg", "v4l2-ctl"):
        if not shutil.which(
            tool,
            path=str(Path(sys.executable).parent) + os.pathsep + os.getenv("PATH", ""),
        ):
            raise ValueError(f"Install {tool} for camera capture")
    return links, cameras


class BenchBuses(Buses):
    def send(self, physical, b, frame):
        # The local worker receives measured poses only, never raw CAN replies.
        if physical:
            super().send(True, b, frame)


class InspectServer(Server):
    """Poll a private sequenced socket without blocking feedback or operator commands."""

    next_tick = 0
    mask = 0
    initialized = False
    worker = None
    channel = None

    def advance(self, ep, now):
        ep.advance(now)
        if ep.result:
            self.shutdown = True
        if ep.guard.phase in STARTUP and not ep.ending:
            return
        if ep.ending or ep.ended or ep.guard.phase != "running":
            if self.worker is not None and self.worker.poll() is None:
                self.worker.terminate()
            return
        if self.worker is None:
            if not self.ready(ep, now):
                return
            self.worker = self.launch_worker()
        if self.worker.poll() is not None or now > 600:
            ep.end()
            return
        if now < self.next_tick:
            return
        self.next_tick = now + 0.01
        try:
            self.control(ep, now)
        except (OSError, ValueError, struct.error) as exc:
            ep.event("Inspect worker stopped", error=str(exc))
            ep.end()

    def control(self, ep, now):
        g = ep.guard
        if (
            not self.ready(ep, now)
            or ep.start + now - min(ep.cameras.last_frame.values()) > 1
        ):
            if self.initialized or now > 15:
                raise TimeoutError("missing camera or motor feedback")
            return
        if self.channel is None:
            try:
                self.channel, _ = self.listener.accept()
            except BlockingIOError:
                if now > 25:
                    raise TimeoutError("Inspect worker did not connect")
                return
            self.channel.setblocking(False)
        try:
            packet = self.channel.recv(TARGET.size + 1)
        except BlockingIOError:
            packet = None
        if packet == b"":
            ep.end()
            return
        if packet is not None:
            mask, *values = TARGET.unpack(packet)
            if (
                mask > 3
                or mask & self.mask != self.mask
                or not np.isfinite(values).all()
            ):
                raise ValueError("invalid arm request")
            if not self.initialized:
                if mask or not all(g.at_rest(b, now) for b in range(2)):
                    raise ValueError("expected both arms at rest")
                self.goals = np.array(g.measured, dtype=float)
                self.initialized = True
            goals = np.reshape(values, (2, 7))
            for b, goal in enumerate(goals):
                if mask & (1 << b) and not all(
                    lo <= v <= hi for v, (lo, hi) in zip(goal, MOTOR_LIMITS)
                ):
                    raise ValueError("joint target outside calibration")
            for b, goal in enumerate(goals):
                if not mask & (1 << b):
                    continue
                if not self.mask & (1 << b):
                    for i in range(1, 8):
                        ep.receive(False, b, request(ENABLE, i).pack(), now)
                        if not g.motors[b, i].enabled:
                            raise ValueError("enable refused")
                # Authorize only one bounded increment per Inspect step. Never
                # continue a trajectory while the model is thinking.
                current = np.array(g.targets[b], dtype=float)
                delta = goal - current
                self.goals[b] = np.clip(
                    current + np.clip(delta, -0.05, 0.05), *zip(*MOTOR_LIMITS)
                )
            self.mask = mask
            self.channel.send(STATE.pack(*np.ravel(g.measured)))
        for b in range(2):
            if self.mask & (1 << b) and all(
                g.motors[b, i].state.mode == 2 for i in range(1, 8)
            ):
                for frame in commands(self.goals[b], g.measured[b], real=True):
                    ep.receive(False, b, frame.pack(), now)


def launch(task, root):
    spec = inspect_scene(task)
    layout, links, cameras = preflight()
    console = int(os.environ["RIG_CONSOLE_PID"])
    if console != os.getppid() or not os.getenv("RIG_CONTROL_DIR"):
        raise ValueError("launch from the attending console")
    pidfd = os.pidfd_open(console)
    poll = select.poll()
    poll.register(pidfd, select.POLLIN)
    token = os.environ.pop("RIG_ADMIN_TOKEN").encode()
    signing = os.environ.pop("RIG_HMAC_KEY", "").encode()
    os.environ.pop("RIG_COLLECT_DIR", None)
    with open("/run/lock/rigd-real.lock", "a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        control = Path(os.environ["RIG_CONTROL_DIR"])

        def cancelled():
            if (control / "cancel-start").exists():
                (control / "not-started").touch(mode=0o600)
                return True
            return bool(poll.poll(0))

        with stack(root, spec, layout, cancelled) as listener:
            if cancelled():
                raise RuntimeError("Console closed during Inspect startup")
            server = InspectServer(
                "127.0.0.1",
                7400,
                token,
                backend="real",
                motion_limits=True,
                startup_park=True,
                task=task.name,
                layout=layout,
                signing=signing,
                inputs=cameras,
                root=Path(os.getenv("RIG_LOG", "runs/rigd")),
                camera_dir=root / "bench" / "frames",
                buses=BenchBuses((), links),
            )
            server.operator_alive = lambda: not poll.poll(0)
            server.listener = listener
            for sig in (signal.SIGINT, signal.SIGTERM):
                signal.signal(sig, lambda *_: setattr(server, "shutdown", True))

            def launch_worker():
                return subprocess.Popen(
                    [sys.executable, "-m", "mrrobo.harbor.physical_stack", str(root)],
                    env={
                        k: v
                        for k, v in os.environ.items()
                        if k in ("PATH", "HOME", "LANG", "MRROBO_BASE_URL")
                    },
                )

            server.launch_worker = launch_worker
            try:
                server.run()
            finally:
                if server.worker is not None:
                    if server.worker.poll() is None:
                        server.worker.kill()
                    server.worker.wait()
                if server.channel is not None:
                    server.channel.close()
                os.close(pidfd)
