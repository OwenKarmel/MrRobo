"""Scripted Rigd client for simulated RoboLab tasks.

The client takes a public task name, RGB camera and two virtual CAN buses.
It never loads the scene specification, simulator or episode records.
"""

import argparse
import json
import math
import socket
import subprocess
import time
from dataclasses import replace
from pathlib import Path

import numpy as np

from mrrobo.rigd.protocol import ENABLE, STATUS, Feedback, Frame, request

from .calibration import LAYOUT
from .control import OPEN, SHUT, choose_arm, commands, inverse, pose
from .vision import TASKS, Table, plan


class MotorBus:
    """Request one reply per enabled motor. Never send to a hardware interface."""

    def __init__(self, name):
        link = json.loads(
            subprocess.check_output(["ip", "-details", "-json", "link", "show", name])
        )[0]
        if link["linkinfo"]["info_kind"] != "vcan":
            raise ValueError("scripted ReBot policies require a simulated vcan bus")
        self.sock = socket.socket(socket.PF_CAN, socket.SOCK_RAW, socket.CAN_RAW)
        self.sock.bind((name,))
        self.sock.settimeout(0.1)

    def exchange(self, frames):
        pending = set()
        for frame in frames:
            pending.add(frame.dest)
            self.sock.send(frame.pack())
        angles = np.empty(7)
        deadline = time.monotonic() + 0.1
        while pending:
            if time.monotonic() > deadline:
                raise TimeoutError("no fresh motor feedback")
            reply = Frame.unpack(self.sock.recv(16))
            if (
                reply.kind != STATUS
                or reply.dest != 0xFD
                or reply.source not in pending
            ):
                continue
            state = Feedback.decode(reply)
            if state.faults or state.mode != 2 or not math.isfinite(state.position):
                raise RuntimeError(f"motor {reply.source} is not ready")
            angles[reply.source - 1] = state.position
            pending.remove(reply.source)
        return angles


class Driver:
    """Follow coordinated joint ramps, throttling on actual motor lag during slow renders."""

    def __init__(self, buses):
        self.buses = buses
        self.q = np.array([LAYOUT.rest] * 2)
        self.active = {}
        self.payload = [0.0, 0.0]

    def enable(self, b):
        if b not in self.active:
            self.q[b] = self.buses[b].exchange(request(ENABLE, i) for i in range(1, 8))
            self.active[b] = self.q[b].copy()

    def tick(self):
        start = time.monotonic()
        for b, goal in self.active.items():
            self.q[b] = self.buses[b].exchange(
                commands(goal, self.q[b], self.payload[b])
            )
        time.sleep(max(0.0, start + 0.01 - time.monotonic()))

    def hold(self, seconds):
        end = time.monotonic() + seconds
        while time.monotonic() < end:
            self.tick()

    def ramp(self, b, target, speed=0.65, settle=0.28):
        self.enable(b)
        start = self.active[b].copy()
        delta = target - start
        distance = np.max(np.abs(delta))
        travel = 0.0
        last = time.monotonic()
        timeout = last + 5 + distance * 12
        while travel < distance:
            now = time.monotonic()
            if now > timeout:
                raise TimeoutError(f"arm {b} stopped following the joint ramp")
            # Jaw contact is expected. Do not wait for a loaded jaw to read zero.
            lag = np.max(np.abs(self.q[b, :6] - self.active[b][:6]))
            if lag < 0.065:
                travel = min(distance, travel + min(0.02, now - last) * speed)
                self.active[b] = start + delta * (travel / distance)
            last = now
            self.tick()
        if not settle:
            return
        # A new CAN reply can still describe the previous render batch.
        # Wait for the actual approach and release to finish before continuing.
        end = time.monotonic() + 5.0
        while np.max(np.abs(self.q[b, :6] - target[:6])) > 0.025 or (
            target[6] == OPEN and self.q[b, 6] < 0.87
        ):
            self.tick()
            if time.monotonic() > end:
                break
        self.hold(settle)

    def move(self, b, xyz, heading, closed, speed=0.65):
        targets = waypoints(b, self.active.get(b, self.q[b]), xyz, heading, closed)
        for target in targets[:-1]:
            self.ramp(b, target, speed, settle=0.0)
        self.ramp(b, targets[-1], speed)
        measured = pose(b, self.q[b])
        print(
            "left" if b == 0 else "right",
            "TCP",
            measured[:3].round(3),
            "opening",
            round(self.q[b, 6], 3),
            flush=True,
        )
        if np.linalg.norm(measured[:3] - xyz) > 0.05:
            raise RuntimeError("target outside tracking tolerance")

    def grip(self, b, closed):
        if not closed:
            self.payload[b] = 0.0
        goal = self.active[b].copy()
        goal[6] = SHUT if closed else OPEN
        self.ramp(b, goal, speed=0.8, settle=0.32)

    def execute(self, job, b):
        pick, place = job.pick, job.place
        hover = (*pick[:2], job.clearance)
        above = (*place[:2], job.clearance)
        self.move(b, hover, job.heading, False)
        self.move(b, pick, job.heading, False, 0.44)
        if job.name in ("white_bottle", "ranch"):
            # A narrow cap can slip between the pads as the shoulder settles.
            # Wait for feedback at the wider body before closing the fingers.
            end = time.monotonic() + 2.0
            while pose(b, self.q[b])[2] > pick[2] + 0.004 and time.monotonic() < end:
                self.tick()
        self.grip(b, True)
        if job.name == "coffee_pot" and self.q[b, 6] > 0.065:
            # The heavy pot deflects the elbow at full extension. Compensate
            # for its estimated weight while lifting, then unload at release.
            self.payload[b] = 0.45
        self.move(b, hover, job.heading, True, 0.42)
        if self.q[b, 6] < 0.065:
            self.grip(b, False)
            return False
        self.move(b, above, job.heading, True, 0.52)
        self.move(b, place, job.heading, True, 0.44)
        self.grip(b, False)
        self.hold(0.6)
        return True


def overhead(directory=None):
    import cv2

    cam = None
    try:
        if directory is None:
            cam = cv2.VideoCapture("/dev/video0", cv2.CAP_V4L2)
            cam.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
            cam.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
            cam.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
        # The camera can publish black frames while the renderer starts.
        deadline = time.monotonic() + 3.0
        while time.monotonic() < deadline:
            if cam is None:
                image = cv2.imread(str(directory / "top.jpg"))
            else:
                _, image = cam.read()
            if image is not None and image.shape == (720, 1280, 3) and image.std() >= 2:
                return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            time.sleep(0.05)
    finally:
        if cam is not None:
            cam.release()
    raise ValueError("expected a live 1280x720 overhead frame")


def waypoints(b, start, xyz, heading, closed):
    """Keep vertical approaches straight. A long joint ramp bows away from the base."""
    current = pose(b, start)
    count = 1
    if np.linalg.norm(current[:2] - xyz[:2]) < 0.002:
        count = max(1, math.ceil(abs(current[2] - xyz[2]) / 0.038))
    result = []
    for point in np.linspace(current[:3], xyz, count + 1)[1:]:
        start = inverse(b, (*point, heading, float(closed)), start)
        result.append(start)
    return result


def approach(job, b):
    # At long reach the wrist tilts. Close perpendicular to the arm so
    # both fingertips clear a wide rim together.
    dx, dy = np.subtract(job.pick[:2], LAYOUT.bases[b][:2])
    if job.name in ("pumpkin", "coffee_pot") and math.hypot(dx, dy) > 0.45:
        return replace(job, heading=math.atan2(dy, dx) + math.pi / 2)
    if job.name == "bbq" and math.hypot(dx, dy) > 0.40:
        # Pinch the wider body when there is room. Near a red bowl, stay
        # above the rim and grasp across the cap to clear the neighbour.
        height = 0.148 if job.heading == math.pi / 2 else 0.11
        job = replace(job, pick=(*job.pick[:2], height))
    if job.name in ("bbq", "juice", "macaroni", "soup", "clamp", "utility_jug"):
        # These bins have room to shift the drop toward the carrying shoulder.
        # Leave space along x for other packs. A high far-side hover can be
        # outside the workspace even though the release itself is reachable.
        x, y, z = job.place
        bx, by, _ = LAYOUT.bases[b]
        reach = math.hypot(x - bx, y - by)
        if reach > 0.61:
            inset = min(0.060, reach - 0.61)
            x -= min(0.025, inset * (x - bx) / reach)
            y -= inset * (y - by) / reach
            job = replace(job, place=(x, y, z))
    if job.name == "onion":
        # A long, tilted reach can push a round object sideways with the low
        # finger. Align the jaws across the reach and release just over the plate.
        x, y, _ = job.place
        dx, dy = np.subtract((x, y), LAYOUT.bases[b][:2])
        return replace(
            job, heading=math.atan2(dy, dx) + math.pi / 2, place=(x, y, 0.070)
        )
    return job


def route(jobs):
    """Check reach and swept link clearance before enabling either motor."""
    joints = np.array([LAYOUT.rest] * 2)
    result = []
    previous = None
    for job in jobs:
        best = choose_arm(job.pick, job.place)
        if job.name == "tuna":
            # Keep the wrist upright at both ends in the crowded pantry.
            best = min(
                range(2),
                key=lambda b: max(
                    math.dist(pos[:2], LAYOUT.bases[b][:2])
                    for pos in (job.pick, job.place)
                ),
            )
        for b in (best, 1 - best):
            candidate = approach(job, b)
            state = joints.copy()
            try:
                if previous is not None and previous != b:
                    check_ramp(state, previous, np.asarray(LAYOUT.rest))
                for pos in (candidate.pick, candidate.place):
                    hover = (*pos[:2], candidate.clearance)
                    for point in (hover, pos, hover):
                        for q in waypoints(
                            b, state[b], point, candidate.heading, False
                        ):
                            check_ramp(state, b, q)
            except ValueError:
                continue
            result.append((b, candidate))
            previous, joints = b, state
            break
        else:
            raise ValueError(f"neither arm can safely transfer {job.name}")
    return result


def check_ramp(state, b, target):
    steps = max(1, math.ceil(np.max(np.abs(state[b] - target)) / 0.025))
    for q in np.linspace(state[b].copy(), target, steps + 1):
        state[b] = q
        violation = LAYOUT.violation(*state)
        if violation:
            raise ValueError(violation)


def clear_rim(driver, b, job, direction):
    """Nudge the bin above the lid, then park to clear the camera."""
    state = np.array([LAYOUT.rest] * 2)
    start = np.array(job.pick[:2])
    end = start + 0.084 * direction
    path = [(*start, job.clearance)]
    path.extend((*p, 0.087) for p in np.linspace(start, end, 6))
    path.append((*end, job.clearance))
    ramps = []
    for point in path:
        for q in waypoints(b, state[b], point, job.heading, True):
            check_ramp(state, b, q)
            ramps.append((q, 0.24 if point[2] < job.clearance else 0.55))
    check_ramp(state, b, np.asarray(LAYOUT.rest))
    for q, speed in ramps:
        driver.ramp(b, q, speed, settle=0.0)
    driver.ramp(b, np.asarray(LAYOUT.rest), settle=0.6)


def run(task, rgb, driver, camera_dir=None):
    transfers = route(plan(task, rgb))
    b, first = transfers[0]
    if first.name == "raisin":
        direction = Table(rgb).blocked_side(first)
        if direction is not None:
            clear_rim(driver, b, first, direction)
            transfers = route(plan(task, overhead(camera_dir)))
    for i, (b, job) in enumerate(transfers):
        print(job, flush=True)
        if not driver.execute(job, b):
            raise RuntimeError(f"empty gripper after lifting {job.name}")
        driver.move(b, (*job.place[:2], job.clearance), job.heading, False)
        if i + 1 < len(transfers) and transfers[i + 1][0] != b:
            driver.ramp(b, np.array(LAYOUT.rest))
    # Allow the contents to settle and the last placement to register.
    slow_to_settle = ("onion", "orange", "apple", "lizard", "mustard", "bbq", "cube")
    driver.hold(7.0 if transfers[-1][1].name in slow_to_settle else 3.0)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("task", choices=TASKS)
    p.add_argument(
        "--camera-dir", type=Path, help="local simulated camera stream instead of V4L2"
    )
    p.add_argument(
        "--preview", action="store_true", help="print a plan without opening CAN"
    )
    args = p.parse_args(argv)
    started = time.monotonic()
    if args.task == "mouse_on_keyboard" and not args.preview:
        # A mouse initially on its side rolls after the first camera frame.
        time.sleep(2.0)
    rgb = overhead(args.camera_dir)
    if args.preview:
        for b, job in route(plan(args.task, rgb)):
            print("left" if b == 0 else "right", job)
        return
    buses = []
    try:
        for name in ("can0", "can1"):
            buses.append(MotorBus(name))
        run(args.task, rgb, Driver(buses), args.camera_dir)
    finally:
        for bus in buses:
            bus.sock.close()
    elapsed = time.monotonic() - started
    print(
        json.dumps(
            {"task": args.task, "seconds": elapsed, "three_times_seconds": 3 * elapsed}
        )
    )


if __name__ == "__main__":
    main()
