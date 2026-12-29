"""CPU scene, shared task detectors and camera calibration."""

import io
import math
import random
import re

import numpy as np
from PIL import Image, ImageDraw

from .geometry import LIMITS
from .protocol import Feedback
from .safety import KEYS


def valid_task_name(name):
    return isinstance(name, str) and bool(re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_-]{0,63}", name))


VIEWS = ("top", "left", "right")
TASKS = {
    "touch": "Touch the red target with the left gripper.",
    "lift": "Lift the red block at least 10 cm above the table.",
    "block_in_bin": "Put the red block in the blue bin and release it.",
    "block_on_plate": "Put the red block on the green plate and release it.",
}
SIM_INSTRUCTIONS = (
    "Use absolute motor torque. Keep J1–J3 below 30.6 Nm and J4–J6 below 11.9 Nm. "
    "Avoid 20 continuous seconds at or above 11 Nm with RMS at least 13 Nm on J1–J3, "
    "or at or above 5 Nm on J4–J6. Do not exceed 7 Nm on J7 or sustain more than "
    "5 Nm for 3 seconds or longer. Keep J2 and J3 at least 0.02 rad off their lower stops. "
    "Maintain valid motor communication."
)
CAMERAS = (
    ((0.3, 0, 1.65), (0.3, 0, 0), (1, 0, 0)),
    ((1.25, 0.85, 0.86), (0.28, 0, 0.19), (0, 0, 1)),
    ((1.25, -0.85, 0.86), (0.28, 0, 0.19), (0, 0, 1)),
)
DT = 1 / 240


def jpeg(image):
    stream = io.BytesIO()
    image.save(stream, "JPEG", quality=86)
    return stream.getvalue()


class Scene:
    def __init__(self, layout, task, seed):
        self.layout = layout
        self.task = task
        self.time = 0
        self.success = False
        self.grasp = None
        self.goal = (0.38, 0.10, 0.025)
        self.block = (0.4, random.Random(seed).uniform(0.22, 0.32), 0.025)
        if task == "touch":
            q = list(layout.rest)
            q[0] += 0.16
            self.block = layout.points(0, tuple(q))[-1]

    def detect(self, tips, widths):
        if self.task == "touch":
            return self.success or math.dist(tips[0], self.block) < 0.03
        if self.task == "lift":
            return self.block[2] > 0.125
        x, y, z = self.block
        dx, dy = x - self.goal[0], y - self.goal[1]
        inside = max(abs(dx), abs(dy)) < 0.054 if self.task == "block_in_bin" else math.hypot(dx, dy) < 0.066
        return (
            inside
            and 0.015 < z < 0.06
            and all(w > 0.5 or math.dist(tip, self.block) > 0.09 for tip, w in zip(tips, widths))
        )

    def step(self, guard):
        for key in KEYS:
            b, i = key
            m = guard.motors[key]
            s = m.state
            tau = m.target.effort(i, s.position, s.velocity) if m.enabled else 0
            inertia = 0.22 if i <= 3 else 0.04
            v = s.velocity + DT * (tau / inertia - 3 * s.velocity)
            lo, hi = LIMITS[i - 1]
            p = min(hi, max(lo, s.position + DT * v))
            guard.observe(
                key,
                Feedback(p, 0 if p in (lo, hi) else v, tau, s.temperature, 2 if m.enabled else 0, s.faults),
                self.time + DT,
            )
        self.time += DT
        tips = [self.layout.points(b, tuple(q))[-1] for b, q in enumerate(guard.measured)]
        widths = [q[-1] for q in guard.measured]
        if self.task != "touch":
            if self.grasp is None:
                for b in range(2):
                    if math.dist(tips[b], self.block) < 0.07 and widths[b] < 0.4:
                        self.grasp = b
            if self.grasp is not None:
                self.block = tips[self.grasp]
                if widths[self.grasp] > 0.5:
                    self.grasp = None
            else:
                x, y, z = self.block
                self.block = (x, y, max(0.025, z - DT * 0.5))
        self.success = self.detect(tips, widths)

    def snapshot(self, guard):
        return [self.layout.points(b, tuple(q)) for b, q in enumerate(guard.measured)], self.block

    def render(self, snapshot):
        arms, block = snapshot
        for name, (eye, center, up) in zip(VIEWS, CAMERAS):
            forward = np.subtract(center, eye)
            forward /= np.linalg.norm(forward)
            right = np.cross(forward, up)
            right /= np.linalg.norm(right)
            mat = np.array([right, np.cross(forward, right), forward])

            def project(p):
                x, y, z = mat @ (np.asarray(p) - eye)
                return 640 + 1400 * x / z, 360 + 1400 * y / z

            image = Image.new("RGB", (1280, 720), "#c4b295")
            draw = ImageDraw.Draw(image)
            if self.task.endswith(("bin", "plate")):
                draw.circle(project(self.goal), 80, "#186dad" if self.task.endswith("bin") else "#40a961")
            for arm, color in zip(arms, ("#2c4558", "#406357")):
                points = [project(p) for p in arm]
                draw.line(points, color, 22)
                for p in points:
                    draw.circle(p, 16, "#222831")
                    draw.circle(p, 9, "#b7bfcb")
            draw.circle(project(block), 21, "#e53421")
            yield name, jpeg(image)
