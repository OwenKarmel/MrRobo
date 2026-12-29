"""Table-frame kinematics. Lengths in metres, angles in radians.

Joint frames from Seeed-Projects/reBotArm_control_py 8e185f12,
urdf/RS/urdf/ReBot_Arm_RS.urdf. The last capsule encloses both fingers.
"""

import math
from dataclasses import dataclass
from functools import lru_cache

import numpy as np

# Recorded b601rs calibration. J2/J3 drive targets stay 0.02 rad off the stops.
MOTOR_LIMITS = (
    (-2.53, 2.4832),
    (0.02, 2.96),
    (0.02, 3.14),
    (-1.39, 1.5699),
    (-1.5676, 1.57),
    (-1.5595, 1.57),
    (0.0, 4.71),
)
OFFSETS = (-0.0468, 0.0, 0.0, -0.0001, 0.0024, 0.0105)
# Simulated jaw commands span the permitted travel in normalized units.
LIMITS = tuple(
    (round(lo - o, 6), round(hi - o, 6)) for (lo, hi), o in zip(MOTOR_LIMITS, OFFSETS)
) + ((0.0, 1.0),)

ZERO_REST = (0.0,) * 7
# Recorded B601-RS closed-jaw sensor deadband. Command limits stay unchanged.
CLOSED_DEADBAND = 0.1


ORIGINS = (
    (-0.00034283, -0.00098683, 0.075),
    (0.020343, 0.027237, 0.07),
    (-0.236, 0, 0),
    (0.228, -0.072746, 0.0045),
    (0.087, -0.048, -0.03075),
    (0.0365, 0, 0.048),
    (0, 0, 0.16621),
)


@dataclass(frozen=True)
class BenchLayout:
    """Base transforms and supported motor rest for a physical pair."""

    bases: tuple = ((0, 0.30, 0), (0, -0.30, 0))
    yaw: tuple = (0, 0)
    rest: tuple = ZERO_REST

    @lru_cache(maxsize=64)
    def points(self, bus, angles):
        # Store rotation as three column vectors. All active axes are local +/-Z.
        c, s = math.cos(self.yaw[bus]), math.sin(self.yaw[bus])
        x, y, z = (c, s, 0), (-s, c, 0), (0, 0, 1)
        p = self.bases[bus]
        points = []
        for j, (a, b, d) in enumerate(ORIGINS):
            p = tuple(p[k] + a * x[k] + b * y[k] + d * z[k] for k in range(3))
            points.append(p)
            if j == 6:
                break
            if j in (1, 4):
                y, z = tuple(-v for v in z), y
            elif j == 5:
                x, z = tuple(-v for v in z), x
            angle = angles[j] if j == 1 else -angles[j]
            c, s = math.cos(angle), math.sin(angle)
            x, y = (
                tuple(c * u + s * v for u, v in zip(x, y)),
                tuple(c * v - s * u for u, v in zip(x, y)),
            )
        return tuple(points)


@dataclass(frozen=True)
class Layout(BenchLayout):
    """Simulated table with workspace and link geometry."""

    rest: tuple = (0, 1.55, 1.1, -0.2, 0, 0, 0.8)
    low: tuple = (0.02, -0.62, 0.07)
    high: tuple = (0.62, 0.62, 0.64)
    radii: tuple = (0.04, 0.035, 0.035, 0.03, 0.025, 0.06)

    def table_collision(self, link, a, b, radius):
        return min(a[2], b[2]) < radius

    def violation(self, left, right, *, collisions=True):
        arms = []
        for bus, q in enumerate((left, right)):
            pts = self.points(bus, tuple(q[:6]))
            if any(p < lo or p > hi for p, lo, hi in zip(pts[-1], self.low, self.high)):
                return "workspace"
            if not collisions:
                continue
            links = list(zip(pts, pts[1:], self.radii))
            for j, (a, b, r) in enumerate(links):
                if self.table_collision(j, a, b, r):
                    return "table"
                for c, d, t in links[: max(0, j - 2 if j == 5 else j - 1)] + arms:
                    if overlaps(a, b, c, d, r + t):
                        return (
                            "self collision"
                            if (c, d, t) not in arms
                            else "arm collision"
                        )
            arms.extend(links)
        return None


def overlaps(a, b, c, d, r):
    for i in range(3):
        if (
            min(a[i], b[i]) > max(c[i], d[i]) + r
            or min(c[i], d[i]) > max(a[i], b[i]) + r
        ):
            return False
    # Quadratic on the unit square. Test the interior minimum and all four edges.
    a, b, c, d = map(np.asarray, (a, b, c, d))
    u, v, w = b - a, d - c, a - c
    A, B, C, D, E = u @ u, u @ v, v @ v, u @ w, v @ w

    def clip(x):
        return min(1, max(0, x))

    pairs = [
        (0, clip(E / C)),
        (1, clip((E + B) / C)),
        (clip(-D / A), 0),
        (clip((B - D) / A), 1),
    ]
    det = A * C - B * B
    if det > 1e-16:
        s, t = (B * E - C * D) / det, (A * E - B * D) / det
        if 0 <= s <= 1 and 0 <= t <= 1:
            pairs.append((s, t))
    for s, t in pairs:
        diff = w + s * u - t * v
        if diff @ diff < r * r:
            return True
    return False
