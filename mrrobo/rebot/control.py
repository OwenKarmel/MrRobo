"""B601-RS motion primitives using only motor feedback and URDF geometry."""

import math
from math import atan2, cos, hypot, pi, sin

import numpy as np

from mrrobo.rigd.geometry import LIMITS
from mrrobo.rigd.protocol import Control

from .calibration import LAYOUT

PAD = 0.020  # reported TCP is the pad centre, 20 mm behind the physical tips
OPEN = 0.98
SHUT = 0.025


def pose(bus, q, *, layout=LAYOUT):
    pts = layout.points(bus, tuple(q[:6]))
    tcp = np.asarray(pts[-1]) + (np.subtract(pts[-2], pts[-1]) * (PAD / 0.16621))
    yaw = layout.yaw[bus] - q[0] - pi / 2 + q[5]
    return np.array([*tcp, (yaw + pi) % (2 * pi) - pi, float(q[6] < 0.76)])


def equivalent(angle, previous):
    return min(
        (angle + k * pi for k in range(-4, 5) if LIMITS[5][0] + 0.015 <= angle + k * pi <= LIMITS[5][1] - 0.015),
        key=lambda v: abs(v - previous),
    )


def inverse(bus, target, previous, *, layout=LAYOUT):
    """Solve shoulder, elbow and wrist in the radial plane. Tilt only at long reach."""
    x, y, z, heading, closed = target
    bx, by, bz = layout.bases[bus]
    yaw = layout.yaw[bus]
    dx = x - bx + 0.00034283 * cos(yaw) - 0.00098683 * sin(yaw)
    dy = y - by + 0.00034283 * sin(yaw) + 0.00098683 * cos(yaw)
    radius = hypot(dx, dy)
    phi = atan2(dy, dx) - math.asin(min(1.0, 0.000987 / max(0.001, radius)))
    swivel = layout.yaw[bus] - phi
    roll = equivalent(heading - phi + pi / 2, previous[5])
    forearm = hypot(0.228, 0.072746)
    tool = 0.087 + 0.0365 + 0.16621 - PAD
    for degree in range(90, 14, -1):
        pitch = math.radians(degree)
        r = radius - 0.020343 - tool * cos(pitch)
        h = z - bz - 0.145 + tool * sin(pitch)
        length = hypot(r, h)
        if not 0.015 < length < 0.463:
            continue
        angle = atan2(h, r)
        shoulder = (
            pi
            - angle
            - math.acos((length**2 + 0.236**2 - forearm**2) / (2 * length * 0.236))
        )
        beta = angle - math.acos(
            (length**2 + forearm**2 - 0.236**2) / (2 * length * forearm)
        )
        elbow = shoulder + beta - atan2(0.072746, 0.228)
        wrist = shoulder - elbow - pitch
        if abs(wrist) > 1.43:  # leave room for deflection while carrying a load
            continue
        q = (swivel, shoulder, elbow, wrist, 0.0, roll, SHUT if closed >= 0.5 else OPEN)
        if all(lo + 0.015 <= a <= hi - 0.015 for a, (lo, hi) in zip(q, LIMITS)):
            return np.array(q)
    raise ValueError(f"unreachable by arm {bus}: {np.round(target, 3)}")


def choose_arm(pick, place):
    """Prefer an arm with a near-vertical approach and enough reach for both endpoints."""

    def cost(bus):
        total = 0
        for xyz, weight in ((pick, 2), (place, 1)):
            if xyz is None:
                continue
            total += weight * math.dist(xyz[:2], LAYOUT.bases[bus][:2])
            try:
                inverse(bus, (*xyz, 0, 0), LAYOUT.rest)
            except ValueError:
                total += 10 * weight
        return total

    return min(range(2), key=cost)


def gravity(q, payload=0.0):
    """Static moments of the RS links from URDF masses and local centres of mass.

    Joint 5 is held at zero for planar grasps. The two fingers have equal mass.
    """
    a = q[1]
    b = a - q[2]
    c = b - q[3]
    elbow = -0.236 * cos(a)
    wrist = elbow + 0.228 * cos(b) + 0.072746 * sin(b)
    hand = wrist + 0.1235 * cos(c)
    m2 = 1.9641 * (-0.064634 * cos(a) - 0.020292 * sin(a))
    m3 = 1.0273 * (elbow + 0.086521 * cos(b) + 0.039829 * sin(b))
    m4 = 0.6781 * (wrist + 0.037956 * cos(c) + 0.031245 * sin(c))
    m5 = 0.5341 * (wrist + 0.080812 * cos(c) + 0.009951 * sin(c))
    m6 = 0.1 * (hand + 0.004348 * cos(c))
    grip = 0.4678 * (hand + 0.058653 * cos(c)) + 0.1118 * (hand + 0.0954 * cos(c))
    # A carried mass acts approximately at the pad centre. The caller
    # supplies an estimate only after the fingers contact a load.
    pad = hand + (0.16621 - PAD) * cos(c)
    distal = m4 + m5 + m6 + grip + payload * pad
    mass = 0.6781 + 0.5341 + 0.1 + 0.4678 + 0.1118 + payload
    return (
        0.0,
        -9.81 * (m2 + m3 + distal),
        9.81 * (m3 + distal - (mass + 1.0273) * elbow),
        9.81 * (distal - mass * wrist),
        0.0,
        0.0,
        0.0,
    )


def commands(goal, measured, payload=0.0, *, real=False):
    """MIT frames for a bounded impedance servo, with compliant jaw contact."""
    from mrrobo.rigd.limits import simulation_pose

    joints = simulation_pose(measured) if real else measured
    for i, (target, current, torque) in enumerate(
        zip(goal, measured, gravity(joints, payload)), 1
    ):
        kp, kd = (145.0, 7.8) if i <= 3 else (48.0, 2.4)
        if i == 7:
            kp, kd = 14.0, 0.12
        ff = max(-8.95, min(8.95, torque))
        target += (torque - ff) / kp
        p = max(current - 0.105, min(current + 0.105, target))
        yield Control(p, 0.0, kp, kd, ff).encode(i)
