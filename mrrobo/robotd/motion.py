"""Trajectories for ``go``, ``grip`` and ``joints``: minimum-jerk profiles sampled at the control rate.

A minimum-jerk profile starts and stops with zero velocity and acceleration, so the arm does not
jerk at either end. Its peak speed is 1.875 times the average, so a move asked to go at ``speed``
takes ``1.875 * distance / speed``: ``speed`` is the peak, never exceeded.

Rotations are absolute (fixed reference): a yaw-only arm interpolates its yaw directly; a 6-D arm
interpolates along the shortest rotation between the two orientations (slerp). Angles use the URDF
convention, fixed axes X then Y then Z: ``R = Rz(yaw) @ Ry(pitch) @ Rx(roll)``.
"""

from __future__ import annotations

import math
import time
from collections.abc import Sequence

import numpy as np

PEAK_OVER_MEAN = 1.875
"""Peak speed of a minimum-jerk profile over its mean speed."""


def min_jerk(s: np.ndarray | float) -> np.ndarray | float:
    """Position fraction at time fraction ``s`` in [0, 1]."""
    s = np.clip(s, 0.0, 1.0)
    return 10 * s**3 - 15 * s**4 + 6 * s**5


# --------------------------------------------------------------------------- rotations


def rpy_to_matrix(roll: float, pitch: float, yaw: float) -> np.ndarray:
    cr, sr, cp, sp, cy, sy = math.cos(roll), math.sin(roll), math.cos(pitch), math.sin(pitch), math.cos(yaw), math.sin(yaw)
    return np.array([
        [cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
        [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
        [-sp, cp * sr, cp * cr],
    ])


def matrix_to_rpy(m: np.ndarray) -> np.ndarray:
    pitch = math.asin(float(np.clip(-m[2, 0], -1.0, 1.0)))
    if abs(m[2, 0]) < 1 - 1e-9:
        roll = math.atan2(m[2, 1], m[2, 2])
        yaw = math.atan2(m[1, 0], m[0, 0])
    else:  # gimbal lock: only roll - yaw (or roll + yaw) is defined; put it all in yaw
        roll = 0.0
        yaw = math.atan2(-m[0, 1], m[1, 1])
    return np.array([roll, pitch, yaw])


def matrix_to_quat(m: np.ndarray) -> np.ndarray:
    """``[w, x, y, z]``."""
    t = np.trace(m)
    if t > 0:
        s = math.sqrt(t + 1.0) * 2
        q = [0.25 * s, (m[2, 1] - m[1, 2]) / s, (m[0, 2] - m[2, 0]) / s, (m[1, 0] - m[0, 1]) / s]
    elif m[0, 0] > m[1, 1] and m[0, 0] > m[2, 2]:
        s = math.sqrt(1.0 + m[0, 0] - m[1, 1] - m[2, 2]) * 2
        q = [(m[2, 1] - m[1, 2]) / s, 0.25 * s, (m[0, 1] + m[1, 0]) / s, (m[0, 2] + m[2, 0]) / s]
    elif m[1, 1] > m[2, 2]:
        s = math.sqrt(1.0 + m[1, 1] - m[0, 0] - m[2, 2]) * 2
        q = [(m[0, 2] - m[2, 0]) / s, (m[0, 1] + m[1, 0]) / s, 0.25 * s, (m[1, 2] + m[2, 1]) / s]
    else:
        s = math.sqrt(1.0 + m[2, 2] - m[0, 0] - m[1, 1]) * 2
        q = [(m[1, 0] - m[0, 1]) / s, (m[0, 2] + m[2, 0]) / s, (m[1, 2] + m[2, 1]) / s, 0.25 * s]
    q = np.asarray(q)
    return q / np.linalg.norm(q)


def quat_to_matrix(q: np.ndarray) -> np.ndarray:
    w, x, y, z = q / np.linalg.norm(q)
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ])


def slerp(q0: np.ndarray, q1: np.ndarray, t: float) -> np.ndarray:
    dot = float(np.dot(q0, q1))
    if dot < 0:
        q1, dot = -q1, -dot
    if dot > 0.9995:
        q = q0 + t * (q1 - q0)
        return q / np.linalg.norm(q)
    theta = math.acos(dot)
    return (math.sin((1 - t) * theta) * q0 + math.sin(t * theta) * q1) / math.sin(theta)


def rotation_angle(m0: np.ndarray, m1: np.ndarray) -> float:
    """Angle (rad) of the rotation taking ``m0`` to ``m1``."""
    return math.acos(float(np.clip((np.trace(m0.T @ m1) - 1) / 2, -1.0, 1.0)))


def rotation_error(current: np.ndarray, target: np.ndarray) -> np.ndarray:
    """Axis-angle vector (rad) of ``target @ current.T``, in the shared frame."""
    r = target @ current.T
    angle = rotation_angle(np.eye(3), r)
    if angle < 1e-9:
        return np.zeros(3)
    axis = np.array([r[2, 1] - r[1, 2], r[0, 2] - r[2, 0], r[1, 0] - r[0, 1]])
    norm = np.linalg.norm(axis)
    if norm < 1e-9:  # angle near pi: take the axis from the symmetric part
        w, v = np.linalg.eigh((r + r.T) / 2)
        axis = v[:, int(np.argmax(w))]
        return axis * angle
    return axis / norm * angle


# --------------------------------------------------------------------------- poses


def pose_rotation(labels: Sequence[str], pose: np.ndarray) -> np.ndarray:
    """Rotation matrix of a pose over ``labels`` (angles not listed are 0)."""
    angles = {k: float(v) for k, v in zip(labels, pose) if k in ("roll", "pitch", "yaw")}
    return rpy_to_matrix(angles.get("roll", 0.0), angles.get("pitch", 0.0), angles.get("yaw", 0.0))


def pose_distance(labels: Sequence[str], a: np.ndarray, b: np.ndarray) -> tuple[float, float]:
    """Translation (m) and rotation (rad) between two poses."""
    lin = float(np.linalg.norm(np.asarray(a[:3]) - np.asarray(b[:3])))
    if tuple(labels[3:]) == ("yaw",):
        ang = abs(float(a[3] - b[3]))
    elif len(labels) > 3:
        ang = rotation_angle(pose_rotation(labels, a), pose_rotation(labels, b))
    else:
        ang = 0.0
    return lin, ang


def interpolate_pose(labels: Sequence[str], start: np.ndarray, goal: np.ndarray, f: float) -> np.ndarray:
    out = start + (goal - start) * f
    if len(labels) > 4 or (len(labels) == 4 and labels[3] != "yaw"):
        q = slerp(matrix_to_quat(pose_rotation(labels, start)), matrix_to_quat(pose_rotation(labels, goal)), f)
        rpy = matrix_to_rpy(quat_to_matrix(q))
        # Keep each angle on the branch nearest the straight-line value so angles do not jump by 2 pi.
        for i, name in enumerate(labels[3:], start=3):
            v = rpy[("roll", "pitch", "yaw").index(name)]
            out[i] = v + 2 * math.pi * round((out[i] - v) / (2 * math.pi))
    return out


def move_steps(duration_s: float, hz: float) -> int:
    return max(1, math.ceil(duration_s * hz - 1e-9))


def pose_duration(labels: Sequence[str], start: np.ndarray, goal: np.ndarray, speed: float, angular_speed: float) -> float:
    lin, ang = pose_distance(labels, start, goal)
    return PEAK_OVER_MEAN * max(lin / speed, ang / angular_speed)


def profile(n: int) -> np.ndarray:
    """Position fractions for ``n`` steps, ending exactly at 1."""
    return np.asarray(min_jerk(np.arange(1, n + 1) / n), dtype=np.float64)


class Rate:
    """Sleeps so successive :meth:`sleep` calls are ``1/hz`` apart (for hardware)."""

    def __init__(self, hz: float) -> None:
        self.period = 1.0 / hz
        self.next = time.monotonic() + self.period
        self.overruns = 0

    def sleep(self) -> None:
        now = time.monotonic()
        if now < self.next:
            time.sleep(self.next - now)
            self.next += self.period
        else:  # late: count it and restart the schedule rather than bursting to catch up
            self.overruns += 1
            self.next = now + self.period
