"""Pure-numpy pose helpers. Quaternions are XYZW, matching Arena's root-relative IK commands."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

TCP_OFFSET_IN_HAND = np.array([0.0, 0.0, 0.107])
"""Tool-centre point in the panda_hand frame; equals the IK action's body_offset."""


def to_np(value) -> np.ndarray:
    """Convert a torch tensor, warp array or array-like to a float64 numpy array."""
    if hasattr(value, "detach"):
        value = value.detach().cpu().numpy()
    elif hasattr(value, "numpy") and not isinstance(value, np.ndarray):
        value = value.numpy()
    return np.asarray(value, dtype=np.float64)


def quat_mul(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    ax, ay, az, aw = a
    bx, by, bz, bw = b
    return np.array(
        [
            aw * bx + ax * bw + ay * bz - az * by,
            aw * by - ax * bz + ay * bw + az * bx,
            aw * bz + ax * by - ay * bx + az * bw,
            aw * bw - ax * bx - ay * by - az * bz,
        ]
    )


def quat_conj(q: np.ndarray) -> np.ndarray:
    return np.array([-q[0], -q[1], -q[2], q[3]])


def quat_rotate(q: np.ndarray, v: np.ndarray) -> np.ndarray:
    qv = np.array([v[0], v[1], v[2], 0.0])
    return quat_mul(quat_mul(q, qv), quat_conj(q))[:3]


def quat_from_yaw(yaw: float) -> np.ndarray:
    return np.array([0.0, 0.0, np.sin(yaw / 2.0), np.cos(yaw / 2.0)])


def yaw_of(q: np.ndarray) -> float:
    """Heading of a quaternion's x axis projected on the base XY plane."""
    x_axis = quat_rotate(q, np.array([1.0, 0.0, 0.0]))
    return float(np.arctan2(x_axis[1], x_axis[0]))


def wrap_angle(a: float) -> float:
    return float((a + np.pi) % (2 * np.pi) - np.pi)


def world_to_root(
    pos_w: np.ndarray, quat_w: np.ndarray | None, root_pos_w: np.ndarray, root_quat_w: np.ndarray
) -> tuple[np.ndarray, np.ndarray | None]:
    """Express a world pose in the robot root frame."""
    inv = quat_conj(root_quat_w)
    pos_r = quat_rotate(inv, pos_w - root_pos_w)
    quat_r = None if quat_w is None else quat_mul(inv, quat_w)
    return pos_r, quat_r


def tcp_from_hand(hand_pos: np.ndarray, hand_quat: np.ndarray) -> np.ndarray:
    return hand_pos + quat_rotate(hand_quat, TCP_OFFSET_IN_HAND)


def target_quat(start_quat_r: np.ndarray, yaw: float) -> np.ndarray:
    """Start orientation turned by ``yaw`` about the base z axis (yaw 0 = start orientation)."""
    q = quat_mul(quat_from_yaw(yaw), start_quat_r)
    return q / np.linalg.norm(q)


def quat_to_axis_angle(q: np.ndarray) -> np.ndarray:
    """Rotation vector (axis * angle) of an XYZW quaternion, shortest way round."""
    q = np.asarray(q, dtype=np.float64)
    q = q / np.linalg.norm(q)
    if q[3] < 0:
        q = -q
    s = float(np.linalg.norm(q[:3]))
    if s < 1e-9:
        return 2.0 * q[:3]
    angle = 2.0 * np.arctan2(s, q[3])
    return q[:3] / s * angle


def quat_to_matrix(q: np.ndarray) -> np.ndarray:
    """3x3 rotation matrix of an XYZW quaternion."""
    x, y, z, w = np.asarray(q, dtype=np.float64) / np.linalg.norm(q)
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ]
    )


def heading(v: np.ndarray) -> float:
    """Heading of a vector's projection on the base XY plane."""
    return float(np.arctan2(v[1], v[0]))


@dataclass(frozen=True)
class Box:
    """An object's local-frame bounds ``[lo, hi]`` placed at its live pose ``(pos, quat)``."""

    pos: np.ndarray
    quat: np.ndarray
    lo: np.ndarray
    hi: np.ndarray

    def center(self) -> np.ndarray:
        return self.pos + quat_to_matrix(self.quat) @ (0.5 * (self.lo + self.hi))

    def contains(self, point: np.ndarray, margin: float = 0.0) -> bool:
        local = quat_to_matrix(self.quat).T @ (np.asarray(point, dtype=np.float64) - self.pos)
        return bool(np.all(local >= self.lo - margin) and np.all(local <= self.hi + margin))
