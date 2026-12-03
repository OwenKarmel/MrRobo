"""Top-down grasp planning on an object's surface points. Pure numpy.

The embodiment samples each object's mesh surface once, in the object's rigid-body frame, and
moves the samples with the live pose. :func:`plan_grasp` then picks where and how to close a
parallel-jaw gripper: it cuts a thin slice through the middle of the object's footprint across its
long horizontal axis, and closes the fingers across that slice. This handles assets whose origin
is far from their geometry (YCB/RoboLab meshes often have the origin at a corner or below the
mesh) and elongated or curved objects (banana, marker) whose bounding-box centre is off the body.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from mrrobo.embodiments.geometry import wrap_angle

SLICE_HALF = 0.01
"""Half-thickness of the slice the fingers close on (m)."""
GRASP_DEPTH = 0.035
"""How far below the object's top the TCP goes on a tall object: the finger pads span about the
last 2 cm above the TCP, and the palm hits the top much deeper than ~5 cm."""
TIP_CLEARANCE = 0.012
"""Minimum height of the TCP above the object's lowest point (keeps fingertips off the table)."""
MAX_OPENING = 0.08
"""Franka Hand: largest opening between the fingers (m)."""


@dataclass(frozen=True)
class GraspTarget:
    center: np.ndarray
    """TCP position for the grasp (robot base frame)."""
    closing_heading: float
    """Heading of the direction the fingers close along (rad, base frame)."""
    width: float
    """Object width along the closing direction at the grasp (m)."""
    top: float
    bottom: float

    @property
    def feasible(self) -> bool:
        return self.width < MAX_OPENING - 0.005

    def gripper_yaw(self, finger_heading: float) -> float:
        """Yaw command (relative to the start orientation) that aligns the fingers with the cut.

        ``finger_heading`` is the heading of the finger axis at yaw 0. Parallel jaws are symmetric,
        so the result is folded into [-pi/2, pi/2].
        """
        return fold_half_turn(self.closing_heading - finger_heading)


def fold_half_turn(angle: float) -> float:
    yaw = wrap_angle(angle)
    if yaw > np.pi / 2:
        yaw -= np.pi
    elif yaw < -np.pi / 2:
        yaw += np.pi
    return yaw


def sample_mesh_surface(
    points: np.ndarray, counts: np.ndarray, indices: np.ndarray, n: int, rng: np.random.Generator
) -> np.ndarray:
    """Area-weighted samples on a polygon mesh (USD ``faceVertexCounts``/``faceVertexIndices``).

    Vertices alone are too sparse on low-poly assets (a box has eight), so a slice through the
    middle would be empty. Polygons are fan-triangulated.
    """
    points = np.asarray(points, dtype=np.float64)
    tris = []
    start = 0
    for count in np.asarray(counts, dtype=np.int64):
        face = indices[start:start + count]
        for k in range(1, count - 1):
            tris.append((face[0], face[k], face[k + 1]))
        start += count
    if not tris:
        return points.copy()
    t = np.asarray(tris, dtype=np.int64)
    a, b, c = points[t[:, 0]], points[t[:, 1]], points[t[:, 2]]
    area = 0.5 * np.linalg.norm(np.cross(b - a, c - a), axis=1)
    if area.sum() <= 0:
        return points.copy()
    pick = rng.choice(len(t), size=n, p=area / area.sum())
    u, v = rng.random(n), rng.random(n)
    flip = u + v > 1
    u[flip], v[flip] = 1 - u[flip], 1 - v[flip]
    return a[pick] + u[:, None] * (b[pick] - a[pick]) + v[:, None] * (c[pick] - a[pick])


def _long_axis(xy: np.ndarray) -> np.ndarray:
    centered = xy - xy.mean(axis=0)
    _, vecs = np.linalg.eigh(centered.T @ centered)
    return vecs[:, -1]


def plan_grasp(points: np.ndarray) -> GraspTarget:
    """Grasp across the middle of the object's long horizontal axis, from above.

    ``points`` are surface samples in the robot base frame. The slice is centred on the midpoint of
    the footprint's extent along the long axis (not the vertex mean, which falls outside a curved
    banana). If that slice is too wide for the hand, closing along the long axis is tried instead.
    """
    pts = np.asarray(points, dtype=np.float64)
    xy = pts[:, :2]
    long_axis = _long_axis(xy)
    across = np.array([-long_axis[1], long_axis[0]])
    best: GraspTarget | None = None
    for cut_axis, close_axis in ((long_axis, across), (across, long_axis)):
        along = xy @ cut_axis
        mid = 0.5 * (along.min() + along.max())
        band = np.abs(along - mid) < SLICE_HALF
        if band.sum() < 3:
            band = np.argsort(np.abs(along - mid))[: max(3, len(pts) // 50)]
        sl = pts[band]
        side = sl[:, :2] @ close_axis
        width = float(side.max() - side.min())
        top, bottom = float(sl[:, 2].max()), float(sl[:, 2].min())
        z = max(min(0.5 * (top + bottom), top - GRASP_DEPTH), bottom + TIP_CLEARANCE)
        xy_c = mid * cut_axis + 0.5 * (side.max() + side.min()) * close_axis
        target = GraspTarget(
            center=np.array([xy_c[0], xy_c[1], z]),
            closing_heading=float(np.arctan2(close_axis[1], close_axis[0])),
            width=width,
            top=float(pts[:, 2].max()),
            bottom=float(pts[:, 2].min()),
        )
        if target.feasible:
            return target
        if best is None or target.width < best.width:
            best = target
    assert best is not None
    return best


def footprint(points: np.ndarray) -> tuple[np.ndarray, float]:
    """Centre of the axis-aligned footprint (x, y) and the top z: where to release above a receptacle."""
    pts = np.asarray(points, dtype=np.float64)
    lo, hi = pts.min(axis=0), pts.max(axis=0)
    return 0.5 * (lo[:2] + hi[:2]), float(hi[2])
