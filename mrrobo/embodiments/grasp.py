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
CUT_OFFSETS = (0.0, 0.01, -0.01, 0.02, -0.02, 0.03, -0.03, 0.045, -0.045, 0.06, -0.06)
"""Offsets (m) from the centroid cut tried in order when a slice is too wide."""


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

    def fits(self, max_opening: float = MAX_OPENING) -> bool:
        return self.width < max_opening - 0.005

    @property
    def feasible(self) -> bool:
        return self.fits()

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
    points: np.ndarray, counts: np.ndarray, indices: np.ndarray, n: int, rng: np.random.Generator,
    *, density: float | None = None, max_n: int | None = None,
) -> np.ndarray:
    """Area-weighted samples on a polygon mesh (USD ``faceVertexCounts``/``faceVertexIndices``).

    Vertices alone are too sparse on low-poly assets (a box has eight), so a slice through the
    middle would be empty. Polygons are fan-triangulated. With ``density`` (samples per m^2), large
    meshes get more than ``n`` samples, up to ``max_n``.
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
    if density is not None:
        n = int(np.clip(area.sum() * density, n, max_n if max_n is not None else n))
    pick = rng.choice(len(t), size=n, p=area / area.sum())
    u, v = rng.random(n), rng.random(n)
    flip = u + v > 1
    u[flip], v[flip] = 1 - u[flip], 1 - v[flip]
    return a[pick] + u[:, None] * (b[pick] - a[pick]) + v[:, None] * (c[pick] - a[pick])


def _long_axis(xy: np.ndarray) -> np.ndarray:
    centered = xy - xy.mean(axis=0)
    _, vecs = np.linalg.eigh(centered.T @ centered)
    return vecs[:, -1]


def plan_grasp(points: np.ndarray, max_opening: float = MAX_OPENING, *, grasp_depth: float = GRASP_DEPTH,
               tip_clearance: float = TIP_CLEARANCE) -> GraspTarget:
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
        # Cut through the surface centroid (a proxy for the centre of mass, so a hammer is held near
        # its head rather than mid-handle), kept away from the very ends of the footprint. If that
        # slice is too wide, try cuts further along the axis (the narrow neck of a clamp).
        lo_a, hi_a = along.min(), along.max()
        margin = min(0.25 * (hi_a - lo_a), 0.03)
        centre = float(np.clip(along.mean(), lo_a + margin, hi_a - margin))
        for offset in CUT_OFFSETS:
            mid = centre + offset
            if not lo_a + margin <= mid <= hi_a - margin:
                continue
            band = np.abs(along - mid) < SLICE_HALF
            if band.sum() < 3:
                band = np.argsort(np.abs(along - mid))[: max(3, len(pts) // 50)]
            sl = pts[band]
            side = sl[:, :2] @ close_axis
            width = float(side.max() - side.min())
            top, bottom = float(sl[:, 2].max()), float(sl[:, 2].min())
            z = max(min(0.5 * (top + bottom), top - grasp_depth), bottom + tip_clearance)
            xy_c = mid * cut_axis + 0.5 * (side.max() + side.min()) * close_axis
            target = GraspTarget(
                center=np.array([xy_c[0], xy_c[1], z]),
                closing_heading=float(np.arctan2(close_axis[1], close_axis[0])),
                width=width,
                top=float(pts[:, 2].max()),
                bottom=float(pts[:, 2].min()),
            )
            if target.fits(max_opening):
                return target
            if best is None or target.width < best.width:
                best = target
    assert best is not None
    return best


def footprint(points: np.ndarray) -> tuple[np.ndarray, float]:
    """Centre of the axis-aligned footprint (x, y) and the top z: where to release above a receptacle."""
    # Min and max scan the full sample set along each coordinate. Keep
    # each column contiguous for NumPy's vectorized reduction.
    pts = np.asarray(points, dtype=np.float64, order="F")
    lo, hi = pts.min(axis=0), pts.max(axis=0)
    return 0.5 * (lo[:2] + hi[:2]), float(hi[2])


EDGE_SLAB = 0.03
"""Thickness of the top layer of the object considered for a rim/edge grasp (m)."""
EDGE_BIN = 0.005


def plan_edge_grasp(points: np.ndarray, toward_xy: np.ndarray, max_opening: float = MAX_OPENING, *,
                    grasp_depth: float = GRASP_DEPTH, tip_clearance: float = TIP_CLEARANCE,
                    directions: int = 24) -> GraspTarget | None:
    """Grasp the outer wall of an object too wide for the hand (bowl rim, bagel ring), from above.

    The fingers straddle the outermost band of material along a horizontal ray from the footprint
    centre and close along that ray. Only the top ``EDGE_SLAB`` of the object counts, so the sloped
    wall of a bowl reads as a thin rim. Rays pointing toward ``toward_xy`` (the robot) are preferred.
    """
    pts = np.asarray(points, dtype=np.float64)
    top = float(pts[:, 2].max())
    slab = pts[pts[:, 2] > top - EDGE_SLAB]
    centre = 0.5 * (pts[:, :2].min(axis=0) + pts[:, :2].max(axis=0))
    pref = np.asarray(toward_xy, dtype=np.float64) - centre
    pref = pref / (np.linalg.norm(pref) + 1e-9)
    candidates = []
    for k in range(directions):
        ang = 2 * np.pi * k / directions
        d = np.array([np.cos(ang), np.sin(ang)])
        perp = np.array([-d[1], d[0]])
        rel = slab[:, :2] - centre
        band = slab[(np.abs(rel @ perp) < SLICE_HALF) & (rel @ d > 0)]
        if len(band) < 3:
            continue
        s = (band[:, :2] - centre) @ d
        bins = np.floor(s / EDGE_BIN).astype(int)
        occupied = set(bins.tolist())
        hi = bins.max()
        lo = hi
        while lo - 1 in occupied or lo - 2 in occupied:  # allow a one-bin gap in the samples
            lo -= 1
        if lo * EDGE_BIN < 0.008:  # no hollow inside the wall: a solid object, not a rim
            continue
        inner, outer = lo * EDGE_BIN, s.max()
        width = float(outer - inner)
        if width > max_opening - 0.025:
            continue
        seg = band[(s >= inner - 1e-9)]
        seg_top, seg_bottom = float(seg[:, 2].max()), float(pts[:, 2].min())
        z = max(seg_top - grasp_depth, seg_bottom + tip_clearance)
        xy = centre + d * 0.5 * (inner + outer)
        target = GraspTarget(center=np.array([xy[0], xy[1], z]), closing_heading=float(np.arctan2(d[1], d[0])),
                             width=width, top=top, bottom=float(pts[:, 2].min()))
        candidates.append((-float(d @ pref), width, target))
    if not candidates:
        return None
    candidates.sort(key=lambda c: (round(c[0], 1), c[1]))
    return candidates[0][2]


def plan_cap_grasp(points: np.ndarray, max_opening: float = MAX_OPENING, *, tip_below_tcp: float = 0.02,
                   min_depth: float = 0.012, margin: float = 0.005) -> GraspTarget | None:
    """Grasp the upper part of a rounded object slightly too wide for the hand (a large pumpkin).

    Walks down the central slice from the top while the cross-section still fits between the open
    fingers and puts the fingertips at the lowest such height, so the open fingers never land on
    the object. The TCP (pad centre) sits ``tip_below_tcp`` above the fingertips.
    """
    pts = np.asarray(points, dtype=np.float64)
    xy = pts[:, :2]
    long_axis = _long_axis(xy)
    across = np.array([-long_axis[1], long_axis[0]])
    top, bottom = float(pts[:, 2].max()), float(pts[:, 2].min())
    best: GraspTarget | None = None
    for cut_axis, close_axis in ((long_axis, across), (across, long_axis)):
        along = xy @ cut_axis
        mid = 0.5 * (along.min() + along.max())
        sl = pts[np.abs(along - mid) < 2 * SLICE_HALF]
        if len(sl) < 10:
            continue
        side = sl[:, :2] @ close_axis
        tip_z, tip_width, tip_mid = None, 0.0, 0.0
        for z in np.arange(top - 0.004, bottom, -0.004):
            layer = np.abs(sl[:, 2] - z) < 0.004
            if layer.sum() < 2:
                continue
            w = float(side[layer].max() - side[layer].min())
            if w > max_opening - margin:
                break
            tip_z, tip_width = float(z), w
            tip_mid = 0.5 * float(side[layer].max() + side[layer].min())
        if tip_z is None or top - tip_z < min_depth:
            continue
        xy_c = mid * cut_axis + tip_mid * close_axis
        target = GraspTarget(center=np.array([xy_c[0], xy_c[1], tip_z + tip_below_tcp]),
                             closing_heading=float(np.arctan2(close_axis[1], close_axis[0])),
                             width=tip_width, top=top, bottom=bottom)
        if best is None or target.center[2] < best.center[2]:  # deeper is a firmer hold
            best = target
    return best


@dataclass(frozen=True)
class HandGeometry:
    """Parallel-jaw hand seen from above, in the frame of the closing axis (u) and finger width (v).

    Defaults approximate a Robotiq 2F-85: 85 mm between open pads, pads about 22 mm wide and
    37 mm long, fingertips ``tip_below_tcp`` below the pad centre, palm about ``palm_above_tip`` above the tips.
    """

    opening: float = 0.085
    finger_thickness: float = 0.010
    finger_width: float = 0.024
    tip_below_tcp: float = 0.02
    pad_length: float = 0.037
    palm_above_tip: float = 0.065
    palm_half: tuple[float, float] = (0.06, 0.035)


class HeightMap:
    """Max-z grids of the target object and of everything else around it, at ``cell`` resolution."""

    def __init__(self, obj: np.ndarray, others: np.ndarray, floor: float, margin: float = 0.14, cell: float = 0.004):
        self.cell, self.floor = cell, floor
        self.lo = obj[:, :2].min(axis=0) - margin
        hi = obj[:, :2].max(axis=0) + margin
        self.shape = tuple(np.ceil((hi - self.lo) / cell).astype(int) + 1)
        self.obj = self._fill(self._grid(obj, -np.inf, dilate=False))
        self.others = self._grid(others, floor, dilate=True)

    def _grid(self, pts: np.ndarray, default: float, dilate: bool) -> np.ndarray:
        grid = np.full(self.shape, default)
        if len(pts):
            idx = np.floor((pts[:, :2] - self.lo) / self.cell).astype(int)
            ok = np.all((idx >= 0) & (idx < np.array(self.shape)), axis=1)
            np.maximum.at(grid, (idx[ok, 0], idx[ok, 1]), pts[ok, 2])
        if dilate:  # sparse samples on large objects (bins) leave holes between them
            padded = np.pad(grid, 1, constant_values=default)
            grid = np.max([padded[i:i + self.shape[0], j:j + self.shape[1]] for i in range(3) for j in range(3)], axis=0)
        return grid

    def _fill(self, grid: np.ndarray) -> np.ndarray:
        """Fill empty cells enclosed by samples on two opposite sides (sparse sampling leaves gaps)
        without growing the object's outline."""
        padded = np.pad(grid, 1, constant_values=-np.inf)
        n0, n1 = self.shape

        def at(i: int, j: int) -> np.ndarray:
            return padded[1 + i:1 + i + n0, 1 + j:1 + j + n1]

        enclosed = np.zeros(self.shape, dtype=bool)
        value = np.full(self.shape, -np.inf)
        for (a, b), (c, d) in (((-1, 0), (1, 0)), ((0, -1), (0, 1)), ((-1, -1), (1, 1)), ((-1, 1), (1, -1))):
            pair = np.isfinite(at(a, b)) & np.isfinite(at(c, d))
            enclosed |= pair
            value = np.where(pair, np.maximum(value, np.maximum(at(a, b), at(c, d))), value)
        return np.where(np.isfinite(grid) | ~enclosed, grid, value)

    def lookup(self, grid: np.ndarray, xy: np.ndarray) -> np.ndarray:
        idx = np.floor((xy - self.lo) / self.cell).astype(int)
        idx = np.clip(idx, 0, np.array(self.shape) - 1)
        return grid[idx[..., 0], idx[..., 1]]


def _rect(u0: float, u1: float, v0: float, v1: float, nu: int, nv: int) -> np.ndarray:
    u, v = np.meshgrid(np.linspace(u0, u1, nu), np.linspace(v0, v1, nv), indexing="ij")
    return np.stack([u.ravel(), v.ravel()], axis=1)


def plan_topdown_grasp(obj: np.ndarray, others: np.ndarray, floor: float, hand: HandGeometry = HandGeometry(), *,
                       com_xy: np.ndarray | None = None, headings: int = 12, step: float = 0.006,
                       min_depth: float = 0.012) -> GraspTarget | None:
    """Best collision-aware top-down grasp on ``obj`` (surface samples) among neighbours ``others``.

    Every candidate (x, y, heading) puts the fingertips as low as the scene allows: just above
    whatever lies under either finger (the object itself, a neighbour, the table), and no lower than
    the palm allows for the material between the pads. A candidate needs ``min_depth`` of the
    object between the pads above the fingertips, and nothing but that object under the palm.
    Candidates near the centre of mass ``com_xy`` (default: the surface centroid) with deep contact score best, which
    covers plain objects, rims and rings (a finger drops into the hole of a bagel or the inside of a
    bowl), rounded objects a little wider than the hand (fingertips stay above the widest point),
    and objects standing close to others.
    """
    obj = np.asarray(obj, dtype=np.float64)
    others = np.asarray(others, dtype=np.float64).reshape(-1, 3)
    hm = HeightMap(obj, others, floor)
    h = 0.5 * hand.opening
    w = 0.5 * hand.finger_width
    fingers = np.r_[_rect(-h - hand.finger_thickness - 0.003, -h + 0.002, -w - 0.003, w + 0.003, 5, 5),
                    _rect(h - 0.002, h + hand.finger_thickness + 0.003, -w - 0.003, w + 0.003, 5, 5)]
    nu, nv = 29, 5
    gap = _rect(-h + 0.004, h - 0.004, -0.008, 0.008, nu, nv)
    palm = _rect(-hand.palm_half[0], hand.palm_half[0], -hand.palm_half[1], hand.palm_half[1], 9, 7)
    lo, hi = obj[:, :2].min(axis=0), obj[:, :2].max(axis=0)
    gx, gy = np.meshgrid(np.arange(lo[0], hi[0] + 1e-9, step), np.arange(lo[1], hi[1] + 1e-9, step), indexing="ij")
    centres = np.stack([gx.ravel(), gy.ravel()], axis=1)
    centroid = obj[:, :2].mean(axis=0) if com_xy is None else np.asarray(com_xy, dtype=np.float64)[:2]
    size = float(np.linalg.norm(hi - lo))
    top_all, bottom_all = float(obj[:, 2].max()), float(obj[:, 2].min())
    best, best_score = None, -np.inf
    for k in range(headings):
        theta = np.pi * k / headings
        c, s = np.cos(theta), np.sin(theta)
        rot = np.array([[c, -s], [s, c]])  # (u, v) -> (x, y)

        def sample(offsets: np.ndarray, grid: np.ndarray) -> np.ndarray:
            xy = centres[:, None, :] + (offsets @ rot.T)[None]
            return hm.lookup(grid, xy)

        under_fingers = np.maximum(sample(fingers, hm.obj), sample(fingers, hm.others)).max(axis=1)
        under_palm = np.maximum(sample(palm, hm.obj), sample(palm, hm.others)).max(axis=1)
        gap_obj = sample(gap, hm.obj)
        gap_top = gap_obj.max(axis=1)
        tip = np.maximum.reduce([under_fingers + 0.004, np.full(len(centres), floor + 0.003),
                                 under_palm - hand.palm_above_tip + 0.01])
        depth = np.minimum(gap_top - tip, hand.pad_length)
        # Antipodal check: the material the pads first touch must face them flat, across the
        # middle of the pad (a box corner squeezed at 45 degrees would slip out).
        material = (gap_obj >= tip[:, None] + 0.004).reshape(len(centres), nu, nv)
        cols = material.any(axis=2)
        first = np.argmax(cols, axis=1)
        last = nu - 1 - np.argmax(cols[:, ::-1], axis=1)
        rows = np.arange(len(centres))

        def flat(idx: np.ndarray, step_: int) -> np.ndarray:
            nxt = np.clip(idx + step_, 0, nu - 1)
            return material[rows, idx].all(axis=1) | material[rows, nxt].all(axis=1)

        antipodal = flat(first, 1) & flat(last, -1)
        needed = np.minimum(min_depth, 0.5 * (gap_top - floor))  # thin objects (a phone) need less
        ok = (depth >= needed) & np.isfinite(gap_top) & antipodal & cols.any(axis=1)
        if not ok.any():
            continue
        dist = np.linalg.norm(centres - centroid, axis=1)
        score = np.where(ok, 20.0 * np.minimum(depth, 0.03) - 6.0 * dist / max(size, 0.05) - 2.0 * dist, -np.inf)
        i = int(np.argmax(score))
        if score[i] > best_score:
            u = gap[:, 0].reshape(nu, nv)[:, 0]
            width = float(u[last[i]] - u[first[i]])
            best_score = score[i]
            best = GraspTarget(center=np.array([centres[i, 0], centres[i, 1], tip[i] + hand.tip_below_tcp]),
                               closing_heading=float(theta), width=width, top=top_all, bottom=bottom_all)
    return best


def principal_axis(points: np.ndarray) -> tuple[float, float, float]:
    """Heading of the long horizontal axis of ``points`` and the half-length and half-width along it."""
    xy = np.asarray(points, dtype=np.float64)[:, :2]
    axis = _long_axis(xy)
    across = np.array([-axis[1], axis[0]])
    a, b = xy @ axis, xy @ across
    return float(np.arctan2(axis[1], axis[0])), 0.5 * float(a.max() - a.min()), 0.5 * float(b.max() - b.min())
