"""Pick-and-place planning for the scripted oracle. Pure numpy.

It plans from privileged geometry: surface samples of the objects, world bounds of everything on
the tabletop, and each destination's local bounds at its live pose (the geometry Arena's
``object_on_destination`` success predicate tests).
:class:`~mrrobo.embodiments.oracle.OraclePolicy` uses it in the robot base frame through the
agent's 5-D ``move_to`` action; the planning here is frame-agnostic.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from functools import partial

import numpy as np

from mrrobo.embodiments.geometry import wrap_angle
from mrrobo.embodiments.grasp import (
    GraspTarget,
    HandGeometry,
    plan_cap_grasp,
    plan_edge_grasp,
    plan_grasp,
    plan_topdown_grasp,
)

MAX_OPENING = 0.085
GRASP_DEPTH = 0.03
TIP_CLEARANCE = 0.02
FINGERTIP_BELOW_TCP = 0.02
HAND = HandGeometry(opening=MAX_OPENING, tip_below_tcp=FINGERTIP_BELOW_TCP)
"""Robotiq 2F-85 seen from above."""
CLEARANCE = 0.05
"""Vertical clearance above every object (and below the held object) during transit (m)."""
RELEASE_GAP = 0.02
LAND_PENALTY = 5.0
"""Release-spot score lost per metre of :meth:`Receptacle.release_xy` penalty above the lowest spot."""
NEIGHBOUR_REACH = 0.2
"""Objects whose bounds come within this distance of the target's are grasp-collision candidates (m)."""

@dataclass(frozen=True)
class TrackedGoal:
    """One ``object_on_destination`` predicate of an Arena task and the subtask it completes."""

    subtask: int
    object: str
    destination: str


def goals_from_tracker(tracker) -> list[TrackedGoal]:
    """(object, destination) of every ``object_on_destination`` predicate, in subtask order."""
    from isaaclab_arena.tasks.predicates.spatial import object_on_destination

    goals = []
    for criteria in tracker.completion_criteria:
        for sequence in criteria.canonical_predicate_sequences.values():
            for predicate, _ in sequence:
                fn = getattr(predicate, "predicate", predicate)
                if isinstance(fn, partial) and fn.func is object_on_destination:
                    goals.append(TrackedGoal(criteria.parent_subtask_idx or 0, fn.keywords["object_cfg"].name,
                                             fn.keywords["destination_cfg"].name))
    assert goals, "no object_on_destination predicate in the task's completion criteria"
    return sorted(goals, key=lambda g: g.subtask)


Obstacle = tuple[str, np.ndarray, np.ndarray]
"""(name, lo, hi): an axis-aligned box in the planning frame."""


def choose_grasp(points: np.ndarray, neighbours: np.ndarray, floor: float, base_xy: np.ndarray,
                 com_xy: np.ndarray | None = None) -> tuple[GraspTarget, str]:
    """Collision-aware top-down grasp among ``neighbours``; simpler planners as fallbacks.

    Returns the grasp and the planner that produced it (for logs).
    """
    grasp = plan_topdown_grasp(points, neighbours, floor, HAND, com_xy=com_xy)
    if grasp is not None:
        return grasp, "top-down"
    grasp = plan_grasp(points, MAX_OPENING, grasp_depth=GRASP_DEPTH, tip_clearance=TIP_CLEARANCE)
    if grasp.fits(MAX_OPENING):
        return grasp, "slice"
    edge = plan_edge_grasp(points, base_xy, MAX_OPENING, grasp_depth=GRASP_DEPTH, tip_clearance=TIP_CLEARANCE)
    if edge is not None:
        return edge, "edge"
    cap = plan_cap_grasp(points, MAX_OPENING, tip_below_tcp=FINGERTIP_BELOW_TCP)
    if cap is not None:
        return cap, "cap"
    return grasp, "slice (too wide)"


def near(obstacles: list[Obstacle], points: np.ndarray, reach: float = NEIGHBOUR_REACH) -> list[str]:
    """Names of the obstacles whose footprint comes within ``reach`` of ``points``' footprint."""
    lo, hi = points[:, :2].min(axis=0), points[:, :2].max(axis=0)
    return [name for name, olo, ohi in obstacles
            if np.all(olo[:2] < hi + reach) and np.all(ohi[:2] > lo - reach)]


def path_top(a_xy, b_xy, obstacles: list[Obstacle], floor: float, margin: float,
             exclude: set[str] = frozenset()) -> float:
    """Highest obstacle top within ``margin`` of the horizontal segment ``a_xy`` -> ``b_xy``."""
    a, b = np.asarray(a_xy, dtype=np.float64)[:2], np.asarray(b_xy, dtype=np.float64)[:2]
    samples = a + np.linspace(0.0, 1.0, 40)[:, None] * (b - a)
    top = floor
    for name, lo, hi in obstacles:
        if name in exclude:
            continue
        inside = np.all((samples >= lo[:2] - margin) & (samples <= hi[:2] + margin), axis=1)
        if inside.any():
            top = max(top, float(hi[2]))
    return top


@dataclass(frozen=True)
class Receptacle:
    """A destination: its bounds ``[lo, hi]`` in its own frame, placed at ``pos`` with rotation ``rot``."""

    lo: np.ndarray
    hi: np.ndarray
    pos: np.ndarray
    rot: np.ndarray
    """3x3 rotation, local -> planning frame."""

    def to_frame(self, local: np.ndarray) -> np.ndarray:
        return self.pos + np.asarray(local, dtype=np.float64) @ self.rot.T

    def corners(self) -> np.ndarray:
        grid = np.array(np.meshgrid(*zip(self.lo, self.hi))).T.reshape(-1, 3)
        return self.to_frame(grid)

    @property
    def top(self) -> float:
        return float(self.corners()[:, 2].max())

    @property
    def bottom(self) -> float:
        return float(self.corners()[:, 2].min())

    def contains_xy(self, xy: np.ndarray, inset: float = 0.0) -> bool:
        """Is the point over the footprint (Arena's ``object_bounds_center_over_destination``)?"""
        local = (np.r_[np.asarray(xy, dtype=np.float64)[:2], self.pos[2]] - self.pos) @ self.rot
        return bool(np.all(local[:2] > self.lo[:2] + inset) and np.all(local[:2] < self.hi[:2] - inset))

    def long_axis(self) -> float | None:
        """Heading of the footprint's long side, or None for a squarish footprint."""
        ext = self.hi[:2] - self.lo[:2]
        if max(ext) < 1.2 * min(ext):
            return None
        w = self.rot[:, int(np.argmax(ext))]
        return float(np.arctan2(w[1], w[0]))

    def release_xy(self, half_len: float, half_wid: float, occupants: list[np.ndarray],
                   penalty: Callable[[np.ndarray], float | None] | None = None) -> np.ndarray:
        """Where to put the held object's centre: inside the footprint (its long side along the
        footprint's long side), as far as possible from ``occupants`` (xy of objects already there).

        ``penalty(xy)`` is the height the object would come to rest at over ``xy`` (plus any extra
        cost of landing there): spots above the lowest one (a rim, a handle, the top of an object
        already there) are avoided."""
        ext = self.hi[:2] - self.lo[:2]
        long_i = int(np.argmax(ext))
        inset = np.empty(2)
        inset[long_i], inset[1 - long_i] = half_len + 0.015, half_wid + 0.015
        inset = np.minimum(inset, 0.5 * ext)
        lo_in, hi_in = self.lo[:2] + inset, self.hi[:2] - inset
        grid = np.stack(np.meshgrid(np.linspace(lo_in[0], hi_in[0], 7), np.linspace(lo_in[1], hi_in[1], 7)), -1)
        grid = grid.reshape(-1, 2)
        world = self.to_frame(np.c_[grid, np.full(len(grid), 0.5 * (self.lo[2] + self.hi[2]))])
        centre = 0.5 * (self.lo[:2] + self.hi[:2])
        if not occupants:
            score = -np.linalg.norm(grid - centre, axis=1)
        else:
            occ = np.asarray(occupants)[:, :2]
            clearance = np.min(np.linalg.norm(world[:, None, :2] - occ[None], axis=2), axis=1)
            score = np.minimum(clearance, half_wid + 0.06) - 0.2 * np.linalg.norm(grid - centre, axis=1)
        if penalty is not None:
            heights = np.array([np.nan if (h := penalty(xy)) is None else h for xy in world[:, :2]])
            if np.isfinite(heights).any():
                heights = np.where(np.isfinite(heights), heights, np.nanmax(heights))
                score = score - LAND_PENALTY * (heights - heights.min())
        return world[int(np.argmax(score)), :2]

    def occupants(self, obstacles: list[Obstacle], exclude: set[str]) -> list[np.ndarray]:
        """Centres of the obstacles resting in or on this receptacle."""
        corners = self.corners()
        dlo, dhi = corners.min(axis=0), corners.max(axis=0)
        out = []
        for name, lo, hi in obstacles:
            c = 0.5 * (lo + hi)
            if name not in exclude and np.all(c[:2] > dlo[:2]) and np.all(c[:2] < dhi[:2]) and c[2] < dhi[2] + 0.1:
                out.append(c)
        return out


def align_turn(obj_heading: float, half_len: float, half_wid: float,
               dest_heading: float | None) -> tuple[float, float, float]:
    """Yaw turn that lines a long held object up with a long receptacle, and the object's half extents
    to plan the release with (both the larger one when no turn applies)."""
    if dest_heading is not None and half_len > 1.3 * half_wid:
        turn = wrap_angle(dest_heading - obj_heading)
        if turn > np.pi / 2:
            turn -= np.pi
        elif turn < -np.pi / 2:
            turn += np.pi
        return turn, half_len, half_wid
    half = max(half_len, half_wid)
    return 0.0, half, half


def rotate_xy(v: np.ndarray, angle: float) -> np.ndarray:
    c, s = np.cos(angle), np.sin(angle)
    return np.array([[c, -s], [s, c]]) @ np.asarray(v, dtype=np.float64)[:2]


def support_top(points: np.ndarray, xy: np.ndarray, half_len: float, half_wid: float, heading: float) -> float | None:
    """Highest of ``points`` under a ``2 half_len x 2 half_wid`` footprint centred at ``xy`` and turned
    to ``heading``: where a released object would first land. None when nothing is under it."""
    rel = np.asarray(points, dtype=np.float64)[:, :2] - np.asarray(xy, dtype=np.float64)[:2]
    c, s = np.cos(heading), np.sin(heading)
    u, v = rel @ np.array([c, s]), rel @ np.array([-s, c])
    under = (np.abs(u) <= half_len) & (np.abs(v) <= half_wid)
    if not under.any():
        return None
    return float(points[under, 2].max())
