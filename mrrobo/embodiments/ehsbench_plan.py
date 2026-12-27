"""Grasp and motion planning for the EHSBench scripted oracle (:mod:`mrrobo.embodiments.ehsbench_oracle`).

The counterpart of :mod:`mrrobo.embodiments.pick_place` for EHSBench's two reBot B601-RS arms. It plans from what the
EHSBench embodiment's privileged observation gives (:meth:`EHSBenchEmbodiment._privileged`): the vessel's pose, the
racks' poses and where the vessel may be set down, plus what is fixed for the rig (``ehsbench``: the arms' kinematics,
the vessels' and the rack's geometry). Hands are checked with a sampled collision model (palm and fingers as boxes,
from the B601-RS's collision meshes) against the racks' well walls, the vessel, the table and the other hand, and with
IK reachability (``ehsbench.kinematics``, the same model the embodiment's IK layer solves).

Hand poses are the embodiment's: pinch point, ``yaw`` and ``tilt`` (``ArmIK.grasp_rotation``).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from functools import lru_cache
from typing import Iterator

import numpy as np

from ehsbench import geometry as geo
from ehsbench import rig, robot
from ehsbench.tasks import TaskSpec

IK_TOL = (3e-3, 0.04)
"""Position (m) and angle (rad) error at which an IK solution counts (the embodiment's ``IK_TOL`` is looser)."""

# --- grips --------------------------------------------------------------------------------------------------------

CLEARANCE = 0.004
"""Open fingers clear the part they close on by this much on each side."""
GRIP_CLOSED = 0.0
"""A closing gripper's target: fully shut. The finger drive is a spring (kp 100 N/m per finger), so the grip
force is kp x the part's radius: ~1.4 N per finger on a tube, ~1.75 N on a cap, ~3.4 N on the bottle (0.4 kg)."""
APPROACH = 0.06
"""Pre-grasp: this far back along the approach axis."""
LIFT = 0.20
"""lift: the vessel is raised this much (success needs tasks.LIFT_HEIGHT)."""
CARRY_HEIGHT = {"tube_50ml": 0.10, "bottle_200ml": 0.06}
"""pick_place: carried this high above where it starts (a tube's bottom then clears the rack's walls)."""
PLACE_DROP = {"tube_50ml": 0.003, "bottle_200ml": 0.002}
"""pick_place: let go with the vessel's bottom this far above where it should rest."""
PLACE_WELLS = 8
"""pick_place (tube): try the destination rack's wells nearest the carrying arm, this many."""
MAX_SOURCE_GRIPS = 6
PLACE_YAWS = (0, 15, -15, 30, -30, 45, -45, 60, -60, 75, -75)
"""pick_place: yaw offsets (deg, from the arm's heading) tried for the grip at the destination."""

TUBE_BODY_GRIPS = [(t, h, d) for t in (60, 55, 65, 50, 70) for h in (0.072, 0.075, 0.070, 0.078) for d in (0, 15, -15, 30, -30)]
"""(tilt deg, height on the vessel m, yaw offset deg from the arm's heading): a racked tube's grip, in preference
order. Leaned ~60 degrees so the fingers grip the body below the 35 mm cap while their tips stay above the rack's
49 mm walls."""
BOTTLE_BODY_GRIPS = [(t, h, d) for t in (75, 60, 90, 45) for h in (0.035, 0.045, 0.025, 0.055) for d in (0, 20, -20, 40, -40)]
TUBE_HANDOVER_GRIPS = [(90, h, d) for h in (0.024, 0.020, 0.028) for d in (0, 45, -45, 60, -60, 30, -30, 75, -75)]
"""open_tube: the holding arm's grip on a tube held up in the air: level (tilt 90), low on the body, below the
first arm's fingers."""
HANDOVER_POINTS = [(x, y, z) for z in (0.10, 0.12, 0.08) for x in (0.28, 0.24, 0.32) for y in (0.0, 0.05, -0.05)]
"""open_tube: where (the tube's bottom, table frame) the tube is held while its cap is turned."""
TWIST_TILTS = (35, 30, 40, 25, 45)
"""open: the turning hand's lean (deg)."""
MIN_STROKE = 1.0
"""rad: the shortest cap stroke worth planning (the cap needs RELEASE_TURNS x 2 pi = 8.1 rad) ..."""
GOOD_STROKE = 2.2
"""... and one long enough to stop searching for a longer one."""
MAX_HOLDER_GRIPS = 8
"""open_bottle: try at most this many holder grips per arm assignment."""
STROKE_MARGIN = 0.12
TURN_MARGIN = 0.6
"""open: keep turning until the cap has turned this much (rad) beyond geometry.RELEASE_TURNS."""
MAX_STROKES = 14
CAP_LIFT = 0.05


# --- the hand as boxes (pinch frame: x approach, y closing, z the fingers' width) ----------------------------------

_PINCH = 0.015
"""The pinch site is 15 mm behind gripper_end's origin (the fingertips), b601rs.xml."""
PALM = ((-0.157 + _PINCH, -0.092, -0.041), (-0.0732 + _PINCH, 0.092, 0.041))
"""gripper_end's collision mesh bounds, moved to the pinch frame."""


def hand_boxes(gap: float) -> list[tuple[tuple, tuple]]:
    """Palm, finger and carriage boxes for fingers ``gap`` from the pinch axis (one finger's travel)."""
    boxes = [PALM]
    for s in (1.0, -1.0):
        for x0, x1, thick in ((-0.065, 0.0, 0.0145), (-0.083, -0.065, 0.032)):   # fingers, then their carriages
            y0, y1 = sorted((s * gap, s * (gap + thick)))
            boxes.append(((x0 + _PINCH, y0, -0.0196), (x1 + _PINCH, y1, 0.0196)))
    return boxes


def _grid(lo, hi, step):
    axes = [np.arange(a, b + 1e-9, step) if b - a > step else np.array([(a + b) / 2]) for a, b in zip(lo, hi)]
    return np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1).reshape(-1, 3)


@lru_cache(maxsize=64)
def _hand_points(gap: float, step: float) -> np.ndarray:
    boxes = hand_boxes(gap)
    return np.vstack([_grid(*boxes[0], 2 * step)] + [_grid(lo, hi, step) for lo, hi in boxes[1:]])


def hand_points(gap: float, step: float = 0.004) -> np.ndarray:
    """Points filling the hand's boxes (pinch frame); the palm more coarsely."""
    return _hand_points(round(float(gap), 5), step)


def in_hand(points: np.ndarray, pos, rot, gap: float, margin: float = 0.003) -> int:
    """How many table-frame ``points`` are inside the hand at (pos, rot) with fingers at ``gap``."""
    # Keep the matrix product unchanged. Five boxes reuse the same axes.
    # Compare contiguous coordinates to avoid allocating and reducing five
    # N-by-3 masks. A point touching a face stays outside that box.
    local = np.asfortranarray((points - pos) @ rot)
    x, y, z = local.T
    inside = np.zeros(len(local), bool)
    for lo, hi in hand_boxes(gap):
        a, b, c = np.subtract(lo, margin)
        d, e, f = np.add(hi, margin)
        inside |= (x > a) & (x < d) & (y > b) & (y < e) & (z > c) & (z < f)
    return int(inside.sum())


# --- the scene as obstacles ---------------------------------------------------------------------------------------

RACK_RING_RADIUS = 0.0165
"""Each well of the rack is a ring of 2 mm wall slats this far from the well's centre, from the floor plate up to
the rack's top (assets/tasks/so101_pickup/task.json, rack.collision)."""


def vessel_radius(vessel: str, z: np.ndarray) -> np.ndarray:
    """The vessel's (with its cap) outer radius at heights ``z`` of its own frame; 0 above and below it."""
    g = geo.VESSELS[vessel]
    cap_lo, cap_hi = g.seated_cap_z - 0.0195, g.seated_cap_z
    r = np.zeros_like(z)
    if vessel == "tube_50ml":
        cone = (z >= 0) & (z < g.cone_height)
        r[cone] = 0.0045 + (g.body_radius - 0.0045) * z[cone] / g.cone_height
        r[(z >= g.cone_height) & (z < cap_lo)] = g.body_radius
    else:
        r[(z >= 0) & (z < g.body_top)] = g.body_radius
        shoulder = (z >= g.body_top) & (z < g.shoulder_top)
        r[shoulder] = np.interp(z[shoulder], (g.body_top, g.shoulder_top), (g.body_radius, 0.0131))
        r[(z >= g.shoulder_top) & (z < cap_lo)] = 0.0131
    r[(z >= cap_lo) & (z < cap_hi)] = g.cap_radius
    return r


def _radius(xy):
    """Two-component norm with the same products, addition and square root."""
    if xy.dtype.kind != "f":
        return np.linalg.norm(xy, axis=-1)
    x, y = xy[..., 0], xy[..., 1]
    return np.sqrt(x * x + y * y)


def vessel_hits(points: np.ndarray, vessel: str, origin, margin: float = 0.0) -> int:
    rel = points - np.asarray(origin)
    return int((_radius(rel[:, :2]) < vessel_radius(vessel, rel[:, 2]) + margin).sum())


def rack_hits(points: np.ndarray, rack, margin: float = 0.002) -> int:
    """Points in a well's wall or the floor plate of a rack (tasks.Placement)."""
    low = points[points[:, 2] < geo.RACK_HEIGHT + margin]
    if not len(low):
        return 0
    c, s = math.cos(rack.yaw), math.sin(rack.yaw)
    local = (low[:, :2] - rack.xy) @ np.array([[c, -s], [s, c]])
    inside = (np.abs(local[:, 0]) < geo.RACK_HALF_EXTENTS[0] + margin) & \
             (np.abs(local[:, 1]) < geo.RACK_HALF_EXTENTS[1] + margin)
    wells = geo.rack_wells(rack.xy, rack.yaw)
    r = _radius(low[:, None, :2] - wells[None])
    wall = (np.abs(r - RACK_RING_RADIUS) < 0.001 + margin).any(axis=1)
    floor = low[:, 2] < geo.RACK_FLOOR + margin
    return int((inside & (wall | floor)).sum())


@dataclass
class Scene:
    """What a hand must stay clear of: racks, vessels at given origins, the table, other hands."""

    racks: list = field(default_factory=list)
    vessels: list = field(default_factory=list)
    """(vessel key, origin)."""
    hands: list = field(default_factory=list)
    """(pos, rot, gap) of other hands."""
    table: bool = True

    def hits(self, pos, rot, gap: float) -> int:
        pts = hand_points(gap) @ np.asarray(rot).T + pos
        n = sum(rack_hits(pts, rack) for rack in self.racks)
        if self.table:
            n += int((pts[:, 2] < 0.002).sum())
        n += sum(vessel_hits(pts, v, o) for v, o in self.vessels)
        n += sum(in_hand(pts, p, r, g) for p, r, g in self.hands)
        return n


# --- grasp planning -----------------------------------------------------------------------------------------------


def heading(ik, xy) -> float:
    base = ik.links[0].pos
    return math.atan2(xy[1] - base[1], xy[0] - base[0])


def open_gap(vessel: str, part: str = "body") -> float:
    g = geo.VESSELS[vessel]
    radius = g.cap_radius if part == "cap" else (g.cap_radius if vessel == "tube_50ml" else g.body_radius)
    return min(robot.GRIPPER_OPEN, radius + CLEARANCE)


@dataclass
class Grip:
    arm: str
    pos: np.ndarray
    rot: np.ndarray
    q: np.ndarray
    gap: float
    """The open fingers' travel for the approach."""
    closed: float
    """The finger travel commanded to hold it (GRIP_CLOSED)."""
    tilt: float = 0.0
    yaw: float = 0.0
    height: float = 0.0
    """How high on the vessel (its frame) the pinch is."""

    @property
    def pregrasp(self) -> np.ndarray:
        return self.pos - self.rot[:, 0] * APPROACH


def body_grip(ik, arm: str, vessel: str, origin, scene: Scene, grips, extra_reach=(), seed_q=None) -> Grip | None:
    """The first of ``grips`` ((tilt deg, height, yaw offset deg)) on a vessel standing at ``origin`` whose hand
    clears ``scene`` (open, along the approach, and closed) and is reachable, also at ``origin`` + each of
    ``extra_reach`` (offsets of the whole grip, e.g. the lift)."""
    g = geo.VESSELS[vessel]
    origin = np.asarray(origin, float)
    head = heading(ik, origin)
    gap, closed = open_gap(vessel), GRIP_CLOSED
    seed_q = rig.HOME_Q[arm] if seed_q is None else seed_q
    for tilt, height, dyaw in grips:
        rot = ik.grasp_rotation(yaw=head + math.radians(dyaw), tilt=math.radians(tilt))
        pos = origin + (0.0, 0.0, height)
        if any(scene.hits(pos - rot[:, 0] * back, rot, gap) for back in (0.0, APPROACH / 2, APPROACH)):
            continue
        if scene.hits(pos, rot, g.body_radius + 0.0008):
            continue
        q = _reach(ik, pos, rot, seed_q)
        # A grasp must be reachable at the object itself. Pushing the elbow
        # clear of the wrist stop after choosing it can move the fingers
        # several centimetres off target. Try the next yaw or tilt instead.
        if q is None or q[2] < robot.minimum_elbow(q[3], q[4]):
            continue
        if _reach(ik, pos - rot[:, 0] * APPROACH, rot, q, retry=False) is None:
            continue
        if any(_reach(ik, pos + np.asarray(d), rot, q, retry=False) is None for d in extra_reach):
            continue
        return Grip(arm, pos, rot, q, gap, closed, math.radians(tilt), head + math.radians(dyaw), height)
    return None


def _reach(ik, pos, rot, seed_q, iters: int = 120, retry: bool = True) -> np.ndarray | None:
    """ArmIK.reach for planning: from ``seed_q``, then (``retry``) READY and READY with the wrist rolled."""
    seeds = [np.asarray(seed_q, float)] + ([robot.READY] if retry else [])
    for roll in (0.8, -0.8, 1.5, -1.5) if retry else ():
        seed = robot.READY.copy()
        seed[5] = roll
        seeds.append(seed)
    for seed in seeds:
        q, pe, ae = ik.solve(pos, rot, seed, iters=iters)
        if pe < IK_TOL[0] and ae < IK_TOL[1]:
            return q
    return None


def orbit_path(ik, arm: str, center, tilt: float, step: float = 0.1, seed_q=None) -> list[tuple[float, np.ndarray]]:
    """The longest run of yaws (ascending, ``step`` apart, with their joints) over which a hand leaned ``tilt`` with
    its pinch at ``center`` orbits continuously: every pose in reach, no joint jumping. Searched around the arm's
    heading to ``center``."""
    head = heading(ik, center)
    seed_q = rig.HOME_Q[arm] if seed_q is None else seed_q
    best: list = []
    for start in (0.0, 0.9, -0.9):
        yaw0 = head + start
        if best and best[0][0] <= yaw0 <= best[-1][0]:
            continue
        q0 = _reach(ik, center, ik.grasp_rotation(yaw=yaw0, tilt=tilt), seed_q)
        if q0 is None:
            continue
        sides = {}
        for d in (-1, 1):
            q, yaw, run = q0, yaw0, []
            while abs(yaw - yaw0) < 2 * math.pi - step:
                q_next, pe, ae = ik.solve(center, ik.grasp_rotation(yaw=yaw + d * step, tilt=tilt), q, iters=60)
                if pe > IK_TOL[0] or ae > IK_TOL[1] or np.abs(q_next - q).max() > 0.6:
                    break
                q, yaw = q_next, yaw + d * step
                run.append((yaw, q))
            sides[d] = run
        path = sides[-1][::-1] + [(yaw0, q0)] + sides[1]
        if len(path) > len(best):
            best = path
    return best


def clear_run(path, ik, center, tilt: float, gap: float, scene: Scene) -> list[tuple[float, np.ndarray]]:
    """The longest contiguous part of an orbit ``path`` whose hand (fingers at ``gap``) clears ``scene``."""
    best, run = [], []
    for yaw, q in path:
        if scene.hits(center, ik.grasp_rotation(yaw=yaw, tilt=tilt), gap):
            run = []
            continue
        run.append((yaw, q))
        if len(run) > len(best):
            best = list(run)
    return best


# --- plans --------------------------------------------------------------------------------------------------------


@dataclass
class Plan:
    """Everything reset decides: which arm does what, and how."""

    arm: str
    grip: Grip | None = None
    holder: Grip | None = None
    place: Grip | None = None
    """pick_place: the grip as it will be at the destination (where the hand goes to set the vessel down)."""
    target: np.ndarray | None = None
    """pick_place: where the vessel's origin should end up. open_tube: where the tube is held while it is opened."""
    twist: dict = field(default_factory=dict)
    """open: tilt, lo, hi (yaw), q_lo, center (pinch at the cap)."""

    def describe(self) -> dict:
        out = {"arm": self.arm}
        for name in ("grip", "holder", "place"):
            g = getattr(self, name)
            if g is not None:
                out[name] = {"arm": g.arm, "pos": np.round(g.pos, 3).tolist(), "tilt_deg": round(math.degrees(g.tilt)),
                             "yaw_deg": round(math.degrees(g.yaw))}
        if self.target is not None:
            out["target"] = np.round(self.target, 3).tolist()
        if self.twist:
            out["twist"] = {"tilt_deg": round(math.degrees(self.twist["tilt"])),
                            "stroke_rad": round(_stroke(self.twist), 2)}
        return out


def _other(arm: str) -> str:
    return "right" if arm == "left" else "left"


def _arms_nearest_first(xy) -> list[str]:
    return sorted(rig.ARMS, key=lambda a: np.linalg.norm(np.asarray(xy[:2]) - rig.MOUNTS[a].base_xyz[:2]))


@dataclass(frozen=True)
class Rack:
    """A rack on the table: its centre and yaw (the frame of ``ehsbench.geometry.rack_wells``)."""

    x: float
    y: float
    yaw: float

    @property
    def xy(self) -> np.ndarray:
        return np.array([self.x, self.y])


@dataclass
class PlanInput:
    """What a plan is made from: the task (fixed) and the scene as the observation shows it."""

    task: TaskSpec
    vessel: np.ndarray
    """The vessel's origin (its bottom centre), table frame."""
    racks: list[Rack] = field(default_factory=list)
    """Every rack (obstacles; a racked tube's own rack among them)."""
    targets: list[np.ndarray] = field(default_factory=list)
    """pick_place: where the vessel's origin may come to rest (each well of the empty rack, or the middle of the
    empty taped section)."""


def plan_lift(inp: PlanInput, iks) -> Plan:
    vessel, origin = inp.task.vessel, inp.vessel
    grips = TUBE_BODY_GRIPS if vessel == "tube_50ml" else BOTTLE_BODY_GRIPS
    scene = Scene(racks=inp.racks, vessels=[(vessel, origin)])
    for arm in _arms_nearest_first(origin):
        grip = body_grip(iks[arm], arm, vessel, origin, scene, grips, extra_reach=[(0, 0, LIFT)])
        if grip:
            return Plan(arm, grip=grip)
    raise RuntimeError(f"{inp.task.id}: no reachable grip that clears the rack")


def plan_pick_place(inp: PlanInput, iks) -> Plan:
    """A grip on the vessel, and the same grip (same lean and height: only its yaw may differ, which turns the vessel
    about its own axis) at a destination, both clear and in reach of one arm."""
    vessel, origin = inp.task.vessel, inp.vessel
    grips = TUBE_BODY_GRIPS if vessel == "tube_50ml" else BOTTLE_BODY_GRIPS
    lift = CARRY_HEIGHT[vessel]
    source = Scene(racks=inp.racks, vessels=[(vessel, origin)])
    for arm in _arms_nearest_first(origin):
        ik = iks[arm]
        nearest = sorted(inp.targets, key=lambda t: np.linalg.norm(t[:2] - ik.links[0].pos[:2]))[:PLACE_WELLS]
        for k, grip in enumerate(_holder_grips(ik, arm, vessel, origin, source, grips, extra_reach=[(0, 0, lift)])):
            if k >= MAX_SOURCE_GRIPS:
                break
            same = [(round(math.degrees(grip.tilt)), grip.height, d) for d in PLACE_YAWS]
            for target in nearest:
                scene = Scene(racks=inp.racks, vessels=[(vessel, target)])
                place = body_grip(ik, arm, vessel, target, scene, same, extra_reach=[(0, 0, lift)], seed_q=grip.q)
                if place:
                    return Plan(arm, grip=grip, place=place, target=np.asarray(target, float))
    raise RuntimeError(f"{inp.task.id}: no arm can both grip the vessel and set it down")


class _Orbits:
    """Orbit paths of one arm round one cap position, per tilt, computed once and clipped per scene."""

    def __init__(self, ik, arm: str, vessel: str, origin, seed_q=None):
        g = geo.VESSELS[vessel]
        self.ik, self.arm, self.seed_q = ik, arm, seed_q
        self.center = np.asarray(origin, float) + (0.0, 0.0, g.seated_cap_z - 0.0195 / 2)
        self.gap = g.cap_radius + CLEARANCE
        self._paths: dict[float, list] = {}

    def path(self, tilt: float) -> list:
        if tilt not in self._paths:
            self._paths[tilt] = orbit_path(self.ik, self.arm, self.center, tilt, seed_q=self.seed_q)
        return self._paths[tilt]

    def best(self, scene: Scene) -> dict | None:
        """The widest clear stroke over TWIST_TILTS (stopping at the first long enough)."""
        best = None
        for tilt_deg in TWIST_TILTS:
            tilt = math.radians(tilt_deg)
            run = clear_run(self.path(tilt), self.ik, self.center, tilt, self.gap, scene)
            twist = self._stroke_from(run, tilt)
            if twist and (best is None or _stroke(twist) > _stroke(best)):
                best = twist
            if _stroke(best) >= GOOD_STROKE:
                break
        return best if best and _stroke(best) >= MIN_STROKE else None


    def _stroke_from(self, run: list, tilt: float) -> dict | None:
        """A stroke over ``run`` less STROKE_MARGIN at each end, starting from the first yaw at which the hand can
        also come in to the cap (APPROACH back along its approach axis): that is where each grip is taken."""
        if len(run) < 2:
            return None
        hi = run[-1][0] - STROKE_MARGIN
        for yaw, q in run:
            lo = yaw + STROKE_MARGIN
            if hi - lo < MIN_STROKE:
                return None
            rot = self.ik.grasp_rotation(yaw=lo, tilt=tilt)
            q_lo = _reach(self.ik, self.center, rot, q, retry=False)
            if q_lo is not None and _reach(self.ik, self.center - rot[:, 0] * APPROACH, rot, q_lo) is not None:
                return {"tilt": tilt, "lo": lo, "hi": hi, "q_lo": q_lo, "center": self.center}
        return None


def _stroke(twist: dict) -> float:
    return twist["hi"] - twist["lo"]


def plan_open(inp: PlanInput, iks) -> Plan:
    vessel, origin = inp.task.vessel, inp.vessel
    radius = geo.VESSELS[vessel].body_radius
    if vessel == "bottle_200ml":
        best = None
        vessels = [(vessel, origin)]
        for twister in _arms_nearest_first(origin):
            holder_arm = _other(twister)
            orbits = _Orbits(iks[twister], twister, vessel, origin)
            for k, grip in enumerate(_holder_grips(iks[holder_arm], holder_arm, vessel, origin,
                                                   Scene(vessels=vessels), BOTTLE_BODY_GRIPS)):
                if k >= MAX_HOLDER_GRIPS:
                    break
                twist = orbits.best(Scene(vessels=vessels, hands=[(grip.pos, grip.rot, radius)]))
                if twist and (best is None or _stroke(twist) > _stroke(best.twist)):
                    best = Plan(twister, holder=grip, twist=twist)
                if best and _stroke(best.twist) >= GOOD_STROKE:
                    return best
        if best:
            return best
        raise RuntimeError(f"{inp.task.id}: no hold and cap turn that clear each other")
    # The tube: lift it out with one arm, hand it to the other low on its body, turn the cap with the first.
    in_rack = Scene(racks=inp.racks, vessels=[(vessel, origin)])
    for arm in _arms_nearest_first(origin):
        holder_arm = _other(arm)
        grip = body_grip(iks[arm], arm, vessel, origin, in_rack, TUBE_BODY_GRIPS, extra_reach=[(0, 0, 0.08)])
        if grip is None:
            continue
        for point in HANDOVER_POINTS:
            point = np.asarray(point, float)
            held_pos = grip.pos + (point - origin)
            if _reach(iks[arm], held_pos, grip.rot, grip.q) is None:
                continue
            held = [(vessel, point)]
            holder = body_grip(iks[holder_arm], holder_arm, vessel, point,
                               Scene(vessels=held, hands=[(held_pos, grip.rot, radius)]), TUBE_HANDOVER_GRIPS)
            if holder is None:
                continue
            twist = _Orbits(iks[arm], arm, vessel, point, seed_q=grip.q).best(
                Scene(vessels=held, hands=[(holder.pos, holder.rot, radius)]))
            if twist:
                return Plan(arm, grip=grip, holder=holder, target=point, twist=twist)
    raise RuntimeError(f"{inp.task.id}: no handover and cap turn that work")


def _holder_grips(ik, arm, vessel, origin, scene, grips, extra_reach=()) -> Iterator[Grip]:
    """Every feasible grip of ``grips``, in order (when the best grip depends on what else must work with it)."""
    for spec in grips:
        grip = body_grip(ik, arm, vessel, origin, scene, [spec], extra_reach=extra_reach)
        if grip:
            yield grip


def plan(inp: PlanInput, iks) -> Plan:
    """The episode's plan for ``inp.task`` (RuntimeError if there is none)."""
    return {"lift": plan_lift, "pick_place": plan_pick_place, "open": plan_open}[inp.task.capability](inp, iks)
