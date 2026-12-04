"""Subtask predicates (nearby, grasp, lift, transport, place) on privileged simulator state.

``nearby`` is the loose check that used to be called "grasp": the gripper closed and its fingers
stopped apart with the TCP within the object's bounds (plus a margin). It also passes when the
fingers stop on the table or another object next to the target, or inside a curved object's empty
bounding-box space (a banana), so it is credited as "nearby", not as a grasp. ``grasp`` is strict:
the object's own surface points span the gap between the finger pads, or the object is carried
(:func:`is_carried`: lifted with the closed hand at it, for thin features the pads pinch shut on).
Lift and transport accept either check.

Pure numpy so they are unit-testable without Isaac. The embodiment feeds one
:class:`WorldState` per control step; :class:`SubtaskTracker` latches each flag once it has
held, which is what the partial-credit reward reads.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field

import numpy as np

from mrrobo.embodiments.geometry import Box
from mrrobo.embodiments.scene_spec import SceneSpec

GRASP_RADIUS = 0.05
"""TCP-to-object-centre distance that counts as 'in the hand' when the object's bounds are unknown."""
GRASP_MARGIN = 0.015
"""How far outside the object's bounds the TCP may be and still count as 'in the hand'."""
FINGER_EMPTY = 0.004
"""Total finger opening below which a closed gripper is holding nothing."""
FINGER_STILL = 5e-4
"""Largest per-step change in finger opening for the fingers to count as resting on the object."""
GRASP_HOLD_STEPS = 10
"""Consecutive steps a grasp must hold (0.2 s at 50 Hz). Closing on nothing sweeps the fingers
through every opening on the way shut, so a single-step check reports grasps that never happened."""
SETTLED_SPEED = 0.05

# Strict grasp: the gap between the pads, in the hand frame (x: finger width, y: closing axis,
# z: approach), from the Robotiq 2F-85 (mrrobo.embodiments.grasp.HandGeometry).
PAD_HALF_WIDTH = 0.012 + 0.006
"""Half the pad width (24 mm) plus slack: object points this far across the fingers count."""
PAD_HALF_LENGTH = 0.0185 + 0.008
"""Half the pad length (37 mm, centred on the TCP) plus slack, along the approach axis."""
PAD_REACH = 0.012
"""Object points must come within this of each pad (the fingers stop on the object's surface)."""
CARRY_RISE = 0.03
"""An object this far above its start, with the closed hand at it, is held (see :func:`is_carried`)."""


@dataclass(frozen=True)
class WorldState:
    tcp: np.ndarray
    gripper_closed: bool
    """Last commanded gripper state."""
    finger_opening: float
    """Measured distance between the fingers (m)."""
    objects: Mapping[str, np.ndarray]
    """Object centre positions in the robot root frame."""
    object_speeds: Mapping[str, float]
    destinations: Mapping[str, np.ndarray]
    """Receptacle centre positions in the robot root frame."""
    object_boxes: Mapping[str, Box] = field(default_factory=dict)
    """Object bounds at their live pose, where known."""
    tcp_quat: np.ndarray | None = None
    """Hand orientation (w, x, y, z) in the robot root frame; the fingers close along its y axis."""
    object_points: Mapping[str, np.ndarray] = field(default_factory=dict)
    """Object surface points (N x 3) at their live pose, where known."""


def is_nearby(state: WorldState, obj: str, previous_opening: float | None = None) -> bool:
    """Closed near ``obj`` this step: fingers stopped apart, TCP within the object's bounds plus a
    margin. Loose (see the module docstring); :func:`is_grasped` is the strict test."""
    box = state.object_boxes.get(obj)
    if box is not None:
        near = box.contains(state.tcp, GRASP_MARGIN)
    else:
        near = float(np.linalg.norm(state.objects[obj] - state.tcp)) < GRASP_RADIUS
    still = previous_opening is None or abs(state.finger_opening - previous_opening) < FINGER_STILL
    return state.gripper_closed and state.finger_opening > FINGER_EMPTY and near and still


def is_grasped(state: WorldState, obj: str, previous_opening: float | None = None) -> bool:
    """Holding ``obj`` this step: :func:`is_nearby`, and the object's surface points fill the gap
    between the pads from one pad to the other. Without points or the hand pose, never."""
    points = state.object_points.get(obj)
    if points is None or state.tcp_quat is None or not is_nearby(state, obj, previous_opening):
        return False
    from mrrobo.embodiments.geometry import quat_to_matrix

    local = (np.asarray(points, dtype=np.float64) - state.tcp) @ quat_to_matrix(state.tcp_quat)
    half_gap = 0.5 * state.finger_opening
    between = local[(np.abs(local[:, 0]) <= PAD_HALF_WIDTH) & (np.abs(local[:, 2]) <= PAD_HALF_LENGTH)
                    & (np.abs(local[:, 1]) <= half_gap + PAD_REACH)]
    if len(between) == 0:
        return False
    return bool(between[:, 1].min() <= -half_gap + PAD_REACH and between[:, 1].max() >= half_gap - PAD_REACH)


def is_carried(state: WorldState, obj: str, initial_z: float) -> bool:
    """Held by a thin feature: gripper closed, TCP within the object's bounds plus a margin, and the
    object at least ``CARRY_RISE`` above where it started. Pinching a bowl rim, a pumpkin stem or a
    lid knob closes the pads to about 2 mm, which the opening cannot tell from an empty close; an
    object that rose with the closed hand at it was carried."""
    box = state.object_boxes.get(obj)
    near = box.contains(state.tcp, GRASP_MARGIN) if box is not None else (
        float(np.linalg.norm(state.objects[obj] - state.tcp)) < GRASP_RADIUS)
    return state.gripper_closed and near and float(state.objects[obj][2]) > initial_z + CARRY_RISE


def is_over(state: WorldState, obj: str, dest: str, radius: float) -> bool:
    delta = state.objects[obj][:2] - state.destinations[dest][:2]
    return float(np.linalg.norm(delta)) < radius


@dataclass
class SubtaskTracker:
    spec: SceneSpec
    initial_z: dict[str, float] = field(default_factory=dict)
    goal_index: int = 0
    flags: dict[str, bool] = field(
        default_factory=lambda: {"nearby": False, "grasp": False, "lift": False, "transport": False})
    _place_streak: int = 0
    _grasp_streak: int = 0
    _held_streak: int = 0
    _previous_opening: float | None = None
    placed: list[bool] = field(default_factory=list)

    def start(self, state: WorldState) -> None:
        self.initial_z = {name: float(pos[2]) for name, pos in state.objects.items()}
        self.goal_index = 0
        self.flags = {"nearby": False, "grasp": False, "lift": False, "transport": False}
        self._place_streak = 0
        self._grasp_streak = 0
        self._held_streak = 0
        self._previous_opening = state.finger_opening
        self.placed = [False] * len(self.spec.goals)

    @property
    def done(self) -> bool:
        return all(self.placed)

    def update(self, state: WorldState) -> dict[str, bool]:
        """Advance on one control step; returns the latched flags for the reward."""
        if self.done:
            return dict(self.flags)
        goal = self.spec.goals[self.goal_index]
        obj = goal.object
        closed_near_object = is_nearby(state, obj, self._previous_opening)
        carried = is_carried(state, obj, self.initial_z[obj])
        holding = carried or is_grasped(state, obj, self._previous_opening)
        self._previous_opening = state.finger_opening
        self._grasp_streak = self._grasp_streak + 1 if closed_near_object else 0
        self._held_streak = self._held_streak + 1 if holding else 0
        # ``grasped`` (the loose check) sets "nearby" exactly as before the strict test existed. Lift
        # and transport take either it or the held check, so a thin-feature pinch (opening below
        # FINGER_EMPTY) that carries the object up still counts.
        grasped = self._grasp_streak >= GRASP_HOLD_STEPS
        held = self._held_streak >= GRASP_HOLD_STEPS
        lifted = (grasped or held) and state.objects[obj][2] > self.initial_z[obj] + self.spec.lift_height
        self.flags["nearby"] |= grasped
        self.flags["grasp"] |= held
        self.flags["lift"] |= lifted
        if goal.destination is None:
            placed = lifted
        else:
            over = is_over(state, obj, goal.destination, self.spec.dest_radius)
            self.flags["transport"] |= over and (lifted or grasped or held)
            released = not (state.gripper_closed and state.finger_opening > FINGER_EMPTY)
            slow = state.object_speeds.get(obj, 0.0) < SETTLED_SPEED
            placed = over and released and slow and self.flags["lift"]
        self._place_streak = self._place_streak + 1 if placed else 0
        if self._place_streak >= self.spec.place_hold_steps:
            self.placed[self.goal_index] = True
            self._place_streak = 0
            if self.goal_index + 1 < len(self.spec.goals):
                self.goal_index += 1
                # Partial credit for a multi-object task counts the furthest goal reached.
                # Keep earlier flags: completing goal 1 already implies nearby/lift/transport.
        return dict(self.flags)
