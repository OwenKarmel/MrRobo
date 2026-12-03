"""Subtask predicates (grasp, lift, transport, place) on privileged simulator state.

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


def is_grasped(state: WorldState, obj: str, previous_opening: float | None = None) -> bool:
    """Closed on ``obj`` this step: fingers stopped apart, TCP within the object's bounds."""
    box = state.object_boxes.get(obj)
    if box is not None:
        near = box.contains(state.tcp, GRASP_MARGIN)
    else:
        near = float(np.linalg.norm(state.objects[obj] - state.tcp)) < GRASP_RADIUS
    still = previous_opening is None or abs(state.finger_opening - previous_opening) < FINGER_STILL
    return state.gripper_closed and state.finger_opening > FINGER_EMPTY and near and still


def is_over(state: WorldState, obj: str, dest: str, radius: float) -> bool:
    delta = state.objects[obj][:2] - state.destinations[dest][:2]
    return float(np.linalg.norm(delta)) < radius


@dataclass
class SubtaskTracker:
    spec: SceneSpec
    initial_z: dict[str, float] = field(default_factory=dict)
    goal_index: int = 0
    flags: dict[str, bool] = field(default_factory=lambda: {"grasp": False, "lift": False, "transport": False})
    _place_streak: int = 0
    _grasp_streak: int = 0
    _previous_opening: float | None = None
    placed: list[bool] = field(default_factory=list)

    def start(self, state: WorldState) -> None:
        self.initial_z = {name: float(pos[2]) for name, pos in state.objects.items()}
        self.goal_index = 0
        self.flags = {"grasp": False, "lift": False, "transport": False}
        self._place_streak = 0
        self._grasp_streak = 0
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
        closed_on_object = is_grasped(state, obj, self._previous_opening)
        self._previous_opening = state.finger_opening
        self._grasp_streak = self._grasp_streak + 1 if closed_on_object else 0
        grasped = self._grasp_streak >= GRASP_HOLD_STEPS
        lifted = grasped and state.objects[obj][2] > self.initial_z[obj] + self.spec.lift_height
        self.flags["grasp"] |= grasped
        self.flags["lift"] |= lifted
        if goal.destination is None:
            placed = lifted
        else:
            over = is_over(state, obj, goal.destination, self.spec.dest_radius)
            self.flags["transport"] |= over and (lifted or grasped)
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
                # Keep earlier flags: completing goal 1 already implies grasp/lift/transport.
        return dict(self.flags)
