"""How close an attempt got: graded credit for aiming, from simulator state (no camera involved).

``reach``: how near the gripper was to the goal object's surface when it last closed. Scored at a
close, not at the nearest pass, so sweeping the hand over the table earns nothing; the last close
counts, so a miss can be retried and spamming the gripper does not pay unless it ends up close.
``carry``: how near the object was to its destination when the gripper last let go of it, after a real
lift, so pushing the object along the table earns nothing.

Both are logarithmic, 0 at the starting distance and 1 at the target distance: halving the distance is
worth the same anywhere along the way."""

from __future__ import annotations

from typing import Any

import numpy as np

REACHED = 0.02
"""Gripper-to-surface distance (m) that earns full ``reach``."""
CLOSE_STEPS = 8
"""The distance is read while the fingers close, up to this many control steps after the command."""


def closeness(start: float, now: float, full: float) -> float:
    """0 at ``start`` or farther, 1 at ``full`` or nearer, linear in log distance between."""
    if now <= full:
        return 1.0
    if start <= full or now >= start:
        return 0.0
    return float(np.log(start / now) / np.log(start / full))


class ProgressTracker:
    """Feed one :class:`~mrrobo.embodiments.predicates.WorldState` per control step, after the subtask
    tracker has seen it."""

    def __init__(self, spec: Any):
        self.spec = spec
        self.any_order = True
        """Whether any unplaced goal object may be approached, or only the subtask tracker's current one."""

    def start(self, state: Any) -> None:
        self.reach = self.carry = 0.0
        self._closed = bool(state.gripper_closed)
        self._since_close = CLOSE_STEPS + 1
        self._lifted: int | None = None
        self._z0 = {g.object: float(state.objects[g.object][2]) for g in self.spec.goals}
        self._hand0 = {g.object: self._hand_distance(state, g.object) for g in self.spec.goals}
        self._dest0 = [self._dest_distance(state, g) for g in self.spec.goals]

    @staticmethod
    def _hand_distance(state: Any, obj: str) -> float:
        points = state.object_points.get(obj)
        points = np.asarray(state.objects[obj])[None] if points is None else np.asarray(points)
        return float(np.linalg.norm(points - state.tcp, axis=1).min())

    @staticmethod
    def _dest_distance(state: Any, goal: Any) -> float:
        if goal.destination is None:
            return 0.0
        return float(np.linalg.norm(state.objects[goal.object][:2] - state.destinations[goal.destination][:2]))

    def update(self, state: Any, subtasks: Any) -> dict[str, float]:
        """``subtasks``: the :class:`~mrrobo.embodiments.predicates.SubtaskTracker` after this step."""
        goals = self.spec.goals
        open_goals = [i for i in range(len(goals)) if not subtasks.placed[i]]
        if not self.any_order:
            open_goals = open_goals[:1]
        closed = bool(state.gripper_closed)
        if closed and not self._closed:
            self._since_close = 0
        if closed and self._since_close <= CLOSE_STEPS and open_goals:
            self.reach = max(closeness(self._hand0[goals[i].object], self._hand_distance(state, goals[i].object), REACHED)
                             for i in open_goals)
            self._since_close += 1
        if closed:
            for i in open_goals:
                obj = goals[i].object
                if (state.objects[obj][2] > self._z0[obj] + self.spec.lift_height
                        and self._hand_distance(state, obj) <= REACHED):
                    self._lifted = i
        elif self._closed and self._lifted is not None:
            i, self._lifted = self._lifted, None
            self.carry = closeness(self._dest0[i], self._dest_distance(state, goals[i]), self.spec.dest_radius)
        self._closed = closed
        # What the stages already prove is never taken back by a later miss.
        flags = subtasks.flags
        if flags["nearby"] or flags["grasp"] or any(subtasks.placed):
            self.reach = 1.0
        if flags["transport"] or any(subtasks.placed):
            self.carry = 1.0
        return {"reach": round(self.reach, 3), "carry": round(self.carry, 3)}
