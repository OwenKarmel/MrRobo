"""Scripted oracle: plans absolute TCP waypoints from privileged object poses.

The planner is pure numpy. :class:`OraclePolicy` plays the waypoints through the same
5-D absolute action space the LLM agent drives, one waypoint per chunk, so an oracle run
also checks that a task is solvable within the agent's tool-call budget.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from mrrobo.embodiments.geometry import wrap_angle
from mrrobo.embodiments.scene_spec import ACTION_LABELS, SceneSpec

APPROACH_DZ = 0.15
"""Approach height above the object (above its top when the geometry is known)."""
LIFT_DZ = 0.20
RELEASE_DZ = 0.12
"""Release height above the receptacle when the held object's geometry is unknown."""
RELEASE_GAP = 0.03
"""Gap between the held object's lowest point and the receptacle top at release."""
GRASP_DZ = 0.0
TABLE_CLEARANCE = 0.015
POS_SPEED = 0.15  # m/s
YAW_SPEED = 1.0  # rad/s
GRIPPER_HOLD_S = 0.6


@dataclass(frozen=True)
class ObjectPose:
    pos: np.ndarray
    """TCP target for the grasp (the planned grasp centre, or the object origin as a fallback)."""
    yaw: float
    """Gripper yaw for the grasp, relative to the start orientation."""
    top: float | None = None
    """Highest and lowest points of the object, when its geometry is known."""
    bottom: float | None = None

    @classmethod
    def from_privileged(cls, entry: dict) -> ObjectPose:
        grasp = entry.get("grasp")
        if grasp is None:  # geometry unknown: aim at the origin, align with the object's x axis
            return cls(np.asarray(entry["pos"], dtype=np.float64), grasp_yaw(float(entry["yaw"])))
        return cls(np.asarray(grasp["center"], dtype=np.float64), float(grasp["yaw"]),
                   float(grasp["top"]), float(grasp["bottom"]))


def grasp_yaw(object_yaw: float) -> float:
    """Gripper yaw for a top-down grasp; parallel-jaw symmetry folds it into [-pi/2, pi/2]."""
    yaw = wrap_angle(object_yaw)
    if yaw > np.pi / 2:
        yaw -= np.pi
    elif yaw < -np.pi / 2:
        yaw += np.pi
    return yaw


def plan_waypoints(
    spec: SceneSpec, objects: dict[str, ObjectPose], destinations: dict[str, np.ndarray], table_z: float
) -> list[np.ndarray]:
    """Waypoints ``[x, y, z, yaw, gripper]`` in the robot base frame for every goal in order.

    ``destinations`` hold ``[x, y, top_z]`` of each receptacle: its footprint centre and rim height.
    """
    low = np.asarray(spec.workspace_low)
    high = np.asarray(spec.workspace_high)
    out: list[np.ndarray] = []

    def wp(pos, yaw, grip):
        point = np.array([pos[0], pos[1], pos[2], yaw, grip], dtype=np.float64)
        out.append(np.clip(point, low, high))

    for goal in spec.goals:
        obj = objects[goal.object]
        yaw = obj.yaw
        if obj.bottom is None:
            grasp_z = max(obj.pos[2] + GRASP_DZ, table_z + TABLE_CLEARANCE)
            above_z = obj.pos[2] + APPROACH_DZ
        else:
            grasp_z = float(obj.pos[2])
            above_z = max(obj.top, grasp_z) + APPROACH_DZ
        wp([obj.pos[0], obj.pos[1], above_z], yaw, 0.0)
        wp([obj.pos[0], obj.pos[1], grasp_z], yaw, 0.0)
        wp([obj.pos[0], obj.pos[1], grasp_z], yaw, 1.0)
        wp([obj.pos[0], obj.pos[1], grasp_z + LIFT_DZ], yaw, 1.0)
        if goal.destination is None:
            continue
        # Carry straight to the release point above the receptacle, then open: 6 waypoints per
        # goal, so a two-goal task fits 15 calls with retreat + done.
        dest = destinations[goal.destination]
        if obj.bottom is None:
            release_z = dest[2] + RELEASE_DZ
        else:  # the held object's lowest point clears the rim by RELEASE_GAP
            release_z = dest[2] + (grasp_z - obj.bottom) + RELEASE_GAP
        wp([dest[0], dest[1], release_z], yaw, 1.0)
        wp([dest[0], dest[1], release_z], yaw, 0.0)
    if spec.goals[-1].destination is not None and out:
        last = out[-1].copy()
        last[2] = min(last[2] + 0.10, high[2])
        out.append(last)
    return out


def interpolate(start: np.ndarray, goal: np.ndarray, control_hz: float) -> list[np.ndarray]:
    """Straight-line interpolation at the oracle's fixed speeds, holding gripper changes."""
    dist = float(np.linalg.norm(goal[:3] - start[:3]))
    dyaw = abs(float(goal[3] - start[3]))
    seconds = max(dist / POS_SPEED, dyaw / YAW_SPEED, 1.0 / control_hz)
    n = max(1, int(np.ceil(seconds * control_hz)))
    steps = [start + (goal - start) * (i / n) for i in range(1, n + 1)]
    if abs(goal[4] - start[4]) > 0.5:
        steps = [goal.copy() for _ in range(int(GRIPPER_HOLD_S * control_hz))]
    return steps


class OraclePolicy:
    """inspect-robots policy that replays :func:`plan_waypoints` from ``observation.extra``.

    Needs the embodiment built with ``privileged=True`` so observations carry object poses.
    """

    def __init__(self, spec: SceneSpec):
        from inspect_robots import ActionSemantics, Box, PolicyConfig, PolicyInfo

        self.spec = spec
        self.config = PolicyConfig()
        self.info = PolicyInfo(
            name="mrrobo_oracle",
            action_space=Box(
                shape=(len(ACTION_LABELS),),
                low=np.asarray(spec.workspace_low),
                high=np.asarray(spec.workspace_high),
                semantics=ActionSemantics(
                    control_mode="eef_abs_pose", gripper="binary", dim_labels=ACTION_LABELS
                ),
            ),
            control_hz=spec.control_hz,
            terminal_actions=frozenset({"done"}),
        )
        self._plan: list[np.ndarray] | None = None
        self._cursor = 0
        self._current: np.ndarray | None = None
        self._descent_indices: set[int] = set()
        start = 0
        for goal in spec.goals:
            self._descent_indices.add(start + 1)
            start += 4 if goal.destination is None else 6

    def _plan_from_observation(self, observation) -> list[np.ndarray]:
        priv = observation.extra["privileged"]
        objects = {name: ObjectPose.from_privileged(v) for name, v in priv["objects"].items()}
        destinations = {name: np.asarray(v) for name, v in priv["destinations"].items()}
        return plan_waypoints(self.spec, objects, destinations, float(priv["table_z"]))

    def reset(self, scene) -> None:
        self._plan = None
        self._cursor = 0
        self._current = None

    def act(self, observation):
        from inspect_robots import Action, ActionChunk, Termination

        if self._plan is None:
            self._plan = self._plan_from_observation(observation)
            # One tool call per waypoint plus `done`: the plan must fit the agent's budget.
            assert len(self._plan) + 1 <= self.spec.max_tool_calls, (
                f"oracle needs {len(self._plan) + 1} calls; budget is {self.spec.max_tool_calls}"
            )
            self._current = np.asarray(observation.state["eef_state"], dtype=np.float64)
        assert self._current is not None
        if self._cursor >= len(self._plan):
            return ActionChunk(actions=(), terminal=Termination("done", "oracle plan complete"))
        if self._cursor in self._descent_indices:
            # Objects can settle during the approach or move during an earlier goal.
            updated = self._plan_from_observation(observation)
            self._plan[self._cursor:] = updated[self._cursor:]
            self._current = np.asarray(observation.state["eef_state"], dtype=np.float64)
        goal = self._plan[self._cursor]
        self._cursor += 1
        steps = interpolate(self._current, goal, self.spec.control_hz)
        self._current = goal
        return ActionChunk(actions=tuple(Action(data=s) for s in steps), control_hz=self.spec.control_hz)


def oracle_policy(scene: str, **_: object) -> OraclePolicy:
    """Registry factory (entry point ``mrrobo_oracle``): ``-P scene=<task dir or scene.json>``.

    Pair it with ``--embodiment mrrobo_franka -E privileged=true``.
    """
    return OraclePolicy(SceneSpec.load(scene))
