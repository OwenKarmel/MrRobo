"""Scripted oracle on the agent's action space: privileged pick-and-place through ``move_to``.

:class:`OraclePolicy` drives the same 5-D absolute action ``[x, y, z, yaw, gripper]`` (robot base
frame) the LLM agent drives. Every chunk it returns is one straight-line ``move_to`` (or a gripper
change, or a pause), so an oracle run also checks that a task is solvable within the agent's
tool-call budget: the oracle stops when the budget is spent.

It plans with :mod:`mrrobo.embodiments.pick_place`: a collision-aware top-down grasp among the
neighbours, a transit height that clears everything on the way, a release spot inside the destination footprint
away from objects already there, at the height where the held object lands. It checks every lift,
replans from the live scene, and retries the goals Arena's progress tracker does not count as done
(in order for sequential tasks). It reads the embodiment's privileged snapshot
(``observation.extra["privileged"]``, see :meth:`ArenaEmbodiment._privileged`), so build the
embodiment with ``privileged=True``.
"""

from __future__ import annotations

import logging
from collections.abc import Iterator, Mapping
from dataclasses import dataclass, field, replace
from typing import Any

import numpy as np

from mrrobo.embodiments.geometry import nearest_equivalent
from mrrobo.embodiments.grasp import principal_axis
from mrrobo.embodiments.pick_place import (
    CLEARANCE,
    FINGERTIP_BELOW_TCP,
    RELEASE_GAP,
    Receptacle,
    align_turn,
    choose_grasp,
    near,
    path_top,
    rotate_xy,
    support_top,
)
from mrrobo.embodiments.scene_spec import ACTION_LABELS, SceneSpec

logger = logging.getLogger(__name__)

FAST, SLOW = 0.25, 0.06
"""TCP speeds (m/s): transit, and the last few cm of a descent or the first of a lift."""
YAW_SPEED = 1.2  # rad/s
SLOW_ZONE = 0.06
"""Distance covered at ``SLOW`` at the end of a descent onto an object and the start of a lift (m)."""
SETTLE_S = 0.3
"""Pause after a precise move so the arm catches up with the target before the next one."""
TRANSIT_SETTLE_S = 0.4
"""Pause after a fast transit (the TCP trails a moving target by a few cm and the yaw by ~0.2 rad)."""
LIFT_SETTLE_S = 0.6
"""Pause after a lift so a swinging object comes to rest before the hang is measured."""
CLOSE_S, OPEN_S = 1.0, 0.5
RELEASE_WAIT_S = 1.0
"""Pause after opening over the destination so the object comes to rest and the tracker records it."""
FINISH_WAIT_S = 1.5
TRACKER_WAIT_S = 2.0
"""Extra wait when a released object is over the destination but the tracker has not counted it."""
MAX_HAND_DEPTH = 0.06
"""Deepest the fingertips go below the destination's rim at release (m): the render mesh can
understate a container's collider (a pail's floor), and pushing an object into it tips it out."""
OCCUPANT_PENALTY = 0.1
"""Release-spot penalty, as metres of extra landing height, for landing on an object already in
the destination rather than on the destination itself."""
LIFTED_DZ = 0.02
SWING_DZ = 0.03
"""Hang beyond the expected one (m) after which the oracle waits for the object to settle in the
grasp. One that then hangs too low to carry over the destination is put down and grasped again."""
MAX_ROUNDS = 4
"""Passes over the unfinished goals."""
FALLBACK_HALF = 0.02
"""Half-size of the cube that stands in for an object whose mesh could not be read (m)."""


@dataclass(frozen=True)
class Waypoint:
    """One tool call: a straight line to ``target`` (``[x, y, z, yaw, gripper]``), then a pause."""

    target: np.ndarray
    speed: float = FAST
    slow_start: float = 0.0
    """Distance covered at ``SLOW`` at the start of the line (m)."""
    slow_end: float = 0.0
    hold_s: float = 0.0
    label: str = ""
    info: Any = field(default=None, compare=False)
    """What the move is for, for whoever narrates it (see :meth:`OraclePolicy._approach`)."""


def motion(start: np.ndarray, wp: Waypoint, control_hz: float) -> list[np.ndarray]:
    """Per-step targets for ``wp`` from ``start``: the line at its speeds, the yaw at ``YAW_SPEED``,
    the gripper at its new value throughout, then ``hold_s`` at the target."""
    dt = 1.0 / control_hz
    goal = np.asarray(wp.target, dtype=np.float64)
    delta = goal[:3] - start[:3]
    dist = float(np.linalg.norm(delta))
    arc = []
    s = 0.0
    while s < dist:
        slow = s < wp.slow_start or s > dist - wp.slow_end
        s = min(dist, s + (SLOW if slow else wp.speed) * dt)
        arc.append(s)
    n_yaw = int(np.ceil(abs(goal[3] - start[3]) / (YAW_SPEED * dt)))
    n = max(len(arc), n_yaw)
    steps = []
    for i in range(n):
        frac = arc[i] / dist if i < len(arc) else 1.0
        point = goal.copy()
        point[:3] = start[:3] + delta * frac
        point[3] = start[3] + (goal[3] - start[3]) * (i + 1) / n
        steps.append(point)
    steps += [goal.copy() for _ in range(int(round(wp.hold_s * control_hz)))]
    return steps or [goal.copy()]


def fallback_points(pos: np.ndarray) -> np.ndarray:
    """A small cube of samples around an object's origin, for an object without readable geometry."""
    axis = np.linspace(-FALLBACK_HALF, FALLBACK_HALF, 6)
    grid = np.stack(np.meshgrid(axis, axis, axis), -1).reshape(-1, 3)
    return np.asarray(pos, dtype=np.float64) + grid


class OraclePolicy:
    """inspect-robots policy running the scripted pick-and-place on ``observation.extra["privileged"]``."""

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
        self._low = np.asarray(spec.workspace_low, dtype=np.float64)
        self._high = np.asarray(spec.workspace_high, dtype=np.float64)
        self.reset(None)

    # ------------------------------------------------------------------ policy API

    def reset(self, scene) -> None:
        self._script: Iterator[Waypoint] | None = None
        self._obs: Any = None
        self._current: np.ndarray | None = None
        self.calls = 0
        self._placed: dict[int, bool] = {}

    def act(self, observation):
        from inspect_robots import Action, ActionChunk, Termination

        self._obs = observation
        if self._current is not None and logger.isEnabledFor(logging.DEBUG):
            measured = np.asarray(observation.state["eef_state"], dtype=np.float64)
            self._log(f"reached {np.round(measured, 3).tolist()} "
                      f"(TCP error {np.linalg.norm(measured[:3] - self._current[:3]):.3f} m)")
        if self._script is None:
            self._current = np.asarray(observation.state["eef_state"], dtype=np.float64).copy()
            self._script = self._run()
        if self.calls + 1 >= self.spec.max_tool_calls:  # the last call is `done`
            self._log(f"tool-call budget of {self.spec.max_tool_calls} spent")
            return ActionChunk(actions=(), terminal=Termination("done", "oracle budget spent"))
        try:
            wp = next(self._script)
        except StopIteration:
            return ActionChunk(actions=(), terminal=Termination("done", "oracle script complete"))
        self.calls += 1
        target = np.clip(np.asarray(wp.target, dtype=np.float64), self._low, self._high)
        wp = replace(wp, target=target)
        assert self._current is not None
        steps = self._motion(wp)
        self._current = target
        self._log(f"call {self.calls}: {wp.label} -> {np.round(target, 3).tolist()} ({len(steps)} steps)")
        return ActionChunk(actions=tuple(Action(data=s) for s in steps), control_hz=self.spec.control_hz)

    def _motion(self, wp: Waypoint) -> list[np.ndarray]:
        return motion(self._current, wp, self.spec.control_hz)

    def _grasp(self, points, neighbours, table_z, com):
        return choose_grasp(points, neighbours, table_z, np.zeros(2), com)

    # ------------------------------------------------------------------ observation helpers

    def _log(self, msg: str) -> None:
        step = self._obs.extra.get("env_step") if self._obs is not None else None
        logger.info("[oracle step=%s] %s", step, msg)

    @property
    def _priv(self) -> Mapping[str, Any]:
        return self._obs.extra["privileged"]

    def _tcp(self) -> np.ndarray:
        return np.asarray(self._obs.state["eef_state"], dtype=np.float64)[:3]

    def _points(self, name: str) -> np.ndarray:
        points = self._priv.get("points", {}).get(name)
        if points is not None:
            return np.asarray(points, dtype=np.float64)
        return fallback_points(self._priv["objects"][name]["pos"])

    def _obstacles(self, exclude: set[str]) -> list:
        return [o for o in self._priv.get("obstacles", ()) if o[0] not in exclude]

    def _receptacle(self, name: str) -> Receptacle:
        receptacle = self._priv.get("receptacles", {}).get(name)
        if receptacle is not None:
            return receptacle
        x, y, top = (float(v) for v in self._priv["destinations"][name])
        return Receptacle(lo=np.array([x - 0.05, y - 0.05, top - 0.05]), hi=np.array([x + 0.05, y + 0.05, top]),
                          pos=np.zeros(3), rot=np.eye(3))

    def _done(self, i: int) -> bool:
        flags = self._priv.get("completion")
        flag = None if flags is None else flags[i]
        return self._placed.get(i, False) if flag is None else bool(flag)

    def _yaw_for(self, heading: float) -> float:
        """Gripper yaw whose finger axis lies along ``heading``, as close as possible to the current yaw."""
        assert self._current is not None
        yaw = nearest_equivalent(heading - float(self._priv.get("finger_heading", 0.0)), float(self._current[3]))
        if yaw > self._high[3]:
            yaw -= np.pi
        elif yaw < self._low[3]:
            yaw += np.pi
        return yaw

    def _wp(self, xyz, yaw: float | None = None, grip: float | None = None, **kw) -> Waypoint:
        assert self._current is not None
        yaw = float(self._current[3]) if yaw is None else yaw
        grip = float(self._current[4]) if grip is None else grip
        return Waypoint(np.array([xyz[0], xyz[1], xyz[2], yaw, grip], dtype=np.float64), **kw)

    def _gripper(self, closed: bool, hold_s: float) -> Waypoint:
        assert self._current is not None
        return self._wp(self._current[:3], grip=1.0 if closed else 0.0, hold_s=hold_s,
                        label="close" if closed else "open")

    # ------------------------------------------------------------------ task script

    def _run(self) -> Iterator[Waypoint]:
        goals = self.spec.goals
        for round_ in range(MAX_ROUNDS):
            for i, goal in enumerate(goals):
                if self._done(i):
                    continue
                if self._priv.get("sequential") and i > 0 and not self._done(i - 1):
                    break
                self._log(f"round {round_}: {goal.object} -> {goal.destination}")
                yield from self._pick_place(i, goal)
            if all(self._done(i) for i in range(len(goals))):
                break
        assert self._current is not None
        yield self._wp(self._current[:3], hold_s=FINISH_WAIT_S, label="wait for the success check")

    def _approach(self, wp: Waypoint, index: int, goal, kind: str, point: np.ndarray) -> Iterator[Waypoint]:
        """The move to the hover point above the grasp (``kind`` "grasp") or above the release spot
        ("place"); ``point`` is the grasp centre or the release spot on the destination. A hook for
        narrated variants (:class:`mrrobo.train.teacher.OracleTeacher`); here a single move."""
        yield wp

    def _pick_place(self, index: int, goal) -> Iterator[Waypoint]:
        assert self._current is not None
        name = goal.object
        points = self._points(name)
        table_z = float(self._priv["table_z"])
        neighbours = [np.zeros((0, 3))] + [self._points(n) for n in near(self._obstacles({name}), points)
                                           if n in self._priv.get("points", {})]
        com = self._priv["objects"][name].get("com")
        grasp, kind = self._grasp(points, np.concatenate(neighbours), table_z,
                                  None if com is None else np.asarray(com)[:2])
        yaw = self._yaw_for(grasp.closing_heading)
        cx, cy, gz = (float(v) for v in grasp.center)
        start = self._current[:3].copy()
        hover_z = max(grasp.top, path_top(start, [cx, cy], self._obstacles({name}), table_z, 0.07)) + CLEARANCE
        self._log(f"{name}: {kind} grasp at {np.round(grasp.center, 3).tolist()} width={grasp.width:.3f} "
                  f"top={grasp.top:.3f} hover_z={hover_z:.3f}")
        if self._current[4] >= 0.5:
            yield self._gripper(False, OPEN_S)
        if start[2] < hover_z - 0.01:
            yield self._wp([start[0], start[1], hover_z], label="rise")
        yield from self._approach(self._wp([cx, cy, hover_z], yaw, hold_s=TRANSIT_SETTLE_S, label="above the grasp"),
                                  index, goal, "grasp", np.array([cx, cy, gz]))
        yield self._wp([cx, cy, gz], slow_end=SLOW_ZONE, hold_s=SETTLE_S, label="descend")
        yield self._gripper(True, CLOSE_S)

        z_before = float(points[:, 2].min())
        expected_hang = gz - z_before  # TCP height above the object's lowest point
        lift_z = max(gz + SLOW_ZONE, grasp.top + 0.03 + CLEARANCE)
        if goal.destination is not None:  # rise straight to a height that likely clears the carry
            dest_top = self._receptacle(goal.destination).top
            lift_z = max(lift_z, dest_top + CLEARANCE + expected_hang)
        yield self._wp([cx, cy, lift_z], speed=FAST * 0.6, slow_start=SLOW_ZONE, hold_s=LIFT_SETTLE_S, label="lift")

        held = self._points(name)
        lifted = (float(held[:, 2].min()) - z_before >= LIFTED_DZ
                  or float(held[:, 2].mean() - points[:, 2].mean()) >= LIFTED_DZ + 0.01)
        if not lifted:
            self._log(f"{name}: grasp failed (lowest point {held[:, 2].min():.3f}, was {z_before:.3f})")
            yield self._gripper(False, OPEN_S)
            yield self._wp([cx, cy, hover_z], label="back off")
            return
        if goal.destination is None:  # a lift goal: hold it up
            self._placed[index] = True
            yield self._wp(self._current[:3], hold_s=1.0, label="hold")
            return
        hang = float(self._tcp()[2] - held[:, 2].min())
        if hang > expected_hang + SWING_DZ:  # tilted or swinging in the grasp: let it settle
            yield self._wp(self._current[:3], hold_s=0.8, label="let it settle")
            held = self._points(name)
            hang = float(self._tcp()[2] - held[:, 2].min())
        tcp = self._tcp()
        obj_xy = 0.5 * (held[:, :2].min(axis=0) + held[:, :2].max(axis=0))
        receptacle = self._receptacle(goal.destination)
        obj_heading, half_len, half_wid = principal_axis(held)
        turn, half_len, half_wid = align_turn(obj_heading, half_len, half_wid, receptacle.long_axis())
        place_yaw = float(np.clip(self._current[3] + turn, self._low[3], self._high[3]))
        turn = place_yaw - float(self._current[3])
        offset = rotate_xy(obj_xy - tcp[:2], turn)  # object centre from the TCP after turning
        occupants = receptacle.occupants(self._obstacles({goal.destination, name}), set())
        obstacles = self._obstacles({name})
        known = self._priv.get("points", {})
        dest_pts = self._points(goal.destination) if goal.destination in known else np.zeros((0, 3))
        other_pts = [self._points(n) for n, _, _ in obstacles if n != goal.destination and n in known]
        other_pts = np.concatenate(other_pts) if other_pts else np.zeros((0, 3))
        heading = obj_heading + turn

        def land_at(xy: np.ndarray) -> tuple[float | None, bool]:
            """Height the object first touches over ``xy``, and whether that is the destination itself
            (Arena counts a placement only with support force from the destination)."""
            on_dest = support_top(dest_pts, xy, half_len, half_wid, heading) if len(dest_pts) else None
            on_other = support_top(other_pts, xy, half_len, half_wid, heading) if len(other_pts) else None
            if on_other is None or (on_dest is not None and on_dest >= on_other - 0.005):
                return on_dest, on_dest is not None
            return on_other, False

        def penalty(xy: np.ndarray) -> float | None:
            height, on_dest = land_at(xy)
            return None if height is None else height + (0.0 if on_dest else OCCUPANT_PENALTY)

        drop_xy = receptacle.release_xy(half_len, half_wid, occupants, penalty)
        target_xy = drop_xy - offset
        carry_z = max(path_top(tcp, target_xy, obstacles, table_z, half_len + 0.04), receptacle.top) + CLEARANCE + hang
        if carry_z > self._high[2] - 0.01:  # hangs too low to carry over the destination: grasp it again
            self._log(f"{name}: hangs {hang:.3f} m in the grasp (expected {expected_hang:.3f}); regrasping")
            yield self._wp([tcp[0], tcp[1], z_before + hang + 0.01], speed=SLOW * 1.5, label="put down")
            yield self._gripper(False, OPEN_S)
            yield self._wp([tcp[0], tcp[1], hover_z], label="back off")
            return
        land = land_at(drop_xy)[0]
        land = receptacle.top if land is None else min(max(land, receptacle.bottom), receptacle.top)
        # Lower the object onto where it lands, but keep the fingertips within reach of the rim.
        release_z = max(land + RELEASE_GAP + hang, receptacle.top - MAX_HAND_DEPTH + FINGERTIP_BELOW_TCP)
        self._log(f"{name}: carry to {np.round(target_xy, 3).tolist()} top={receptacle.top:.3f} land={land:.3f} "
                  f"hang={hang:.3f} carry_z={carry_z:.3f} release_z={release_z:.3f}")
        if self._current[2] < carry_z - 0.01:
            yield self._wp([self._current[0], self._current[1], carry_z], label="rise to carry height")
        carry_z = max(carry_z, float(self._current[2]))
        yield from self._approach(self._wp([target_xy[0], target_xy[1], carry_z], place_yaw, speed=FAST * 0.8,
                                           hold_s=TRANSIT_SETTLE_S, label="carry"),
                                  index, goal, "place", np.array([drop_xy[0], drop_xy[1], receptacle.top]))
        yield self._wp([target_xy[0], target_xy[1], release_z], speed=SLOW * 1.5, hold_s=SETTLE_S, label="lower")
        yield self._gripper(False, RELEASE_WAIT_S)
        retreat_z = max(release_z + 0.05, receptacle.top + CLEARANCE + 0.03)
        yield self._wp([target_xy[0], target_xy[1], retreat_z], label="retreat")
        centre = self._points(name).mean(axis=0)
        self._placed[index] = receptacle.contains_xy(centre) and centre[2] > receptacle.bottom
        if self._placed[index] and not self._done(index):
            # Over the destination but not counted yet: Arena wants it at rest with support force.
            # Give the tracker time rather than pick a placed object back up.
            yield self._wp(self._current[:3], hold_s=TRACKER_WAIT_S, label="wait for the tracker")
        self._log(f"{name}: completion {self._priv.get('completion')}")


def oracle_policy(scene: str, **_: object) -> OraclePolicy:
    """Registry factory (entry point ``mrrobo_oracle``): ``-P scene=<task dir or scene.json>``.

    Pair it with ``--embodiment mrrobo_franka -E privileged=true``.
    """
    return OraclePolicy(SceneSpec.load(scene))
