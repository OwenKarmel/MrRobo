"""Scripted oracle for the EHSBench tasks, on the EHSBench embodiment's 12-D action: the counterpart of
:mod:`mrrobo.embodiments.oracle` (DROID) for two reBot B601-RS arms.

:class:`EHSBenchOraclePolicy` is an inspect-robots policy. Like :class:`~mrrobo.embodiments.oracle.OraclePolicy` it
reads the embodiment's privileged snapshot (``observation.extra["privileged"]``, see
:meth:`EHSBenchEmbodiment._privileged`: the vessel's and cap's poses, the racks, where the vessel may be set down,
completion) and ``observation.state["eef_state"]``, so build the embodiment with ``privileged=True``. Each chunk it
returns is one waypoint: both arms' ``[x, y, z, yaw, tilt, gripper]`` interpolated to their targets (a gripper change
is held until the motor has slewed it), and its observation at the end of the chunk is where it checks progress and
corrects (where the vessel really is in the hand; how far the cap has turned). Plans come from
:mod:`mrrobo.embodiments.ehsbench_plan` on the first ``act`` of an episode (0.1-6 s).

An empty hand's transit to a grasp is a straight line when the embodiment's IK can follow it clear of the scene;
otherwise a *go-to* (a jump in the action, which the IK layer slews in joint space in whatever arm configuration
reaches it: from the arms' home pose a grasp is in another configuration) to a staging pose back from and above the
pre-grasp, then a line. The oracle simulates the IK layer to choose a staging pose whose joint-space sweep misses
the table, the racks, the vessel and the other hand, and whose line on tracks. ``phase`` names the current waypoint.

    lift        one arm grips the vessel's body (a leaned grip for a racked tube, its fingers clear of the rack's
                well walls and of the wider cap) and lifts it 20 cm.
    pick_place  the same grip and lift, a carry to above the destination (a well of the empty rack, or the middle
                of the other taped section), a descent corrected by where the vessel is in the hand, then let go and
                back off.
    open        one arm holds the vessel; the other grips the cap with a leaned hand and turns it anticlockwise by
                orbiting the hand about the vessel's axis, regripping between strokes, until the cap has turned far
                enough to come free (``geometry.RELEASE_TURNS``, from the cap's yaw relative to the vessel), then
                lifts it off. A leaned hand, because no arm reaches a cap's height pointing straight down. The tube is
                first lifted out of its rack and handed over: the holder takes it low on its body, out of the turning
                hand's way.

    inspect-robots run --task mrrobo ... --policy mrrobo_ehsbench_oracle -P scene=lift_tube \\
        --embodiment mrrobo_ehsbench -E scene=lift_tube -E privileged=true
"""

from __future__ import annotations

import dataclasses
import logging
import math
from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy.spatial.transform import Rotation

from ehsbench.robot import READY
from mrrobo.embodiments import ehsbench_plan as P
from mrrobo.embodiments.ehsbench import (
    ACTION_LABELS,
    ARMS,
    CONTROL_HZ,
    GRIPPER_SPEED,
    IK_TOL,
    arm_slice,
    gripper_value,
    load_spec,
)
from mrrobo.embodiments.scene_spec import SceneSpec

logger = logging.getLogger(__name__)

CART_SPEED, SLOW_SPEED = 0.10, 0.035
"""Pinch-point speeds (m/s): transit, and the last centimetres before a grasp or a placement."""
ANGULAR_SPEED = 1.0
ORBIT_SPEED = 0.7
"""rad/s: turning or leaning the hand, and turning a cap."""
PEAK = 1.5
"""Moves follow a smoothstep: their peak speed is this times their mean."""
GRIP_SETTLE_S = 0.4
"""Hold after the gripper motor has finished slewing."""
SETTLE_S = 0.3
FINISH_WAIT_S = 2.0
ARRIVED = (3e-3, 0.03)
"""How close (m, rad) the hand must be to a go-to target before the script goes on."""
ARRIVE_CHECK_S, ARRIVE_MAX_S = 0.3, 8.0
STAGING = ((0.06, 0.06), (0.03, 0.08), (0.06, 0.12), (0.0, 0.12), (0.08, 0.02), (0.04, 0.03), (0.02, 0.02),
           (0.04, 0.0), (0.02, 0.0), (0.0, 0.0))
"""Where a transit ends, tried in order: (back along the approach axis, up) from the pre-grasp (m). The go-to's joint
path can sweep the hand anywhere between its ends, so it ends clear of the parts and the last stretch is a line."""


@dataclass(frozen=True)
class Waypoint:
    """One chunk: both arms to ``target`` (12-D), the slower arm's move setting the pace, then ``hold_s``."""

    target: np.ndarray
    speed: float = CART_SPEED
    angular_speed: float = ANGULAR_SPEED
    hold_s: float = 0.0
    label: str = ""
    goto: bool = False
    """Go to ``target`` in joint space (a transit with the hand empty and open), not along a line: the action jumps
    to it and the embodiment's IK layer slews the joints there in whatever configuration reaches it. A line from the
    arms' home pose to a grasp leaves the reachable workspace."""


def _smooth(s: float) -> float:
    s = min(max(s, 0.0), 1.0)
    return s * s * (3 - 2 * s)


def motion(start: np.ndarray, wp: Waypoint, control_hz: float = CONTROL_HZ) -> list[np.ndarray]:
    """Per-step 12-D targets for ``wp`` from ``start``: each arm's pinch point on a line and its yaw and tilt
    interpolated with it (smoothstep), grippers at their new value throughout (EHSBench slews them at the motor's
    speed), then ``hold_s``, lengthened until every gripper has slewed and settled."""
    start = np.asarray(start, dtype=np.float64)
    goal = np.asarray(wp.target, dtype=np.float64)
    move_s, grip_s = 0.0, 0.0
    for arm in ARMS:
        s, g = start[arm_slice(arm)], goal[arm_slice(arm)]
        move_s = max(move_s, float(np.linalg.norm(g[:3] - s[:3])) / wp.speed,
                     float(np.abs(g[3:5] - s[3:5]).max()) / wp.angular_speed)
        if abs(g[5] - s[5]) > 1e-9:
            grip_s = max(grip_s, abs(g[5] - s[5]) * 0.05 / GRIPPER_SPEED + GRIP_SETTLE_S)
    if wp.goto:
        return [goal.copy() for _ in range(max(1, int(round(max(wp.hold_s, ARRIVE_CHECK_S, grip_s) * control_hz))))]
    n = int(math.ceil(PEAK * move_s * control_hz)) if move_s > 1e-6 else 0
    steps = []
    for k in range(1, n + 1):
        point = goal.copy()
        frac = _smooth(k / n)
        for arm in ARMS:
            sl = arm_slice(arm)
            point[sl][:5] = start[sl][:5] + (goal[sl][:5] - start[sl][:5]) * frac
        steps.append(point)
    hold = max(wp.hold_s, grip_s - n / control_hz)
    steps += [goal.copy() for _ in range(int(round(hold * control_hz)))]
    return steps or [goal.copy()]


def cap_turn(objects: Mapping[str, Any]) -> float:
    """The cap's yaw relative to the vessel about its axis (rad, + unscrewing), as ``ehsbench.tasks.cap_relative``."""
    vessel = Rotation.from_quat(objects["vessel"]["quat"])
    x, y, z, w = (vessel.inv() * Rotation.from_quat(objects["cap"]["quat"])).as_quat()
    return math.remainder(2.0 * math.atan2(z, w), 2 * math.pi)


class EHSBenchOraclePolicy:
    """inspect-robots policy running the scripted EHSBench task on ``observation.extra["privileged"]``."""

    def __init__(self, spec: SceneSpec):
        from ehsbench import rig
        from ehsbench.tasks import TASKS
        from inspect_robots import ActionSemantics, Box, PolicyConfig, PolicyInfo

        self.spec = spec
        self.task = TASKS[spec.arena_env.removeprefix("ehsbench:")]
        self.iks = {arm: rig.arm_ik(arm) for arm in ARMS}
        self._low = np.asarray(spec.workspace_low, dtype=np.float64)
        self._high = np.asarray(spec.workspace_high, dtype=np.float64)
        self.config = PolicyConfig()
        self.info = PolicyInfo(
            name="mrrobo_ehsbench_oracle",
            action_space=Box(shape=(len(ACTION_LABELS),), low=self._low, high=self._high,
                             semantics=ActionSemantics(control_mode="eef_abs_pose", rotation_repr="none",
                                                       gripper="continuous", frame="base", dim_labels=ACTION_LABELS)),
            control_hz=spec.control_hz,
            terminal_actions=frozenset({"done"}),
        )
        self.reset(None)

    # ------------------------------------------------------------------ policy API

    def reset(self, scene) -> None:
        self._script: Iterator[Waypoint] | None = None
        self._obs: Any = None
        self._current: np.ndarray | None = None
        self.plan: P.Plan | None = None
        self.calls = 0
        self.phase = "start"
        self._turned = 0.0
        self._cap_yaw: float | None = None
        from ehsbench import rig

        self._q_seed = {arm: np.asarray(rig.HOME_Q[arm], dtype=np.float64).copy() for arm in ARMS}

    def act(self, observation):
        from inspect_robots import Action, ActionChunk, Termination

        self._obs = observation
        self._track_cap()
        if self._script is None:
            self._current = np.asarray(observation.state["eef_state"], dtype=np.float64).copy()
            self._script = self._run()
        try:
            wp = next(self._script)
        except StopIteration:
            self.phase = "done"
            return ActionChunk(actions=(), terminal=Termination("done", "oracle script complete"))
        self.calls += 1
        target = np.clip(np.asarray(wp.target, dtype=np.float64), self._low, self._high)
        wp = dataclasses.replace(wp, target=target)
        steps = motion(self._current, wp, self.spec.control_hz)
        self._current = target
        self.phase = wp.label
        self._log(f"call {self.calls}: {wp.label} ({len(steps)} steps)")
        return ActionChunk(actions=tuple(Action(data=s) for s in steps), control_hz=self.spec.control_hz)

    # ------------------------------------------------------------------ observation helpers

    def _log(self, msg: str) -> None:
        step = self._obs.extra.get("env_step") if self._obs is not None else None
        logger.info("[ehsbench oracle step=%s] %s", step, msg)

    @property
    def _priv(self) -> Mapping[str, Any]:
        return self._obs.extra["privileged"]

    def _vessel(self) -> np.ndarray:
        return np.asarray(self._priv["objects"]["vessel"]["pos"], dtype=np.float64)

    def _cap_center(self) -> np.ndarray:
        """The middle of the cap's skirt (the cap's origin is its top centre)."""
        cap = self._priv["objects"]["cap"]
        return np.asarray(cap["pos"], dtype=np.float64) - Rotation.from_quat(cap["quat"]).apply((0.0, 0.0, 0.0195 / 2))

    def _track_cap(self) -> None:
        """Accumulate the cap's unscrewing turn from its yaw relative to the vessel (read at every chunk's end:
        no chunk turns it half a turn)."""
        if self.task.capability != "open" or self._obs is None:
            return
        objects = self._priv.get("objects", {})
        if "cap" not in objects or "vessel" not in objects:
            return
        yaw = cap_turn(objects)
        if self._cap_yaw is not None:
            self._turned += math.remainder(yaw - self._cap_yaw, 2 * math.pi)
        self._cap_yaw = yaw

    def _plan_input(self) -> P.PlanInput:
        priv = self._priv
        racks = [P.Rack(float(r["pos"][0]), float(r["pos"][1]), float(r["yaw"])) for r in priv.get("racks", {}).values()]
        targets = [np.asarray(t, dtype=np.float64) for t in priv.get("destinations", {}).get("vessel", [])]
        return P.PlanInput(self.task, self._vessel(), racks, targets)

    # ------------------------------------------------------------------ waypoints

    def _hand(self, arm: str) -> tuple[np.ndarray, float, float, float]:
        """The arm's commanded pinch point, yaw, tilt and gripper value."""
        a = self._current[arm_slice(arm)]
        return a[:3].copy(), float(a[3]), float(a[4]), float(a[5])

    def _rot(self, arm: str, yaw: float, tilt: float) -> np.ndarray:
        return self.iks[arm].grasp_rotation(yaw=yaw, tilt=tilt)

    def _wp(self, moves: Mapping[str, tuple], label: str, **kw) -> Waypoint:
        """A waypoint moving ``moves`` ({arm: (pos, yaw, tilt, gripper)}, None keeping that value); other arms hold."""
        target = self._current.copy()
        for arm, (pos, yaw, tilt, grip) in moves.items():
            a = target[arm_slice(arm)]
            if pos is not None:
                a[:3] = pos
            if yaw is not None:
                a[3] = yaw
            if tilt is not None:
                a[4] = tilt
            if grip is not None:
                a[5] = grip
        return Waypoint(target, label=label, **kw)

    def _move(self, arm: str, pos, yaw=None, tilt=None, grip=None, label: str = "", **kw) -> Waypoint:
        return self._wp({arm: (pos, yaw, tilt, grip)}, f"{arm}: {label}", **kw)

    def _goto(self, arm: str, pos, yaw, tilt, grip, label: str) -> Iterator[Waypoint]:
        """Go to the pose in joint space, opening the gripper on the way, and wait (reading ``eef_state``) until the
        hand is there."""
        wp = self._move(arm, pos, yaw, tilt, grip, label=label, goto=True)
        yield wp
        for _ in range(int(ARRIVE_MAX_S / ARRIVE_CHECK_S)):
            if self._arrived(arm):
                return
            yield dataclasses.replace(wp, label=f"{wp.label} (on the way)", hold_s=0.0)
        self._log(f"{arm} did not reach its go-to target for {label}")

    def _arrived(self, arm: str) -> bool:
        have = np.asarray(self._obs.state["eef_state"], dtype=np.float64)[arm_slice(arm)]
        want = self._current[arm_slice(arm)]
        yaw = math.remainder(have[3] - want[3], 2 * math.pi)
        return (float(np.linalg.norm(have[:3] - want[:3])) < ARRIVED[0]
                and max(abs(yaw), abs(have[4] - want[4])) < ARRIVED[1])

    def _gripper(self, arm: str, travel: float, label: str) -> Waypoint:
        return self._move(arm, None, grip=gripper_value(travel), label=label)

    def _staged(self, arm: str, pregrasp, yaw: float, tilt: float, grip: float, label: str) -> Iterator[Waypoint]:
        """Go to a staging pose back from and above ``pregrasp`` in joint space, then along a line to it."""
        rot = self._rot(arm, yaw, tilt)
        if self._line_clear(arm, pregrasp, yaw, tilt, 0.05 * (1 - grip)):
            yield self._move(arm, None, grip=grip, label=f"open for {label}")
            yield self._move(arm, pregrasp, yaw, tilt, label=label)
            return
        for back, up in STAGING:
            stage = np.asarray(pregrasp, dtype=np.float64) - rot[:, 0] * back + (0.0, 0.0, up)
            if self._trackable(arm, stage, pregrasp, yaw, tilt, 0.05 * (1 - grip)):
                break
            logger.debug("%s: staging %.2f back %.2f up for %s: %s", arm, back, up, label, self._why)
        else:
            here = np.asarray(self._obs.state["eef_state"], dtype=np.float64)[arm_slice(arm)][:3]
            for up in (0.0, 0.05, 0.10):   # turn the hand where it is, then a line
                stage = here + (0.0, 0.0, up)
                if self._trackable(arm, stage, pregrasp, yaw, tilt, 0.05 * (1 - grip)):
                    break
            else:
                self._log(f"{arm}: no checked path to the pre-grasp for {label}; going straight there")
                stage = np.asarray(pregrasp, dtype=np.float64)
        yield from self._goto(arm, stage, yaw, tilt, grip, label)
        if float(np.linalg.norm(stage - np.asarray(pregrasp))) > 1e-6:
            yield self._move(arm, pregrasp, label=f"{label}: close in", speed=CART_SPEED)

    def _trackable(self, arm: str, stage, pregrasp, yaw: float, tilt: float, gap: float) -> bool:
        """Whether the embodiment's IK layer gets the hand from where it is to ``stage`` without the joint-space
        sweep hitting the table, a rack, the vessel or the other hand, and then follows the line on to ``pregrasp``
        without a miss. Simulates :class:`ArmIKLayer` from the arm's estimated joints."""
        from mrrobo.embodiments.ehsbench import ArmIKLayer

        start = self._q_estimate(arm)
        layer = ArmIKLayer({arm: self.iks[arm]}, {a: start for a in ARMS})
        a, b = self._current.copy(), self._current.copy()
        a[arm_slice(arm)][:5] = [*stage, yaw, tilt]
        b[arm_slice(arm)][:5] = [*pregrasp, yaw, tilt]
        scene = self._scene(arm)
        layer.solve_arm(arm, a[arm_slice(arm)])
        if layer.failed[arm]:
            self._why = "staging unreachable"
            return False
        goal = layer._goal[arm]
        clear = False   # a hand that starts touching something (letting go of it) is let off until it is clear
        for k in range(200):
            q = layer.q[arm]
            if k % 3 == 0 or np.allclose(q, goal):
                pos, rot = self.iks[arm].fk(q)
                if scene.hits(pos, rot, gap):
                    if clear:
                        self._why = f"sweep hits at step {k}"
                        return False
                else:
                    clear = True
            if np.allclose(q, goal):
                break
            layer.solve_arm(arm, a[arm_slice(arm)])
        for k, step in enumerate(motion(a, Waypoint(b))):
            q = layer.solve_arm(arm, step[arm_slice(arm)])
            if layer.failed[arm]:
                self._why = "line misses"
                return False
            if k % 3 == 0:
                pos, rot = self.iks[arm].fk(q)
                if scene.hits(pos, rot, gap) and clear:
                    self._why = f"line hits at step {k}"
                    return False
        self._q_seed[arm] = layer.q[arm].copy()
        return True

    def _line_clear(self, arm: str, goal, yaw: float, tilt: float, gap: float) -> bool:
        """Whether a straight move from where the hand is to ``goal`` tracks without an IK miss or a hit."""
        from mrrobo.embodiments.ehsbench import ArmIKLayer

        layer = ArmIKLayer({arm: self.iks[arm]}, {a: self._q_estimate(arm) for a in ARMS})
        b = self._current.copy()
        b[arm_slice(arm)][:5] = [*goal, yaw, tilt]
        scene, clear = self._scene(arm), False
        for k, step in enumerate(motion(self._current, Waypoint(b))):
            q = layer.solve_arm(arm, step[arm_slice(arm)])
            if layer.failed[arm]:
                return False
            if k % 3 == 0:
                pos, rot = self.iks[arm].fk(q)
                if scene.hits(pos, rot, gap):
                    if clear:
                        return False
                else:
                    clear = True
        self._q_seed[arm] = layer.q[arm].copy()
        return True

    def _q_estimate(self, arm: str) -> np.ndarray:
        """The arm's joints, as IK of its measured hand pose seeded from the arm's last known configuration."""
        have = np.asarray(self._obs.state["eef_state"], dtype=np.float64)[arm_slice(arm)]
        ik = self.iks[arm]
        q, perr, aerr = ik.solve(have[:3], self._rot(arm, have[3], have[4]), self._q_seed[arm], iters=200)
        return q if perr < IK_TOL[0] and aerr < IK_TOL[1] else self._q_seed[arm].copy()

    def _scene(self, arm: str) -> P.Scene:
        """What the moving hand must miss: the racks, the vessel where it stands, the table, the other hand."""
        other = ARMS[1 - ARMS.index(arm)]
        o = np.asarray(self._obs.state["eef_state"], dtype=np.float64)[arm_slice(other)]
        racks = [P.Rack(float(r["pos"][0]), float(r["pos"][1]), float(r["yaw"])) for r in self._priv.get("racks", {}).values()]
        return P.Scene(racks=racks, vessels=[(self.task.vessel, self._vessel())],
                       hands=[(o[:3], self._rot(other, o[3], o[4]), 0.05 * (1 - o[5]))])

    def _approach_and_grip(self, grip: P.Grip, what: str) -> Iterator[Waypoint]:
        arm = grip.arm
        yield from self._staged(arm, grip.pregrasp, grip.yaw, grip.tilt, gripper_value(grip.gap), f"reach for the {what}")
        yield self._move(arm, grip.pos, label=f"approach the {what}", speed=SLOW_SPEED)
        yield self._gripper(arm, grip.closed, f"grip the {what}")

    def _release(self, grip: P.Grip, what: str) -> Iterator[Waypoint]:
        arm = grip.arm
        yield self._gripper(arm, grip.gap, f"let go of the {what}")
        pos, yaw, tilt, _ = self._hand(arm)
        yield self._move(arm, pos - self._rot(arm, yaw, tilt)[:, 0] * P.APPROACH, label="back off", speed=SLOW_SPEED)

    # ------------------------------------------------------------------ task scripts

    def _run(self) -> Iterator[Waypoint]:
        try:
            self.plan = P.plan(self._plan_input(), self.iks)
        except RuntimeError as error:
            self._log(f"no plan: {error}")
            return
        self._log(f"plan: {self.plan.describe()}")
        script = {"lift": self._lift, "pick_place": self._pick_place, "open": self._open}[self.task.capability]
        yield from script()
        yield self._wp({}, "wait for the success check", hold_s=FINISH_WAIT_S)

    def _lift(self) -> Iterator[Waypoint]:
        grip = self.plan.grip
        what = self._name()
        yield from self._approach_and_grip(grip, what)
        yield self._move(grip.arm, grip.pos + (0, 0, P.LIFT), label=f"lift the {what}")
        self._check_lifted(P.LIFT)

    def _name(self) -> str:
        return "tube" if self.task.vessel == "tube_50ml" else "bottle"

    def _pick_place(self) -> Iterator[Waypoint]:
        p, what = self.plan, self._name()
        grip, place, arm = p.grip, p.place, p.grip.arm
        lift = P.CARRY_HEIGHT[self.task.vessel]
        yield from self._approach_and_grip(grip, what)
        yield self._move(arm, grip.pos + (0, 0, lift), label=f"lift the {what}")
        if not self._check_lifted(lift):
            return
        yield self._move(arm, place.pos + (0, 0, lift), place.yaw, place.tilt, label=f"carry the {what}")
        drop = P.PLACE_DROP[self.task.vessel]
        for _ in range(2):   # where the vessel really is in the hand, read once the hand has settled
            pos, _, _, _ = self._hand(arm)
            error = p.target + (0, 0, lift + drop) - self._vessel()
            yield self._move(arm, pos + error, label=f"line up ({1000 * np.linalg.norm(error[:2]):.0f} mm off)",
                             speed=SLOW_SPEED, hold_s=SETTLE_S)
        pos, _, _, _ = self._hand(arm)
        yield self._move(arm, pos - (0, 0, lift), label=f"set the {what} down", speed=SLOW_SPEED, hold_s=SETTLE_S)
        yield from self._release(grip, what)
        pos, _, _, _ = self._hand(arm)
        yield self._move(arm, pos + (0, 0, 0.06), label="clear")

    def _open(self) -> Iterator[Waypoint]:
        from ehsbench import geometry as geo

        p, what = self.plan, self._name()
        g = geo.VESSELS[self.task.vessel]
        arm, holder = p.arm, p.holder
        if self.task.vessel == "tube_50ml":
            grip = p.grip
            yield from self._approach_and_grip(grip, what)
            yield self._move(arm, grip.pos + (0, 0, 0.08), label=f"lift the {what} out")
            if not self._check_lifted(0.08):
                return
            yield self._move(arm, grip.pos + (p.target - self._vessel_start), label=f"bring the {what} up",
                             hold_s=SETTLE_S)
            for _ in range(2):   # the holder's grip is planned at the edge of its reach: bring the tube to it
                pos, _, _, _ = self._hand(arm)
                error = p.target - self._vessel()
                yield self._move(arm, pos + error, label=f"line up for the handover ({1000 * np.linalg.norm(error):.0f} mm off)",
                                 speed=SLOW_SPEED, hold_s=SETTLE_S)
            yield from self._approach_and_grip(holder, what)
            yield from self._release(grip, what)
            pos, _, _, _ = self._hand(arm)
            yield self._move(arm, pos + (0, 0, 0.04), label="clear")
        else:
            yield from self._approach_and_grip(holder, what)
        tw = p.twist
        lo, hi, tilt = tw["lo"], tw["hi"], tw["tilt"]
        gap = g.cap_radius + P.CLEARANCE
        needed = 2 * math.pi * geo.RELEASE_TURNS + P.TURN_MARGIN
        rot = self._rot(arm, lo, tilt)
        yield from self._staged(arm, self._cap_center() - rot[:, 0] * P.APPROACH, lo, tilt, gripper_value(gap), "to the cap")
        self._turned = 0.0
        for stroke in range(P.MAX_STROKES):
            center = self._cap_center()
            yield self._move(arm, center, lo, tilt, label=f"grip the cap ({stroke + 1})", speed=SLOW_SPEED)
            yield self._gripper(arm, P.GRIP_CLOSED, "close on the cap")
            rise = geo.threads.PITCH * (hi - lo) / (2 * math.pi)
            yield self._move(arm, center + (0, 0, rise), hi, tilt, label=f"turn the cap ({math.degrees(self._turned):.0f} deg so far)",
                             angular_speed=ORBIT_SPEED, hold_s=SETTLE_S)
            if self._turned >= needed:
                break
            yield self._gripper(arm, gap, "let go of the cap")
            yield self._move(arm, self._cap_center(), lo, tilt, label="turn back", angular_speed=2 * ORBIT_SPEED)
        pos, yaw, tilt_now, _ = self._hand(arm)
        axis = Rotation.from_quat(self._priv["objects"]["vessel"]["quat"]).apply((0.0, 0.0, 1.0))
        yield self._move(arm, pos + axis * P.CAP_LIFT, label=f"lift the cap off ({math.degrees(self._turned):.0f} deg turned)",
                         speed=SLOW_SPEED)

    def _check_lifted(self, lift: float) -> bool:
        """Whether the vessel has risen with the hand (at least half of ``lift``); logs it when it has not."""
        rose = float(self._vessel()[2] - self._vessel_start[2])
        if rose < 0.5 * lift:
            self.phase = f"lost the {self._name()}"
            self._log(f"the {self._name()} rose {1000 * rose:.0f} mm of {1000 * lift:.0f}: not in the hand, stopping")
            return False
        return True

    @property
    def _vessel_start(self) -> np.ndarray:
        return self.plan.grip.pos - (0, 0, self.plan.grip.height)


def ehsbench_oracle_policy(scene: str, **_: object) -> EHSBenchOraclePolicy:
    """Registry factory (entry point ``mrrobo_ehsbench_oracle``): ``-P scene=<EHSBench task id, task dir or
    scene.json>``. Pair it with ``--embodiment mrrobo_ehsbench -E privileged=true``."""
    return EHSBenchOraclePolicy(load_spec(scene))
