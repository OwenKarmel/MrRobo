"""Teacher demonstrations: the scripted oracle drives the unmodified LLM agent loop.

:class:`TeacherAgentPolicy` is the inspect-robots LLM agent with one change: before each request
to the proxy it adds the scripted oracle's next tool call (``TEACHER_FIELD``). The proxy records
that call as the turn instead of sampling one (:meth:`mrrobo.proxy.server.Proxy.complete`), so
the episode's token log has exactly the prompts, images, tool definitions and history the policy
sees in RL, with the oracle's calls as the sampled tokens: a supervised example in the policy's
own format. Everything else (tool execution, motion interpolation at the agent's speed, the tool
call budget, narration) is the agent's own code, so a demonstration only succeeds if the oracle's
calls work through the agent's interface.

The oracle reads the embodiment's privileged snapshot, so the worker builds the embodiment with
``privileged=True`` for teacher jobs; the agent's prompt never contains it.

:class:`TeacherOptions` (all off by default, which reproduces the original demonstrations) make
the calls teach looking rather than only moving:

- ``grounded_notes``: each approach's note says where the target is in the scene camera's image
  (the true position projected with the sim's camera model, in the agent's pixel convention:
  256 px, origin top-left, x right, y down) and the coordinates the hand goes to.
- ``note_first``: ``note`` comes before ``targets``/``seconds`` in the arguments, so the reasoning
  tokens precede the numbers.
- ``approach_error``: noise injection (as in DART). The first approach over an object misses by a
  random 2-5 cm (seeded by the task and episode seed), a ``sleep`` lets the arm settle there (it
  trails a fast move by several cm), then a correction ``move_to`` reads the miss off the wrist image ("In the wrist image the banana is left of the fingers by about 3 cm; adjust
  y +0.03.") and moves to the true hover point. ``correct_place`` does the same over the
  destination. A miss is injected only while the tool-call budget leaves room for it.
"""

from __future__ import annotations

import dataclasses
import json
import math
import zlib
from typing import Any

import logging

import httpx
import numpy as np

from mrrobo.embodiments.oracle import TRANSIT_SETTLE_S, OraclePolicy, Waypoint
from mrrobo.embodiments.pick_place import CLEARANCE, path_top
from mrrobo.embodiments.projection import CameraModel, image_direction
from mrrobo.embodiments.scene_spec import ACTION_LABELS, SceneSpec

logger = logging.getLogger(__name__)

TEACHER_FIELD = "mrrobo_teacher"  # the proxy's mrrobo.proxy.server.TEACHER_FIELD

NOTES = {
    "rise": "The hand is low; rise to a safe height before heading for the {obj}.",
    "above the grasp": "Move above the {obj} and turn the fingers across it.",
    "descend": "Lower the open gripper around the {obj}.",
    "close": "The fingers are around the {obj}; close the gripper.",
    "lift": "Lift the {obj} off the table.",
    "back off": "The {obj} did not come up with the gripper; back off and try again.",
    "hold": "Hold the {obj} up.",
    "let it settle": "The {obj} is swinging in the grasp; wait for it to settle.",
    "put down": "The {obj} hangs too low to carry; put it back down to grasp it again.",
    "rise to carry height": "Raise the {obj} high enough to clear everything on the way.",
    "carry": "Carry the {obj} over the {dest}.",
    "lower": "Lower the {obj} into the {dest}.",
    "open": "Release the {obj}.",
    "retreat": "Move the hand up and away from the {dest}.",
    "wait for the tracker": "The {obj} is in the {dest}; wait for it to come to rest.",
    "wait for the success check": "All objects are placed; hold still.",
}
"""The ``note`` argument of each call, by oracle step: fixed phrases standing in for an LLM's."""

SETTLE_AFTER_MOVE_S = 0.5
"""An oracle move whose hold is at least this long is followed by a ``sleep`` for that hold (the
agent's ``move_to`` ends at its target with no pause). Gripper changes need none: the agent
interpolates the gripper over several seconds at its speed limit."""
MIN_SLEEP_S = 0.5


PIXEL_CONVENTION = "Pixels are (x right, y down) from the top-left corner of the {px}-px images. "
"""Said once per episode, in the first note that gives pixel coordinates."""
GROUNDED = {
    "grasp": "The {obj} is at about ({u}, {v}) in the {cam} image, so the hand goes to x≈{x:.2f}, y≈{y:.2f}; "
             "move above it and turn the fingers across it.",
    "place": "The {dest} is at about ({u}, {v}) in the {cam} image, so the hand goes to x≈{x:.2f}, y≈{y:.2f}; "
             "carry the {obj} over it.",
}
UNSEEN = {
    "grasp": "The {obj} is not in view of the {cam} image; from the earlier views the hand goes to "
             "x≈{x:.2f}, y≈{y:.2f}; move above it and turn the fingers across it.",
    "place": "The {dest} is not in view of the {cam} image; from the earlier views the hand goes to "
             "x≈{x:.2f}, y≈{y:.2f}; carry the {obj} over it.",
}
CORRECT = {
    "grasp": "In the wrist image the {obj} is {where} the fingers by about {cm} cm; adjust {delta}.",
    "place": "In the wrist image the {dest} is {where} the spot under the {obj} by about {cm} cm; adjust {delta}.",
}
SETTLE = {
    "grasp": "The hand is still moving; let it settle over the {obj} before reading the wrist image.",
    "place": "The hand is still moving; let it settle over the {dest} before reading the wrist image.",
}
CORRECT_BLIND = {
    "grasp": "The hand is about {cm} cm off the {obj}; adjust {delta}.",
    "place": "The {obj} is about {cm} cm off the {dest}; adjust {delta}.",
}
RELATIVE = {
    "grasp": "In the {cam} image the {obj} is {where} the spot under the gripper, about {cm} cm away; move {delta}{turn}.",
    "place": "In the {cam} image the {dest} is {where} the spot under the {obj}, about {cm} cm away; move {delta}{turn}.",
}
RELATIVE_BLIND = {
    "grasp": "The {obj} is about {cm} cm from the spot under the gripper; move {delta}{turn}.",
    "place": "The {dest} is about {cm} cm from the spot under the {obj}; move {delta}{turn}.",
}
CHECK = {
    "grasp": "Let the hand settle, then check where the {obj} is from the gripper.",
    "place": "Let the hand settle, then check where the {dest} is from the {obj}.",
}
ALIGNED = {
    "descend": "The {obj} is centred under the gripper. Lower the open gripper around it.",
    "lower": "The {obj} is over the {dest}. Lower it in.",
}
MISS_COUNTS = {"grasp": (0.4, 0.4, 0.2), "place": (0.5, 0.5)}
"""``relative_notes``: chance of 0, 1, 2 deliberate misses before the right approach."""
MAX_PLACE_MISS = 0.08
LOOK_RANGE = (0.02, 0.35)
"""``look_only``: horizontal start distance from the grasp (m), log-uniform."""
LOOK_ALIGNED = 0.12
"""``look_only``: share of episodes that start on target, where the right call is to descend."""
WRIST_CLEAR = 0.66
"""The gripper fills the wrist image below this share of its height: targets there are hidden."""
ON_TARGET = (0.01, 0.1, 0.03)
"""Hover error (horizontal m, yaw rad, height m) under which no approach move is needed."""

CALLS_AFTER_APPROACH = {"grasp": 10, "place": 6}
"""Calls an approach usually still needs to finish its goal, itself and ``done`` included (grasp: approach,
descend, close, lift, settle, carry, lower, open, retreat, done; place: carry .. done and a tracker wait)."""


@dataclasses.dataclass(frozen=True)
class TeacherOptions:
    """How the teacher narrates and perturbs the oracle (all off: the original demonstrations)."""

    grounded_notes: bool = False
    note_first: bool = False
    approach_error: tuple[float, float] = (0.0, 0.0)
    """Range (m) of the horizontal miss of the first approach over an object; (0, 0): no miss."""
    correct_place: bool = False
    """Also miss and correct the approach over the destination."""
    settle_s: float = 1.0
    """Pause after a deliberate miss so the arm reaches it before the wrist image is read; 0: none."""
    reserve_calls_per_goal: int = 10
    """Calls kept free for every other unfinished goal before a miss is injected."""
    relative_notes: bool = False
    look_only: bool = False
    seed: int = 0
    """The episode seed: the misses are a function of it."""

    @classmethod
    def from_json(cls, data: dict[str, Any] | None) -> TeacherOptions:
        data = dict(data or {})
        if "approach_error" in data:
            data["approach_error"] = tuple(float(v) for v in data["approach_error"])
        return cls(**data)


def _phrase(label: str, goal: Any) -> str:
    obj, dest = _names(goal)
    return NOTES.get(label, label).format(obj=obj, dest=dest)


def _names(goal: Any) -> tuple[str, str]:
    obj = goal.object.replace("_", " ") if goal else "object"
    dest = (goal.destination or "destination").replace("_", " ") if goal else "destination"
    return obj, dest


def _signed(v: float) -> str:
    return f"{v:+.2f}"


def scene_camera(cameras: dict[str, Any]) -> str | None:
    """The fixed scene camera the agent sees (``external`` on DROID, ``front`` elsewhere)."""
    names = [n for n in cameras if n != "wrist"]
    return names[0] if names else None


def grounded_note(kind: str, goal: Any, cam_name: str, cam: CameraModel, point: np.ndarray,
                  hand_xy: np.ndarray) -> str:
    """Where ``point`` is in the scene image, and the hand position ``hand_xy`` that follows."""
    obj, dest = _names(goal)
    px = cam.pixel(point)
    fmt = dict(obj=obj, dest=dest, cam=cam_name, x=float(hand_xy[0]) + 0.0, y=float(hand_xy[1]) + 0.0)
    if px is None:
        return UNSEEN[kind].format(**fmt)
    return GROUNDED[kind].format(u=px[0], v=px[1], **fmt)


def correction_note(kind: str, goal: Any, wrist: CameraModel | None, point: np.ndarray, hand_xy: np.ndarray,
                    target_xy: np.ndarray) -> str:
    """The wrist-image reading of a miss and the move that fixes it.

    ``point`` is the true target on the object (grasp centre) or destination (release spot);
    ``hand_xy`` the measured TCP and ``target_xy`` the TCP position that puts the hand on target.
    The miss is ``target_xy - hand_xy``; what is now under the hand (fingers, or the held object)
    sits at ``point`` minus the miss. Both points are projected into the wrist image to name the
    direction in which the target appears."""
    obj, dest = _names(goal)
    miss = np.asarray(target_xy, float)[:2] - np.asarray(hand_xy, float)[:2]
    cm = max(1, int(round(100 * float(np.linalg.norm(miss)))))
    parts = [f"{label} {_signed(v)}" for label, v in zip("xy", miss) if abs(v) >= 0.005]
    delta = ", ".join(parts) or f"x {_signed(miss[0])}, y {_signed(miss[1])}"
    point = np.asarray(point, float)
    under_hand = point.copy()
    under_hand[:2] -= miss
    seen = image_direction(wrist, point, under_hand) if wrist is not None else None
    if seen is None:
        return CORRECT_BLIND[kind].format(obj=obj, dest=dest, cm=cm, delta=delta)
    return CORRECT[kind].format(obj=obj, dest=dest, where=seen[0], cm=cm, delta=delta)


def relative_note(kind: str, goal: Any, cams: dict[str, CameraModel], point: np.ndarray, hand: np.ndarray,
                  target: np.ndarray) -> str:
    """Where the target is from the spot under the hand, in the wrist image when both are in view
    there, else in the scene image, and the move that brings the hand over it."""
    obj, dest = _names(goal)
    move = np.asarray(target, float)[:2] - np.asarray(hand, float)[:2]
    under = np.asarray(point, float).copy()
    under[:2] -= move
    parts = [f"{label} {_signed(v)}" for label, v in zip("xy", move) if abs(v) >= 0.005]
    turn = kind == "grasp" and abs(float(target[3]) - float(hand[3])) > 0.1
    fmt = dict(obj=obj, dest=dest, cm=max(1, int(round(100 * float(np.linalg.norm(move))))),
               delta=", ".join(parts) or f"x {_signed(move[0])}, y {_signed(move[1])}",
               turn=" and turn the fingers across it" if turn else "")
    scene = scene_camera(cams)
    for name in ("wrist", scene):
        cam = cams.get(name) if name else None
        px = cam.pixel(point) if cam is not None else None
        if px is None or (name == "wrist" and (cam.pixel(under) is None or px[1] > WRIST_CLEAR * cam.height)):
            continue
        seen = image_direction(cam, point, under)
        if seen is not None:
            return RELATIVE[kind].format(cam=name, where=seen[0], **fmt)
    return RELATIVE_BLIND[kind].format(**fmt)


def miss_offset(seed: int, index: int, kind: str, attempt: int, lo: float, hi: float, task: str = "") -> np.ndarray:
    """The deliberate horizontal miss (m) of one approach: a function of the task, the episode seed,
    the goal, the approach kind and the attempt."""
    rng = np.random.default_rng([zlib.crc32(task.encode()), int(seed) & 0xFFFFFFFF, index,
                                 0 if kind == "grasp" else 1, attempt])
    r = rng.uniform(lo, hi)
    a = rng.uniform(0.0, 2 * math.pi)
    return np.array([r * math.cos(a), r * math.sin(a)])


class OracleTeacher:
    """Turns the oracle's waypoints into agent tool calls, one per request."""

    options = TeacherOptions()
    emitted = 0
    said_convention = False

    def __init__(self, spec: SceneSpec, options: TeacherOptions | None = None):
        self.options = options or TeacherOptions()
        self.budget = spec.max_tool_calls
        # The agent enforces the real tool-call budget (it also counts the added sleeps).
        self.oracle = _TrackedOracle(dataclasses.replace(spec, max_tool_calls=10**6))
        self.oracle.teacher = self
        self.queue: list[dict[str, Any]] = []
        self.commanded: np.ndarray | None = None
        self.observation: Any = None
        self.emitted = 0
        self.said_convention = False

    def reset(self) -> None:
        self.oracle.reset(None)
        self.queue = []
        self.commanded = None
        self.emitted = 0
        self.said_convention = False

    def next_call(self) -> dict[str, Any]:
        """The next tool call, ``{"name", "arguments"}``, for the latest observation."""
        if not self.queue:
            self.queue = self._calls_for_next_waypoint()
        self.emitted += 1
        return self.queue.pop(0)

    def _call(self, name: str, value_key: str, value: Any, note: str, train: bool = True) -> dict[str, Any]:
        args = {"note": note, value_key: value} if self.options.note_first else {value_key: value, "note": note}
        return {"name": name, "arguments": args, **({} if train else {"train": False})}

    def start_pose(self, observation: Any) -> np.ndarray | None:
        """``look_only``: a random hand pose around the first grasp, clear of everything below it."""
        if not self.options.look_only:
            return None
        plan = _TrackedOracle(self.oracle.spec)
        for _ in range(4):
            plan.act(observation)
            if plan.last_wp.label == "above the grasp":
                break
        else:
            return None
        hover = np.asarray(plan.last_wp.target, dtype=np.float64)
        rng = np.random.default_rng([zlib.crc32(self.oracle.spec.task_name.encode()), self.options.seed, 2])
        if rng.random() < LOOK_ALIGNED:
            start = hover.copy()
            start[:2] += rng.uniform(-0.004, 0.004, 2)
            return start
        lo, hi = np.log(LOOK_RANGE)
        for _ in range(50):
            r, a = np.exp(rng.uniform(lo, hi)), rng.uniform(0, 2 * math.pi)
            xy = hover[:2] + r * np.array([math.cos(a), math.sin(a)])
            if np.all(xy >= plan._low[:2]) and np.all(xy <= plan._high[:2]):
                break
        else:
            return None
        clear = path_top(xy, hover[:2], plan._obstacles(set()), float(plan._priv["table_z"]), 0.07) + CLEARANCE
        z = max(hover[2], clear) + rng.choice([0.0, rng.uniform(0.0, 0.25)])
        home = float(observation.state["eef_state"][3])
        yaw = rng.choice([home, hover[3], home + rng.uniform(-0.8, 0.8)])
        return np.array([*xy, z, yaw, 0.0])

    def _cameras(self) -> dict[str, Any]:
        priv = getattr(self.observation, "extra", {}).get("privileged") if self.observation is not None else None
        if priv is None:
            return {}
        try:
            cams = priv["cameras"]
        except KeyError:
            return {}
        return {n: c if isinstance(c, CameraModel) else CameraModel.from_json(c) for n, c in cams.items()}

    def _note(self, wp: Waypoint, target: np.ndarray) -> str:
        info, goal = wp.info, self.oracle.goal
        if self.options.relative_notes:
            if wp.label in ALIGNED:
                obj, dest = _names(goal)
                return ALIGNED[wp.label].format(obj=obj, dest=dest)
            if not info:
                return _phrase(wp.label, goal)
            if info["step"] == "settle":
                obj, dest = _names(goal)
                return CHECK[info["kind"]].format(obj=obj, dest=dest)
            hand = np.asarray(self.observation.state["eef_state"], dtype=np.float64)
            cams = self._cameras()
            # A miss is narrated as the wrong reading that would have led to it.
            point = info["point"] + np.array([*info.get("miss", (0.0, 0.0)), 0.0])
            logger.info("teacher geometry %s", json.dumps({
                "step": info["step"], "kind": info["kind"], "point": info["point"].tolist(), "hand": hand.tolist(),
                "target": target.tolist(), "seed": self.options.seed, "task": self.oracle.spec.task_name,
                "cameras": {n: c.to_json() for n, c in cams.items()}}))
            return relative_note(info["kind"], goal, cams, point, hand, target)
        if not info or not (self.options.grounded_notes or info["step"] in ("correct", "settle")):
            return _phrase(wp.label, goal)
        if info["step"] == "settle":
            obj, dest = _names(goal)
            return SETTLE[info["kind"]].format(obj=obj, dest=dest)
        cams = self._cameras()
        hand = np.asarray(self.observation.state["eef_state"], dtype=np.float64)
        logger.info("teacher geometry %s", json.dumps({
            "step": info["step"], "kind": info["kind"], "point": info["point"].tolist(), "hand": hand.tolist(),
            "target": target.tolist(), "cameras": {n: c.to_json() for n, c in cams.items()}}))
        if info["step"] == "correct":
            return correction_note(info["kind"], goal, cams.get("wrist"), info["point"], hand[:2], target[:2])
        name = scene_camera(cams)
        if name is None:
            return _phrase(wp.label, goal)
        note = grounded_note(info["kind"], goal, name, cams[name], info["point"], target[:2])
        if not self.said_convention:
            self.said_convention = True
            note = PIXEL_CONVENTION.format(px=cams[name].width) + note
        return note

    def _calls_for_next_waypoint(self) -> list[dict[str, Any]]:
        obs = self.observation
        chunk = self.oracle.act(obs)
        if chunk.terminal is not None:
            return [{"name": "done", "arguments": {"summary": chunk.terminal.reason or "finished"}}]
        wp: Waypoint = self.oracle.last_wp
        target = np.asarray(chunk.actions[-1].data, dtype=np.float64)
        start = self.commanded if self.commanded is not None else np.asarray(obs.state["eef_state"], dtype=np.float64)
        moved = np.abs(target - start) >= 1e-4
        note = self._note(wp, target)
        if not moved.any():
            return [self._call("sleep", "seconds", round(max(wp.hold_s, MIN_SLEEP_S), 1), note)]
        named = moved if self.commanded is not None else np.ones_like(moved)
        targets = {label: round(float(v), 4) for label, v, keep in zip(ACTION_LABELS, target, named) if keep}
        missed = self.options.relative_notes and bool(wp.info) and wp.info["step"] == "miss"
        calls = [self._call("move_to", "targets", targets, note, train=not missed)]
        gripper_only = bool(moved[-1]) and not moved[:-1].any()
        if wp.hold_s >= SETTLE_AFTER_MOVE_S and not gripper_only:
            calls.append(self._call("sleep", "seconds", round(wp.hold_s, 1),
                                    _phrase("let it settle", self.oracle.goal) if wp.label == "lift" else note))
        self.commanded = target
        return calls


class _TrackedOracle(OraclePolicy):
    """OraclePolicy that remembers the waypoint behind its last chunk and the goal it serves, and
    tags (and, with ``approach_error``, perturbs then corrects) its approaches."""

    last_wp: Waypoint | None = None
    goal: Any = None
    teacher: OracleTeacher | None = None

    def reset(self, scene) -> None:
        super().reset(scene)
        self._attempts: dict[tuple[int, str], int] = {}

    def _affordable(self, index: int, kind: str) -> bool:
        """Is there budget for the extra calls of a miss here (the correction, and the settling pause),
        keeping room for every other unfinished goal?"""
        t = self.teacher
        if t is None:
            return False
        others = sum(1 for i in range(len(self.spec.goals)) if i != index and not self._done(i))
        extra = 1 + (t.options.settle_s > 0)
        need = t.emitted + len(t.queue) + extra + CALLS_AFTER_APPROACH[kind] + others * t.options.reserve_calls_per_goal
        return need <= t.budget

    def _approach(self, wp: Waypoint, index: int, goal, kind: str, point: np.ndarray):
        opts = self.teacher.options if self.teacher is not None else TeacherOptions()
        info = {"kind": kind, "point": np.asarray(point, dtype=np.float64), "step": "approach"}
        attempt = self._attempts.get((index, kind), 0)
        self._attempts[(index, kind)] = attempt + 1
        lo, hi = opts.approach_error
        if opts.relative_notes:
            yield from self._look_and_move(wp, index, kind, info, attempt)
            return
        if hi <= 0 or (kind == "place" and not opts.correct_place) or not self._affordable(index, kind):
            yield dataclasses.replace(wp, info=info)
            return
        miss = miss_offset(opts.seed, index, kind, attempt, lo, hi, self.spec.task_name)
        coarse = wp.target.copy()
        coarse[:2] += miss
        if kind == "grasp":  # the miss must still clear the neighbours on the way
            assert self._current is not None
            clear = path_top(self._current[:3], coarse[:2], self._obstacles({goal.object}),
                             float(self._priv["table_z"]), 0.07) + CLEARANCE
            coarse[2] = max(coarse[2], clear)
        yield dataclasses.replace(wp, target=coarse, info={**info, "miss": miss})
        if opts.settle_s > 0:  # a hold at the miss: the teacher makes it a sleep
            yield dataclasses.replace(wp, target=coarse, hold_s=opts.settle_s, info={**info, "step": "settle"})
        yield dataclasses.replace(wp, hold_s=TRANSIT_SETTLE_S, info={**info, "step": "correct"})

    def _look_and_move(self, wp: Waypoint, index: int, kind: str, info: dict[str, Any], attempt: int):
        """Any deliberate misses (the second one smaller), then the right move; each with a pause to
        look. Nothing if the hand is already there."""
        opts, t = self.teacher.options, self.teacher
        hand = np.asarray(self._obs.state["eef_state"], dtype=np.float64)
        off = np.abs(hand - wp.target)
        if kind == "grasp" and np.hypot(*off[:2]) < ON_TARGET[0] and off[3] < ON_TARGET[1] and off[2] < ON_TARGET[2]:
            return
        rng = np.random.default_rng([zlib.crc32(self.spec.task_name.encode()), opts.seed, index,
                                     0 if kind == "grasp" else 1, attempt, 3])
        lo, hi = opts.approach_error
        hi = min(hi, MAX_PLACE_MISS) if kind == "place" else hi
        misses = 0
        if hi > lo > 0 and not opts.look_only and (kind == "grasp" or opts.correct_place):
            misses = int(rng.choice(len(MISS_COUNTS[kind]), p=MISS_COUNTS[kind]))
        others = sum(1 for i in range(len(self.spec.goals)) if i != index and not self._done(i))
        for _ in range(misses):
            need = t.emitted + len(t.queue) + 2 + 1 + CALLS_AFTER_APPROACH[kind] + (kind == "grasp") \
                + others * opts.reserve_calls_per_goal
            if need > t.budget or hi <= lo:
                break
            r, a = np.exp(rng.uniform(np.log(lo), np.log(hi))), rng.uniform(0, 2 * math.pi)
            coarse = wp.target.copy()
            coarse[:2] = np.clip(coarse[:2] + r * np.array([math.cos(a), math.sin(a)]), self._low[:2], self._high[:2])
            assert self._current is not None
            if kind == "grasp":  # clear the neighbours on the way there and back
                tops = [path_top(p, coarse[:2], self._obstacles(set()), float(self._priv["table_z"]), 0.07)
                        for p in (self._current[:2], wp.target[:2])]
                coarse[2] = max(coarse[2], max(tops) + CLEARANCE)
            yield dataclasses.replace(wp, target=coarse, info={**info, "step": "miss", "miss": coarse[:2] - wp.target[:2]})
            yield dataclasses.replace(wp, target=coarse, hold_s=opts.settle_s, info={**info, "step": "settle"})
            hi = 0.4 * r
        yield dataclasses.replace(wp, info=info)
        yield dataclasses.replace(wp, hold_s=opts.settle_s, info={**info, "step": "settle"})

    def _run(self):
        for wp in super()._run():
            self.last_wp = wp
            yield wp

    def _pick_place(self, index, goal):
        self.goal = goal
        yield from super()._pick_place(index, goal)


class TeacherTransport(httpx.BaseTransport):
    """Adds the teacher's call to every chat-completion request the agent sends.

    One call per agent turn: a second request in the same turn means the agent rejected the
    teacher's call (a tool error); the episode is then marked unclean and the teacher gives up."""

    def __init__(self, teacher: Any, inner: httpx.BaseTransport | None = None):
        self.teacher = teacher
        self.inner = inner or httpx.HTTPTransport()
        self.turn_requests = 0
        self.clean = True

    def handle_request(self, request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/chat/completions"):
            body = json.loads(request.content)
            self.turn_requests += 1
            if self.turn_requests > 1:
                self.clean = False
                call = {"name": "give_up", "arguments": {"reason": "the teacher's call was rejected"}}
            else:
                call = self.teacher.next_call()
            body[TEACHER_FIELD] = call
            content = json.dumps(body).encode()
            headers = {k: v for k, v in request.headers.items() if k.lower() != "content-length"}
            request = httpx.Request(request.method, request.url, headers=headers, content=content)
        return self.inner.handle_request(request)

    def close(self) -> None:
        self.inner.close()


def teacher_policy_class():
    from inspect_robots_agent import LLMAgentPolicy

    class TeacherAgentPolicy(LLMAgentPolicy):
        """The LLM agent with the scripted oracle's calls in place of the model's."""

        def __init__(self, spec: SceneSpec, teacher_options: dict[str, Any] | None = None, **kwargs: Any):
            self.teacher = OracleTeacher(spec, TeacherOptions.from_json(teacher_options))
            self.transport = TeacherTransport(self.teacher)
            super().__init__(transport=self.transport, **kwargs)

        def reset(self, scene: Any) -> None:
            super().reset(scene)
            self.teacher.reset()

        def start_pose(self, observation: Any) -> Any:
            return self.teacher.start_pose(observation)

        def act(self, observation: Any) -> Any:
            from inspect_robots import ActionChunk, Termination

            self.teacher.observation = observation
            self.transport.turn_requests = 0
            chunk = super().act(observation)
            if self.teacher.options.look_only:  # the call is on record; no need to execute it
                return ActionChunk(actions=(), terminal=Termination("done", "look recorded"))
            return chunk

    return TeacherAgentPolicy
