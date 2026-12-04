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
"""

from __future__ import annotations

import dataclasses
import json
from typing import Any

import httpx
import numpy as np

from mrrobo.embodiments.oracle import OraclePolicy, Waypoint
from mrrobo.embodiments.scene_spec import ACTION_LABELS, SceneSpec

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


def _phrase(label: str, goal: Any) -> str:
    obj = goal.object.replace("_", " ") if goal else "object"
    dest = (goal.destination or "destination").replace("_", " ") if goal else "destination"
    return NOTES.get(label, label).format(obj=obj, dest=dest)


class OracleTeacher:
    """Turns the oracle's waypoints into agent tool calls, one per request."""

    def __init__(self, spec: SceneSpec):
        # The agent enforces the real tool-call budget (it also counts the added sleeps).
        self.oracle = _TrackedOracle(dataclasses.replace(spec, max_tool_calls=10**6))
        self.queue: list[dict[str, Any]] = []
        self.commanded: np.ndarray | None = None
        self.observation: Any = None

    def reset(self) -> None:
        self.oracle.reset(None)
        self.queue = []
        self.commanded = None

    def next_call(self) -> dict[str, Any]:
        """The next tool call, ``{"name", "arguments"}``, for the latest observation."""
        if not self.queue:
            self.queue = self._calls_for_next_waypoint()
        return self.queue.pop(0)

    def _calls_for_next_waypoint(self) -> list[dict[str, Any]]:
        obs = self.observation
        chunk = self.oracle.act(obs)
        if chunk.terminal is not None:
            return [{"name": "done", "arguments": {"summary": chunk.terminal.reason or "finished"}}]
        wp: Waypoint = self.oracle.last_wp
        target = np.asarray(chunk.actions[-1].data, dtype=np.float64)
        start = self.commanded if self.commanded is not None else np.asarray(obs.state["eef_state"], dtype=np.float64)
        moved = np.abs(target - start) >= 1e-4
        note = _phrase(wp.label, self.oracle.goal)
        if not moved.any():
            return [{"name": "sleep", "arguments": {"seconds": round(max(wp.hold_s, MIN_SLEEP_S), 1), "note": note}}]
        named = moved if self.commanded is not None else np.ones_like(moved)
        targets = {label: round(float(v), 4) for label, v, keep in zip(ACTION_LABELS, target, named) if keep}
        calls = [{"name": "move_to", "arguments": {"targets": targets, "note": note}}]
        gripper_only = bool(moved[-1]) and not moved[:-1].any()
        if wp.hold_s >= SETTLE_AFTER_MOVE_S and not gripper_only:
            calls.append({"name": "sleep", "arguments": {"seconds": round(wp.hold_s, 1),
                                                         "note": _phrase("let it settle", self.oracle.goal)
                                                         if wp.label == "lift" else note}})
        self.commanded = target
        return calls


class _TrackedOracle(OraclePolicy):
    """OraclePolicy that remembers the waypoint behind its last chunk and the goal it serves."""

    last_wp: Waypoint | None = None
    goal: Any = None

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

        def __init__(self, spec: SceneSpec, **kwargs: Any):
            self.teacher = OracleTeacher(spec)
            self.transport = TeacherTransport(self.teacher)
            super().__init__(transport=self.transport, **kwargs)

        def reset(self, scene: Any) -> None:
            super().reset(scene)
            self.teacher.reset()

        def act(self, observation: Any) -> Any:
            self.teacher.observation = observation
            self.transport.turn_requests = 0
            return super().act(observation)

    return TeacherAgentPolicy
