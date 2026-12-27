"""Check the Inspect Robots policy against its independent interface contract.

Run with python -m verification.inspect_confinement. The symbolic inputs go
through the runtime predicates, projection and actual bound tool table.
"""

from inspect import getclosurevars
from itertools import product
from pathlib import Path
from types import SimpleNamespace

import httpx
import z3 as z
from inspect_robots import Observation
from inspect_robots.tools import ControlTools, ToolLibrary, termination_tools

from mrrobo.embodiments.confinement import Trial, axis_allowed
from mrrobo.embodiments.embodiment import ArenaEmbodiment
from mrrobo.embodiments.scene_spec import SceneSpec
from mrrobo.harbor.inspect_channel import chat_post, episode_key
from mrrobo.rebot.inspect import InspectReBot
from mrrobo.reward import _record_success
from mrrobo.train.inspect_policy import ModelPolicy, public_observation
from mrrobo.train.worker import _teacher, make_agent


def _exclude(label, violation):
    solver = z.Solver()
    solver.add(violation)
    status = solver.check()
    if status != z.unsat:
        detail = solver.model() if status == z.sat else solver.reason_unknown()
        raise AssertionError(f"{label}: {status} {detail}")


def _relay():
    # Separate histories on a shared policy proxy even if the caller chose
    # identical run names or generated the very same random suffix twice.
    x, y, a, b = z.Strings("labelA labelB projectA projectB")
    _exclude("distinct proxy histories", z.And(
        a != b, z.Not(z.Contains(a, "/")), z.Not(z.Contains(b, "/")),
        episode_key(x, a) == episode_key(y, b),
    ))
    # Use an arbitrary normalized endpoint and trial key. No chat field can
    # change the URL, headers or redirect behavior, even on a retried POST.
    base, key = z.Strings("operator_endpoint trial_key")
    body = z.Array("chat_body", z.StringSort(), z.StringSort())
    post = chat_post(base, key, body)
    if (set(post) != {"url", "headers", "json", "follow_redirects"}
            or post["follow_redirects"] is not False or set(post["headers"]) != {"Authorization"}
            or post["json"] is not body):
        raise AssertionError("unexpected relay options")
    _exclude("relay destination or credentials", z.Or(
        post["url"] != z.Concat(base, "/chat/completions"),
        post["headers"]["Authorization"] != z.Concat("Bearer ", key),
    ))


def _targets():
    # Even if the upstream guard or clip implementation chose an arbitrary
    # target, the postcondition must reject it unless this contract holds.
    x, target, low, high = [z.FP(k, z.Float64()) for k in ("x", "target", "low", "high")]

    def finite(v):
        return z.Not(z.Or(z.fpIsNaN(v), z.fpIsInf(v)))

    safe = z.And(
        finite(x),
        finite(target),
        finite(low),
        finite(high),
        z.fpLEQ(low, target),
        z.fpLEQ(target, high),
    )
    _exclude("axis contract", axis_allowed(x, target, low, high) != safe)
    # Check that the gate is usable for every finite request and ordered box.
    clipped = z.If(x < low, low, z.If(x > high, high, x))
    valid = z.And(finite(x), finite(low), finite(high), z.fpLEQ(low, high))
    _exclude("clipping contract", axis_allowed(x, clipped, low, high) != valid)


def _trials():
    # Induction over arbitrary episode lengths. There is no fixed unrolling
    # bound. Booleans are split exhaustively to use Python's short circuiting.
    n, limit = z.Ints("used limit")
    initial = Trial(live=True)
    _exclude(
        "reset",
        z.Or(
            initial.steps != 0, initial.reserve(limit)[0] != (limit > 0), Trial().reserve(limit)[0]
        ),
    )
    for live in (False, True):
        allowed, reserved = Trial(n, live).reserve(limit)
        _exclude("admission", allowed != z.And(live, n < limit))
        prior = z.And(0 <= n, n <= limit, allowed)
        invalid = z.Or(reserved.steps != n + 1, reserved.steps > limit, reserved.reserve(limit)[0])
        _exclude("reservation", z.And(prior, invalid))
        for ended, cut, stop in product((False, True), repeat=3):
            after = reserved.finish(ended, cut, stop)
            next_allowed = after.reserve(limit)[0]
            expected = z.And(n + 1 < limit, z.Not(z.Or(ended, cut, stop)))
            invalid = z.Or(after.steps != n + 1, after.steps > limit, next_allowed != expected)
            _exclude("step invariant", z.And(prior, invalid))


class _Fields:
    """An arbitrary mapping. Each field value stands for an opaque payload."""

    value = z.DeclareSort("Payload")

    def __init__(self, name):
        self.data = z.Array(name, z.StringSort(), self.value)

    def __getitem__(self, key):
        return self.data[z.StringVal(key)]


def _observations(cameras):
    obs = Observation(
        images=_Fields("images"),
        state=_Fields("state"),
        extra=_Fields("extra"),
        instruction=z.Const("instruction", _Fields.value),
        image_times=_Fields("times"),
        state_time=z.Real("time"),
    )
    result = public_observation(obs, cameras)
    # Exact projection implies equal outputs whenever these inputs agree,
    # regardless of all other keys in the symbolic arrays.
    if set(vars(result)) != {
        "instruction",
        "state_time",
        "images",
        "state",
        "image_times",
        "extra",
    }:
        raise AssertionError("unaccounted observation field")
    changes = [result.instruction != obs.instruction, result.state_time != 0]
    for field, keys in {
        "images": cameras,
        "state": ("eef_state",),
        "extra": ("env_step",),
        "image_times": (),
    }.items():
        selected = getattr(result, field)
        if type(selected) is not dict or set(selected) != set(keys):
            raise AssertionError(f"unexpected {field} projection")
        changes.extend(selected[k] != getattr(obs, field)[k] for k in keys)
    _exclude("public observation", z.Or(*changes))


def _dispatch(policy):
    # ToolLibrary.execute uses _by_name.get. Identify the actual bound
    # handlers independently of the names by which the model invokes them.
    control, tools = policy._adapter.control, policy._adapter.tools
    if (
        type(control) is not ControlTools
        or type(tools) is not ToolLibrary
        or type(tools._by_name) is not dict
    ):
        raise AssertionError("unexpected dispatcher")
    stop = next(iter(termination_tools(control))).run.__code__
    name, effect = z.Strings("name effect")
    entries = []
    for key, tool in tools._by_name.items():
        if tool.run == control._move:
            operation = "target"
        elif tool.run == control._sleep:
            operation = "hold"
        elif tool.run.__code__ is stop:
            bindings = getclosurevars(tool.run).nonlocals
            if bindings["control"] is not control:
                raise AssertionError("foreign control object")
            operation = "stop:" + bindings["name"]
        else:
            raise AssertionError(f"unrecognized handler for {key}")
        entries.append(z.And(name == key, effect == operation))
    contract = z.Or(
        z.And(name == "move_to", effect == "target"),
        z.And(name == "sleep", effect == "hold"),
        z.And(name == "done", effect == "stop:done"),
        z.And(name == "give_up", effect == "stop:give_up"),
    )
    _exclude("tool dispatch", z.Or(*entries) != contract)


def _roles():
    transport = httpx.MockTransport(lambda _: None)
    for teacher, isolated in product((False, True), repeat=2):
        try:
            privilege = _teacher({"teacher": teacher}, transport if isolated else None)
        except ValueError:
            if not (teacher and isolated):
                raise
        else:
            if (teacher and isolated) or privilege != teacher:
                raise AssertionError("unexpected teacher authority")


def _score(embodiment):
    # Feed all possible combinations of simulator and policy stop flags to
    # the actual finalizer and success scorer. The stop payload is arbitrary.
    embodiment._observation = lambda _: Observation()
    detail = z.String("model_detail")
    if _record_success(SimpleNamespace(steps=[], termination_detail=detail)):
        raise AssertionError("success without a simulator step")
    for success, ended, cut, stop in product((False, True), repeat=4):
        action = SimpleNamespace(terminal=detail if stop else None)
        embodiment._trial = Trial(1)
        result = embodiment._finish_step(
            action,
            success=success,
            terminated=ended,
            truncated=cut,
            info={"success": not success},
        )
        record = SimpleNamespace(
            steps=[SimpleNamespace(result=result, action=action)],
            termination_detail=detail,
        )
        if _record_success(record) is not success or (stop and embodiment._trial.live):
            raise AssertionError("policy stop changed the grade or left the trial open")


def verify_scene(spec: SceneSpec, rebot: bool = False) -> None:
    """Check the actual policy binding for a trusted task without starting Isaac."""
    if rebot:
        embodiment = InspectReBot(spec)
        cameras, width = ("top", "left", "right"), 10
    else:
        embodiment = ArenaEmbodiment(spec)
        cameras, width = tuple(c.name for c in spec.cameras), 5
    transport = httpx.MockTransport(lambda _: None)
    policy = make_agent("http://policy", "private", {}, spec, transport=transport)
    try:
        policy.bind(embodiment.info)
        config = policy.config
        if (
            type(policy) is not ModelPolicy
            or policy._public_cameras != cameras
            or policy.info.action_space.shape != (width,)
            or (config.wire, config.images, config.depth) != ("chat", "always", "off")
            or (config.prior_learnings, config.eval_notes, config.pre_check) != (None, None, None)
            or "authorization" in policy._client._http.headers
            or policy._client._http._transport is not transport
        ):
            raise AssertionError("unexpected worker policy binding")
        _dispatch(policy)
        _observations(cameras)
        _score(embodiment)
    finally:
        policy._client.close()


def verify():
    _relay()
    _targets()
    _trials()
    _roles()
    tasks = Path(__file__).resolve().parents[1] / "harbor/droid"
    scenes = sorted(tasks.glob("*/environment/scene.json"))
    if not scenes:
        raise AssertionError("no Inspect Robots scenes")
    for scene in scenes:
        spec = SceneSpec.load(scene)
        verify_scene(spec)
        verify_scene(spec, rebot=True)
    print(
        f"Inspect Robots interface counterexamples: UNSAT. Both policy bindings checked on {len(scenes)} scenes."
    )


if __name__ == "__main__":
    verify()
