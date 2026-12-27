"""CPU checks at the untrusted model / trusted Inspect Robots boundary."""

import json
from dataclasses import replace
from pathlib import Path

import httpx
import numpy as np
import pytest
from inspect_robots import Action, Observation, Scene, Termination
from inspect_robots.tools import Tool, ToolLibrary

from mrrobo.embodiments.confinement import checked_target
from mrrobo.embodiments.embodiment import ArenaEmbodiment
from mrrobo.embodiments.scene_spec import Camera, SceneSpec
from mrrobo.rebot import inspect as rebot
from mrrobo.train.inspect_policy import ModelPolicy, agent_policy
from mrrobo.train.worker import make_agent, run_episode
from tests.inspect_smoke import SmokeEmbodiment

TASK = Path(__file__).resolve().parents[1] / "harbor/droid/banana_in_bowl"
SPEC = SceneSpec.load(TASK)
SCENE = Scene(id="cpu", instruction="Close the gripper.")
PRIVATE = "PRIVATE_CANARY"


def _transport(requests, *calls):
    pending = iter(calls)

    def respond(request):
        requests.append(request)
        name, arguments = next(pending)
        call = {"id": "1", "function": {"name": name, "arguments": json.dumps(arguments)}}
        return httpx.Response(200, json={"choices": [{"message": {"tool_calls": [call]}}]})

    return httpx.MockTransport(respond)


@pytest.mark.parametrize("cls", [ArenaEmbodiment, rebot.InspectReBot])
def test_actual_chat_only_contains_public_observations(cls):
    embodiment = cls(SPEC, privileged=True)
    cameras = tuple(c.name for c in embodiment.spec.cameras)
    requests = []
    transport = _transport(requests, ("unknown", {}), ("done", {"summary": "success"}))
    policy = make_agent("http://policy", PRIVATE, {}, SPEC, transport=transport)
    policy.bind(embodiment.info)
    policy.reset(SCENE)
    obs = Observation(
        images={**{k: np.zeros((8, 8, 3), dtype="uint8") for k in cameras}, PRIVATE: object()},
        state={"eef_state": np.zeros(embodiment.info.action_space.shape), PRIVATE: object()},
        extra={
            "env_step": 0,
            "privileged": object(),
            "motion_report": {"lines": [PRIVATE]},
            "operator_messages": [{"t": 1, "text": PRIVATE}],
            "approvals": [{"detail": PRIVATE}],
        },
    )
    result = policy.act(obs)
    assert result.terminal == Termination("done")
    assert len(requests) == 2
    for request in requests:
        assert request.method == "POST" and str(request.url) == "http://policy/v1/chat/completions"
        assert "authorization" not in request.headers and PRIVATE.encode() not in request.content
        body = json.loads(request.content)
        names = {tool["function"]["name"] for tool in body["tools"]}
        assert names == {"move_to", "sleep", "done", "give_up"}
        assert all(name.encode() in request.content for name in cameras)
        assert b"state[eef_state]" in request.content
    assert b"unknown tool" in requests[-1].content


def test_policy_rejects_additional_tools_and_context():
    with pytest.raises(ValueError, match="base_url"):
        agent_policy(model="mrrobo")
    for key, value in (("prior_learnings", "notes"), ("wire", "messages"), ("pre_check", object())):
        with pytest.raises(ValueError, match=key):
            agent_policy(model="mrrobo", base_url="http://policy", **{key: value})
    policy = make_agent("http://policy", PRIVATE, {})
    assert (
        type(policy) is ModelPolicy
        and policy._client._http.headers["authorization"] == f"Bearer {PRIVATE}"
    )
    info = ArenaEmbodiment(SPEC).info
    policy.bind(info)
    with pytest.raises(ValueError, match="contributed tools"):
        policy.bind_tools(ToolLibrary([Tool("extra", {}, lambda *_: None)]))
    assert "extra" not in policy._adapter.tools.names
    with pytest.raises(ValueError, match="simulated"):
        policy.bind(replace(info, is_simulated=False))
    with pytest.raises(RuntimeError, match="bind"):
        policy.act(Observation())


@pytest.mark.parametrize("teacher", [True, "false", 0, 1, None, [], {}])
def test_isolated_transport_has_no_teacher(teacher):
    with pytest.raises(ValueError, match="teacher"):
        make_agent("http://policy", PRIVATE, {"teacher": teacher}, SPEC, transport=_transport([]))


@pytest.mark.parametrize(
    ("calls", "success", "malformed"),
    [
        ([("move_to", {"targets": {"gripper": 1.0}, "note": "Close."})], True, 0),
        ([("done", {"summary": "success", "success": True})], False, 0),
        ([("give_up", {"reason": "LLM call budget exhausted"})], False, 0),
        ([("unknown", {}), ("done", {"summary": "final"})], False, 1),
        ([("sleep", {"seconds": 0.1, "note": "Hold."})], False, 0),  # automatic budget stop
    ],
)
def test_worker_and_real_scorer(tmp_path, calls, success, malformed):
    requests = []
    embodiment = SmokeEmbodiment(SPEC, privileged=True)
    job = {
        "task_dir": TASK,
        "seed": 0,
        "episode_key": PRIVATE,
        "agent": {"call_budget": len(calls), "teacher": False},
    }
    result = run_episode(
        embodiment, job, "http://policy", tmp_path, transport=_transport(requests, *calls)
    )
    assert result["status"] == "scored" and not embodiment.privileged
    assert result["outcome"]["success"] is success
    assert result["outcome"]["malformed_calls"] == malformed
    assert result["outcome"]["llm_calls"] == len(requests) == len(calls)
    assert embodiment.applied and not embodiment._trial.live
    assert all(PRIVATE.encode() not in req.content for req in requests)


@pytest.mark.parametrize(
    "data",
    [
        1,
        [1],
        [0] * 6,
        [[0] * 5],
        np.zeros((5, 1)),
        ["0"] * 5,
        [1j] * 5,
        np.array([None] * 5),
        [0, 0, 0, 0, np.nan],
        [0, 0, np.inf, 0, 0],
        [-np.inf] * 5,
    ],
)
def test_malformed_motion_closes_before_actuation(data):
    episode = SmokeEmbodiment(SPEC)
    initial = episode.reset(SCENE)
    with pytest.raises(ValueError):
        episode.step(Action(data=data))
    with pytest.raises(RuntimeError, match="live"):
        episode.step(Action(data=initial.state["eef_state"]))
    assert not episode.applied


def test_all_bounds_are_finite_and_ordered():
    for low, high in (
        (np.inf, 1),
        (0, -np.inf),
        (np.nan, 1),
        (0, np.nan),
        (1, 0),
        (-np.inf, 1),
        (0, np.inf),
    ):
        with pytest.raises(ValueError):
            checked_target([0], [low], [high], (1,))
    with pytest.raises(ValueError):
        checked_target([0] * 5, [0], [1] * 5, (5,))


def test_stop_timeout_and_scene_change_require_reset():
    episode = SmokeEmbodiment(replace(SPEC, max_env_steps=1))
    high = Action(data=np.array([99.0, 99.0, 99.0, 99.0, -99.0]))
    with pytest.raises(RuntimeError, match="live"):
        episode.step(high)
    episode.reset(SCENE)
    assert episode.step(high).truncated
    assert episode.applied[0].tolist() == [*SPEC.workspace_high[:4], 0.0]
    with pytest.raises(RuntimeError, match="live"):
        episode.step(high)
    episode.reset(SCENE)
    episode.set_scene(replace(SPEC, cameras=(Camera("new", "new_cam"),)))
    assert [c.name for c in episode.info.observation_space.cameras] == ["new"]
    with pytest.raises(RuntimeError, match="live"):
        episode.step(high)
    episode.reset(SCENE)
    episode.step(replace(high, terminal=Termination("done")))
    with pytest.raises(RuntimeError, match="live"):
        episode.step(high)


def test_rebot_checks_both_arms_before_inverse_kinematics(monkeypatch):
    episode = rebot.InspectReBot(SPEC)
    episode._env = object()
    episode.settle = lambda *_: None
    episode.step_physics = lambda *_: None
    episode.time = 0.0
    episode.success = episode.done = False
    targets = []

    def inverse(bus, target, previous):
        targets.append((bus, target.tolist()))
        raise ValueError("unreachable")

    monkeypatch.setattr(rebot, "inverse", inverse)
    episode.reset(SCENE)
    with pytest.raises(ValueError):
        episode.step(Action(data=[0] * 9 + [np.nan]))
    assert not targets
    episode.reset(SCENE)
    episode.step(Action(data=[99.0] * 5 + [-99.0] * 5, terminal=Termination("done")))
    assert targets == [(0, list(rebot.HIGH)), (1, list(rebot.LOW))]
    with pytest.raises(RuntimeError, match="live"):
        episode.step(Action(data=[0] * 10))


def test_interface_proof_rejects_a_weakened_gate(monkeypatch):
    pytest.importorskip("z3")
    from verification import inspect_confinement

    inspect_confinement.verify()
    monkeypatch.setattr(
        inspect_confinement, "axis_allowed", lambda x, y, low, high: (y >= low) & (y <= high)
    )
    with pytest.raises(AssertionError, match="axis contract"):
        inspect_confinement.verify()


def test_projection_proof_catches_private_data_under_a_public_key(monkeypatch):
    pytest.importorskip("z3")
    from verification import inspect_confinement

    project = inspect_confinement.public_observation

    def wrong_source(obs, cameras):
        return replace(project(obs, cameras), extra={"env_step": obs.extra["privileged"]})

    monkeypatch.setattr(inspect_confinement, "public_observation", wrong_source)
    with pytest.raises(AssertionError, match="public observation"):
        inspect_confinement.verify_scene(SPEC)


def test_relay_proof_rejects_a_body_controlled_header(monkeypatch):
    z3 = pytest.importorskip("z3")
    from verification import inspect_confinement

    post = inspect_confinement.chat_post

    def altered(base, key, body):
        return post(base, body[z3.StringVal("key")], body)

    monkeypatch.setattr(inspect_confinement, "chat_post", altered)
    with pytest.raises(AssertionError, match="relay destination or credentials"):
        inspect_confinement.verify()


def test_relay_proof_rejects_an_unscoped_history(monkeypatch):
    pytest.importorskip("z3")
    from verification import inspect_confinement

    monkeypatch.setattr(inspect_confinement, "episode_key", lambda label, project: label)
    with pytest.raises(AssertionError, match="distinct proxy histories"):
        inspect_confinement.verify()


def test_grouped_motion_respects_each_lanes_trial():
    from types import SimpleNamespace

    from mrrobo.embodiments.group import GroupSim

    sim = GroupSim(TASK, 2)
    sim.bind(replace(SPEC, max_env_steps=2), 2, None)
    applied = []

    def simulate(actions):
        applied.append(actions)
        return None, None, np.zeros(2, bool), np.zeros(2, bool), {}

    sim._env = SimpleNamespace(step=simulate)
    sim._torch = SimpleNamespace(as_tensor=lambda data, **kwargs: data)
    sim._snapshot = lambda indices: None
    sim.hold = np.zeros((2, 5))
    for lane in sim.lanes:
        lane.command = lambda target: target
        lane._world_state = lambda: None
        lane._eef_state = lambda: np.zeros(5)
        lane._tracker = SimpleNamespace(start=lambda state: None, update=lambda world: {})
        lane._progress = SimpleNamespace(start=lambda state: None, update=lambda world, tracker: {})
        assert lane.begin(SCENE, 1, False).extra["env_step"] == 0

    action = Action(data=np.full(5, 99.0))
    results = sim.step({0: replace(action, terminal=Termination("done")), 1: action})
    assert results[1].observation.extra["env_step"] == 1
    np.testing.assert_array_equal(applied[0][0], SPEC.workspace_high)
    with pytest.raises(RuntimeError, match="live"):
        sim.step({0: action})
    assert sim.step({1: action})[1].truncated
    with pytest.raises(RuntimeError, match="live"):
        sim.step({1: action})
    assert len(applied) == 2
