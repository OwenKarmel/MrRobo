"""CPU tests for the pieces that need no simulator or GPU."""

from __future__ import annotations

import math
import random
from pathlib import Path

import numpy as np
import pytest

from mrrobo.reward import EpisodeOutcome, episode_reward, outcomes_from_eval_log
from mrrobo.proxy.toolcalls import parse_tool_calls
from mrrobo.train.advantages import Scored, group_advantages
from mrrobo.train.curriculum import Curriculum
from mrrobo.eval.stats import compare, mcnemar_exact

ROOT = Path(__file__).resolve().parents[1]

MOVE_TOOLS = [
    {"type": "function", "function": {"name": "move_to", "parameters": {"type": "object",
     "properties": {"targets": {"type": "object"}, "note": {"type": "string"}}, "required": ["targets"]}}},
    {"type": "function", "function": {"name": "done", "parameters": {"type": "object",
     "properties": {"summary": {"type": "string"}, "hindsight": {"type": "string"}}, "required": ["summary", "hindsight"]}}},
]


def _outcome(**kw):
    base = dict(scene_id="t-s0", seed=0, success=False, grasp=False, lift=False, transport=False,
                llm_calls=5, malformed_calls=0, status="scored")
    base.update(kw)
    return EpisodeOutcome(**base)


# ------------------------------------------------------------------ reward


def test_reward_partial_credit_and_cap():
    assert episode_reward(_outcome(success=True)) == 1.0
    assert episode_reward(_outcome(grasp=True)) == pytest.approx(0.1)
    assert episode_reward(_outcome(grasp=True, lift=True)) == pytest.approx(0.2)
    assert episode_reward(_outcome(grasp=True, lift=True, transport=True)) == pytest.approx(0.4)
    assert episode_reward(_outcome(grasp=True, lift=True, transport=True), mode="binary") == 0.0
    assert episode_reward(_outcome(success=True, malformed_calls=2)) == pytest.approx(0.9)


def test_outcomes_from_log_dict_handles_policy_and_infra_errors():
    log = {"samples": [
        {"scene_id": "a-s1", "status": "success", "scene_metadata": {"seed": 1},
         "epochs": [{"lb_success": 0.0, "lb_grasp": 1.0, "lb_lift": 1.0, "lb_transport": 0.0, "lb_model_chunks": 4.0}],
         "trial_metadata": [{"llm_usage": {"llm_calls": 6}}]},
        {"scene_id": "a-s2", "status": "error", "scene_metadata": {"seed": 2}, "epochs": [{}],
         "error": "LLM tool calls kept failing; last error: x", "trial_metadata": [{}]},
        {"scene_id": "a-s3", "status": "error", "scene_metadata": {"seed": 3}, "epochs": [{}],
         "error": "EmbodimentFault: sim crashed", "trial_metadata": [{}]},
    ]}
    scored, policy_err, infra = outcomes_from_eval_log(log)
    assert scored.malformed_calls == 2 and scored.partial_score == pytest.approx(0.2)
    assert episode_reward(scored) == pytest.approx(0.2 - 0.1)
    assert policy_err.status == "policy_error" and episode_reward(policy_err) == pytest.approx(-0.15)
    assert infra.status == "infra_error"


# ------------------------------------------------------------------ tool calls


def test_parse_well_formed_move():
    text = 'Moving above the banana.\n<tool_call>\n<function=move_to>\n<parameter=targets>\n{"x": 0.5, "z": 0.2}\n</parameter>\n<parameter=note>\n42\n</parameter>\n</function>\n</tool_call>'
    out = parse_tool_calls(text, MOVE_TOOLS)
    assert out.well_formed and out.content == "Moving above the banana."
    assert out.calls[0].arguments == {"targets": {"x": 0.5, "z": 0.2}, "note": "42"}


@pytest.mark.parametrize("text,problem", [
    ("I will move now.", "no tool call"),
    ("<tool_call>\n<function=move_to>\n<parameter=targets>\n{", "unparseable"),
    ("<tool_call>\n<function=fly>\n</function>\n</tool_call>", "unknown tool"),
    ("<tool_call>\n<function=done>\n<parameter=summary>\nok\n</parameter>\n</function>\n</tool_call>", "missing"),
])
def test_parse_malformed(text, problem):
    out = parse_tool_calls(text, MOVE_TOOLS)
    assert not out.well_formed and any(problem in p for p in out.problems)


# ------------------------------------------------------------------ advantages / loss / curriculum


def test_group_advantages_drop_constant_groups():
    eps = [Scored("a", "g1", 1.0), Scored("b", "g1", 0.0), Scored("c", "g2", 0.4), Scored("d", "g2", 0.4)]
    adv, dropped = group_advantages(eps)
    assert dropped == 1 and adv == {"a": 0.5, "b": -0.5}


def test_importance_sampling_loss_gradient_matches_policy_gradient():
    torch = pytest.importorskip("torch")
    from mrrobo.train.loss import importance_sampling_loss

    logp = torch.tensor([-1.0, -2.0, -0.5], requires_grad=True)
    sampler = logp.detach().clone()  # on-policy: ratio == 1
    mask = torch.tensor([1.0, 0.0, 1.0])
    loss, stats = importance_sampling_loss(logp, sampler, torch.full((3,), 2.0), mask)
    loss.backward()
    # d/dlogp of -(exp(logp - sampler) * A) at ratio 1 is -A on masked tokens.
    assert torch.allclose(logp.grad, torch.tensor([-2.0, 0.0, -2.0]))
    assert stats["mean_ratio"] == pytest.approx(1.0) and stats["kl_sampler_learner"] == pytest.approx(0.0)


def test_curriculum_promotes_after_window():
    cur = Curriculum({0: ["l0"], 1: ["l1"], 2: ["l2"]}, promote_at=0.6, window=10)
    assert cur.unlocked == 0
    for i in range(10):
        promoted = cur.record("l0", i < 7)
    assert promoted and cur.unlocked == 1
    assert set(cur.sample_tasks(50, random.Random(0))) <= {"l0", "l1"}


# ------------------------------------------------------------------ stats


def test_mcnemar_exact_matches_binomial():
    scipy_stats = pytest.importorskip("scipy.stats")
    for b, c in [(3, 12), (0, 7), (10, 10), (1, 0)]:
        expected = scipy_stats.binomtest(min(b, c), b + c, 0.5).pvalue if b + c else 1.0
        assert mcnemar_exact(b, c) == pytest.approx(expected)


def test_compare_task_bootstrap():
    rng = np.random.default_rng(0)
    base, new = {}, {}
    for t in range(12):
        for s in range(25):
            base[(f"t{t}", s)] = bool(rng.random() < 0.3)
            new[(f"t{t}", s)] = bool(rng.random() < 0.6)
    result = compare(base, new, n_boot=2000)
    assert result.n_pairs == 300 and result.diff > 0.15
    assert result.passes_gate3 and result.ci_low > 0


# ------------------------------------------------------------------ task generation


def test_generator_expands_environment_and_rejects_split_overlap(tmp_path):
    from mrrobo.embodiments.scene_spec import SceneSpec
    from mrrobo.tasks.generate import check_split, generate, specs_from_yaml

    source = tmp_path / "example.yaml"
    source.write_text("""
families:
  example:
    name: "{object}"
    instruction: "Move the {object}."
    arena_env: "example-{layout}"
    goals: [{object: "{object}"}]
tasks:
  - {family: example, split: train, vars: {object: cube, layout: table}}
  - {family: example, split: eval, vars: {object: ball, layout: table}}
""")
    dirs = generate(source, tmp_path / "tasks", "mrrobo-worker:test", min_train=1, min_eval=1)
    assert [SceneSpec.load(d).arena_env for d in dirs] == ["example-table", "example-table"]
    assert all((d / "environment/Dockerfile").is_file() for d in dirs)
    source.write_text(source.read_text().replace("object: ball", "object: cube").replace(
        "split: eval, vars:", "split: eval, name: second, vars:"
    ))
    with pytest.raises(AssertionError, match="share object-scene pairs"):
        check_split(specs_from_yaml(source))


# ------------------------------------------------------------------ oracle + predicates in a toy world


def test_oracle_refreshes_grasp_after_approach():
    from types import SimpleNamespace

    from mrrobo.embodiments.oracle import OraclePolicy
    from mrrobo.embodiments.scene_spec import Goal, SceneSpec

    spec = SceneSpec(task_name="toy", instruction="", arena_env="toy", arena_args=(), goals=(Goal("block"),))
    policy = OraclePolicy(spec)
    observation = SimpleNamespace(
        extra={"privileged": {"objects": {"block": {"pos": [0.5, 0.0, 0.1], "yaw": 0.0}},
                              "destinations": {}, "table_z": 0.0}},
        state={"eef_state": np.array([0.4, 0.0, 0.4, 0.0, 0.0])},
    )
    approach = policy.act(observation)
    observation.state["eef_state"] = approach.actions[-1].data
    observation.extra["privileged"]["objects"]["block"]["pos"] = [0.52, -0.08, 0.04]

    descent = policy.act(observation)
    close = policy.act(observation)
    np.testing.assert_allclose(descent.actions[-1].data, [0.52, -0.08, 0.04, 0.0, 0.0])
    np.testing.assert_allclose(close.actions[-1].data, [0.52, -0.08, 0.04, 0.0, 1.0])


def test_oracle_plan_solves_toy_pick_and_place():
    """Kinematic stand-in for the simulator: a grasped object follows the TCP and drops on release."""
    from mrrobo.embodiments.oracle import ObjectPose, interpolate, plan_waypoints
    from mrrobo.embodiments.predicates import SubtaskTracker, WorldState
    from mrrobo.embodiments.scene_spec import Goal, SceneSpec

    spec = SceneSpec(task_name="toy", instruction="", arena_env="toy", arena_args=(),
                     goals=(Goal("banana", "bowl"), Goal("can", "bowl")))
    table_z, obj_z = 0.0, 0.02
    objects = {"banana": np.array([0.5, 0.1, obj_z]), "can": np.array([0.45, -0.15, obj_z])}
    bowl = np.array([0.55, -0.3, 0.03])
    plan = plan_waypoints(spec, {k: ObjectPose(v.copy(), 0.3) for k, v in objects.items()}, {"bowl": bowl}, table_z)
    assert len(plan) + 1 <= spec.max_tool_calls

    tracker = SubtaskTracker(spec)
    current = np.array([0.4, 0.0, 0.4, 0.0, 0.0])
    held: str | None = None

    def state():
        tcp = current[:3]
        closed = current[4] >= 0.5
        return WorldState(tcp=tcp, gripper_closed=closed, finger_opening=0.03 if held else 0.0,
                          objects=objects, object_speeds={k: 0.0 for k in objects}, destinations={"bowl": bowl})

    tracker.start(state())
    for waypoint in plan:
        for target in interpolate(current, waypoint, spec.control_hz):
            current = target
            closed = current[4] >= 0.5
            if closed and held is None:
                near = [k for k, p in objects.items() if np.linalg.norm(p - current[:3]) < 0.05]
                held = near[0] if near else None
            if not closed and held is not None:
                objects[held] = np.array([bowl[0], bowl[1], bowl[2] + 0.02]) if np.linalg.norm(current[:2] - bowl[:2]) < 0.07 else objects[held]
                held = None
            if held is not None:
                objects[held] = current[:3].copy()
            tracker.update(state())
    for _ in range(spec.place_hold_steps):
        tracker.update(state())
    assert tracker.done, tracker.placed
    assert tracker.flags == {"grasp": True, "lift": True, "transport": True}


def test_verify_summary_survives_a_close_that_ends_the_process(tmp_path, monkeypatch):
    import json

    import pytest

    from mrrobo.embodiments import embodiment
    from mrrobo.tasks import verify

    class ExitingEmbodiment:
        def __init__(self, *args, **kwargs): ...

        def close(self):
            raise SystemExit(0)  # stands in for the simulator app ending the process

    (tmp_path / "a" / "environment").mkdir(parents=True)
    (tmp_path / "a" / "environment" / "scene.json").write_text("{}")
    monkeypatch.setattr(embodiment, "ArenaEmbodiment", ExitingEmbodiment)
    monkeypatch.setattr(verify, "verify_task", lambda d, e: {"task": d.name, "accepted": True})
    reported = []
    with pytest.raises(SystemExit):
        verify.verify_all(tmp_path, reported.extend)
    assert json.loads((tmp_path / "acceptance.json").read_text()) == reported == [{"task": "a", "accepted": True}]
