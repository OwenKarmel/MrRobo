"""CPU tests for the pieces that need no simulator or GPU."""

from __future__ import annotations

import json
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
    assert episode_reward(_outcome(nearby=True)) == pytest.approx(0.1)  # the old loose "grasp", same credit
    assert episode_reward(_outcome(nearby=True, grasp=True)) == pytest.approx(0.15)  # strict grasp: above nearby
    assert episode_reward(_outcome(nearby=True, lift=True)) == pytest.approx(0.2)  # ... and below lift
    assert episode_reward(_outcome(nearby=True, grasp=True, lift=True)) == pytest.approx(0.25)
    assert episode_reward(_outcome(nearby=True, grasp=True, lift=True, transport=True)) == pytest.approx(0.4)
    assert episode_reward(_outcome(nearby=True, lift=True, transport=True), mode="binary") == 0.0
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
    # A log from before the strict grasp test: its lb_grasp was the loose check, now "nearby".
    assert scored.nearby and not scored.grasp and scored.lift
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


def _box_points(lo, hi, n=600, seed=0):
    rng = np.random.default_rng(seed)
    lo, hi = np.asarray(lo, dtype=float), np.asarray(hi, dtype=float)
    pts = rng.uniform(lo, hi, (n, 3))
    axis = rng.integers(0, 3, n)
    side = rng.integers(0, 2, n)
    pts[np.arange(n), axis] = np.where(side, hi[axis], lo[axis])  # on the faces
    return pts


class ToyWorld:
    """Kinematic stand-in for the simulator: the TCP follows the commanded target, an object between
    the closed fingers follows the TCP, and a released object drops onto whatever is under it."""

    def __init__(self, fail_first_grasp_of=None):
        from mrrobo.embodiments.pick_place import Receptacle

        floor = _box_points([0.45, -0.38, 0.0], [0.65, -0.22, 0.01], 800, 1)
        walls = np.r_[_box_points([0.45, -0.38, 0.0], [0.46, -0.22, 0.08], 200, 2),
                      _box_points([0.64, -0.38, 0.0], [0.65, -0.22, 0.08], 200, 3)]
        self.points = {
            "banana": _box_points([0.48, 0.08, 0.0], [0.62, 0.12, 0.035], seed=4),
            "can": _box_points([0.40, -0.03, 0.0], [0.46, 0.03, 0.10], seed=5),
            "bin": np.r_[floor, walls],
            "lid": _box_points([0.53, -0.33, 0.01], [0.57, -0.29, 0.03], seed=6),  # already in the bin
        }
        self.bin = Receptacle(lo=np.array([0.45, -0.38, 0.0]), hi=np.array([0.65, -0.22, 0.08]),
                              pos=np.zeros(3), rot=np.eye(3))
        self.tcp = np.array([0.35, 0.0, 0.40, 0.0, 0.0])
        self.held, self.offset = None, None
        self.fail = fail_first_grasp_of
        self.closes = 0
        self.step = 0

    def obstacles(self):
        return [(k, v.min(axis=0), v.max(axis=0)) for k, v in self.points.items()]

    def placed(self, name):
        centre = self.points[name].mean(axis=0)
        return self.held != name and self.bin.contains_xy(centre) and centre[2] < 0.12

    def observation(self, goals):
        from types import SimpleNamespace

        priv = {
            "objects": {g.object: {"pos": self.points[g.object].mean(axis=0), "com": None} for g in goals},
            "points": {k: v.copy() for k, v in self.points.items()},
            "obstacles": self.obstacles(),
            "receptacles": {"bin": self.bin},
            "destinations": {"bin": np.array([0.55, -0.30, 0.08])},
            "table_z": 0.0,
            "finger_heading": np.pi / 2,
            "completion": [self.placed(g.object) for g in goals],
            "sequential": False,
        }
        return SimpleNamespace(state={"eef_state": self.tcp.copy()}, extra={"env_step": self.step, "privileged": priv})

    def apply(self, target):
        self.step += 1
        closing = target[4] >= 0.5 > self.tcp[4]
        opening = target[4] < 0.5 <= self.tcp[4]
        self.tcp = np.asarray(target, dtype=float).copy()
        if closing:
            self.closes += 1
            for name in ("banana", "can"):
                lo, hi = self.points[name].min(axis=0), self.points[name].max(axis=0)
                inside = np.all(self.tcp[:2] > lo[:2]) and np.all(self.tcp[:2] < hi[:2])
                if inside and lo[2] - 0.005 < self.tcp[2] - 0.02 < hi[2] and not (name == self.fail and self.closes == 1):
                    self.held, self.offset = name, self.points[name] - self.tcp[:3]
        if opening and self.held is not None:
            pts = self.points[self.held]
            others = np.concatenate([v for k, v in self.points.items() if k != self.held])
            lo, hi = pts.min(axis=0), pts.max(axis=0)
            under = others[np.all((others[:, :2] >= lo[:2]) & (others[:, :2] <= hi[:2]), axis=1)]
            support = under[:, 2].max() if len(under) else 0.0
            assert lo[2] >= support - 1e-6, "released inside another object"
            self.points[self.held] = pts - [0, 0, lo[2] - support]
            self.held = None
        if self.held is not None:
            self.points[self.held] = self.tcp[:3] + self.offset


def _run_toy(world, spec):
    from mrrobo.embodiments.oracle import OraclePolicy

    policy = OraclePolicy(spec)
    for _ in range(spec.max_tool_calls + 5):
        chunk = policy.act(world.observation(spec.goals))
        if chunk.terminal is not None:
            break
        for action in chunk.actions:
            world.apply(action.data)
    return policy, chunk


def test_oracle_solves_toy_bin_packing_within_the_budget():
    from mrrobo.embodiments.scene_spec import Goal, SceneSpec

    spec = SceneSpec(task_name="toy", instruction="", arena_env="toy", arena_args=(),
                     goals=(Goal("banana", "bin"), Goal("can", "bin")), max_tool_calls=30, control_hz=15.0)
    world = ToyWorld()
    policy, chunk = _run_toy(world, spec)
    assert chunk.terminal is not None and chunk.terminal.reason == "oracle script complete"
    assert world.placed("banana") and world.placed("can")
    assert policy.calls < spec.max_tool_calls
    # The banana lies along the bin's long side, clear of the lid already in the bin.
    banana = world.points["banana"]
    extent = banana.max(axis=0) - banana.min(axis=0)
    assert extent[0] > extent[1]
    assert np.linalg.norm(banana.mean(axis=0)[:2] - world.points["lid"].mean(axis=0)[:2]) > 0.05


def test_oracle_retries_a_failed_grasp():
    from mrrobo.embodiments.scene_spec import Goal, SceneSpec

    spec = SceneSpec(task_name="toy", instruction="", arena_env="toy", arena_args=(),
                     goals=(Goal("can", "bin"),), max_tool_calls=15, control_hz=15.0)
    world = ToyWorld(fail_first_grasp_of="can")
    policy, chunk = _run_toy(world, spec)
    assert world.closes == 2 and world.placed("can")
    assert policy.calls < spec.max_tool_calls


def test_oracle_motion_keeps_its_speeds():
    from mrrobo.embodiments.oracle import FAST, SLOW, Waypoint, motion

    start = np.array([0.4, 0.0, 0.3, 0.0, 0.0])
    steps = motion(start, Waypoint(np.array([0.4, 0.0, 0.1, 0.0, 0.0]), slow_end=0.06, hold_s=0.2), 15.0)
    z = np.array([s[2] for s in steps])
    dz = -np.diff(np.r_[0.3, z])
    assert np.isclose(z[-1], 0.1) and np.all(dz <= FAST / 15.0 + 1e-9)
    assert np.allclose(dz[-3:], 0.0) and np.all(dz[-8:-3] <= SLOW / 15.0 + 1e-9) and dz[0] > SLOW / 15.0
    turn = motion(start, Waypoint(np.array([0.4, 0.0, 0.3, 1.2, 1.0])), 15.0)
    assert len(turn) == 15 and all(s[4] == 1.0 for s in turn)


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


@pytest.mark.parametrize("dtype", ["float32", "bfloat16"])
def test_chunked_token_logprobs_match_full(dtype):
    """Chunked vocabulary projection + log-softmax = the unchunked one, values and gradients."""
    torch = pytest.importorskip("torch")
    from mrrobo.train.trainer import chunked_token_logprobs

    torch.manual_seed(0)
    dt = getattr(torch, dtype)
    n, d, vocab = 37, 16, 101
    head = torch.nn.Linear(d, vocab, bias=False).to(dt)
    hidden = torch.randn(n, d, dtype=dt)
    targets = torch.randint(0, vocab, (n,))
    weights = torch.randn(n)

    def grads(fn):
        h = hidden.clone().requires_grad_(True)
        head.zero_grad(set_to_none=True)
        out = fn(h)
        (out * weights).sum().backward()
        return out.detach(), h.grad.detach().float(), head.weight.grad.detach().float()

    def full(h):  # the previous implementation
        logp = torch.log_softmax(head(h).float(), dim=-1)
        return logp.gather(-1, targets[:, None])[:, 0]

    ref = grads(full)
    for chunk in (1, 5, 37, 512):
        got = grads(lambda h: chunked_token_logprobs(h, head, targets, chunk=chunk))
        assert got[0].dtype == torch.float32 and got[0].shape == (n,)
        assert torch.allclose(got[0], ref[0], atol=1e-5, rtol=1e-5)  # log-probs
        assert torch.allclose(got[1], ref[1], atol=1e-5, rtol=1e-5)  # d/d hidden (reaches the LoRA)
        # d/d head weight: in bf16 the per-chunk partial sums round once more (1 ulp); lm_head is
        # frozen in training, so this gradient is never used.
        atol, rtol = (1e-5, 1e-5) if dtype == "float32" else (0.05, 0.02)
        assert torch.allclose(got[2], ref[2], atol=atol, rtol=rtol)
    with torch.no_grad():
        assert torch.allclose(chunked_token_logprobs(hidden, head, targets, chunk=4), full(hidden), atol=1e-5)
    assert chunked_token_logprobs(hidden[:0], head, targets[:0]).shape == (0,)


def test_outcomes_from_log_with_nearby_and_strict_grasp():
    log = {"samples": [{"scene_id": "a-s1", "status": "success", "scene_metadata": {"seed": 1},
                        "epochs": [{"lb_success": 0.0, "lb_nearby": 1.0, "lb_grasp": 0.0, "lb_lift": 0.0,
                                    "lb_transport": 0.0, "lb_model_chunks": 6.0}],
                        "trial_metadata": [{"llm_usage": {"llm_calls": 6}}]}]}
    [o] = outcomes_from_eval_log(log)
    assert o.nearby and not o.grasp and o.partial_score == pytest.approx(0.1)


def test_outcome_from_legacy_json():
    legacy = {"scene_id": "a", "seed": 0, "success": False, "grasp": True, "lift": False, "transport": False,
              "llm_calls": 15, "malformed_calls": 0, "status": "scored", "error": None, "partial_score": 0.1}
    o = EpisodeOutcome.from_json(legacy)
    assert o.nearby and not o.grasp
    assert EpisodeOutcome.from_json(o.to_json()) == o


# ------------------------------------------------------------------ nearby vs strict grasp

TOP_DOWN = np.array([1.0, 0.0, 0.0, 0.0])  # XYZW: half turn about x, the hand's z axis points down; fingers close along -y


def _state(points, tcp, opening, closed=True, quat=TOP_DOWN):
    from mrrobo.embodiments.geometry import Box
    from mrrobo.embodiments.predicates import WorldState

    lo, hi = points.min(axis=0), points.max(axis=0)
    box = Box(np.zeros(3), np.array([0.0, 0.0, 0.0, 1.0]), lo, hi)
    return WorldState(tcp=np.asarray(tcp, float), gripper_closed=closed, finger_opening=opening,
                      objects={"obj": box.center()}, object_speeds={"obj": 0.0}, destinations={},
                      object_boxes={"obj": box}, tcp_quat=quat, object_points={"obj": points})


def test_strict_grasp_needs_the_object_between_the_pads():
    from mrrobo.embodiments.predicates import is_grasped, is_nearby

    # A 14 x 4 x 3.5 cm bar along x; the fingers close across it (world y) at its middle.
    bar = _box_points([0.48, 0.08, 0.0], [0.62, 0.12, 0.035], n=3000, seed=1)
    held = _state(bar, [0.55, 0.10, 0.02], opening=0.04)
    assert is_nearby(held, "obj") and is_grasped(held, "obj")
    # Closed on nothing: fingers shut (no opening left).
    assert not is_nearby(_state(bar, [0.55, 0.10, 0.02], opening=0.001), "obj")
    # Open gripper: never a grasp.
    assert not is_grasped(_state(bar, [0.55, 0.10, 0.02], opening=0.04, closed=False), "obj")
    # Without the hand pose or surface points the strict test cannot pass.
    assert not is_grasped(_state(bar, [0.55, 0.10, 0.02], opening=0.04, quat=None), "obj")


def test_nearby_but_not_grasped_in_a_curved_objects_empty_box_space():
    from mrrobo.embodiments.predicates import is_grasped, is_nearby

    # An L (banana-like): its bounding box covers an empty corner. The fingers stopped on something
    # else (opening 2 cm) at that corner: inside the box, so "nearby", but nothing between the pads.
    ell = np.r_[_box_points([0.48, 0.08, 0.0], [0.62, 0.11, 0.03], n=1500, seed=2),
                _box_points([0.59, 0.11, 0.0], [0.62, 0.20, 0.03], n=1500, seed=3)]
    corner = _state(ell, [0.52, 0.17, 0.015], opening=0.02)
    assert is_nearby(corner, "obj") and not is_grasped(corner, "obj")
    # Fingers stopped beside the bar, one pad on its edge: nearby (within the margin) but not held.
    bar = _box_points([0.48, 0.08, 0.0], [0.62, 0.12, 0.035], n=3000, seed=1)
    beside = _state(bar, [0.55, 0.128, 0.02], opening=0.012)
    assert is_nearby(beside, "obj") and not is_grasped(beside, "obj")


def test_tracker_latches_nearby_and_grasp_separately():
    from mrrobo.embodiments.predicates import GRASP_HOLD_STEPS, SubtaskTracker
    from mrrobo.embodiments.scene_spec import Goal, SceneSpec

    spec = SceneSpec(task_name="toy", instruction="", arena_env="toy", arena_args=(), goals=(Goal("obj", None),))
    bar = _box_points([0.48, 0.08, 0.0], [0.62, 0.12, 0.035], n=3000, seed=1)
    ell = np.r_[_box_points([0.48, 0.08, 0.0], [0.62, 0.11, 0.03], n=1500, seed=2),
                _box_points([0.59, 0.11, 0.0], [0.62, 0.20, 0.03], n=1500, seed=3)]
    loose = SubtaskTracker(spec)
    loose.start(_state(ell, [0.52, 0.17, 0.3], opening=0.085, closed=False))
    # The first closed step follows a fully open one, so the fingers are not yet still.
    for _ in range(GRASP_HOLD_STEPS + 1):
        flags = loose.update(_state(ell, [0.52, 0.17, 0.015], opening=0.02))
    assert flags["nearby"] and not flags["grasp"]
    held = SubtaskTracker(spec)
    held.start(_state(bar, [0.55, 0.10, 0.3], opening=0.085, closed=False))
    for i in range(GRASP_HOLD_STEPS + 1):
        flags = held.update(_state(bar, [0.55, 0.10, 0.02], opening=0.04))
        assert flags["grasp"] == (i == GRASP_HOLD_STEPS)
    assert flags["nearby"] and flags["grasp"]


def test_relabel_reruns_the_grader_on_a_state_log(tmp_path):
    from mrrobo.eval.relabel import relabel

    bar = _box_points([-0.07, -0.02, -0.0175], [0.07, 0.02, 0.0175], n=3000, seed=1)  # local, centred
    ell = np.r_[_box_points([-0.07, -0.06, -0.015], [0.07, -0.03, 0.015], n=1500, seed=2),
                _box_points([0.04, -0.03, -0.015], [0.07, 0.06, 0.015], n=1500, seed=3)]

    def log(points, tcp_xy, opening):
        header = {"kind": "header", "task": "toy", "seed": 0, "goals": [["obj", None]], "lift_height": 0.06,
                  "dest_radius": 0.07, "local_points": {"obj": points.tolist()}}
        pose = [[0.55, 0.10, 0.0175], [0.0, 0.0, 0.0, 1.0]]
        rows = [{"t": 0, "tcp": [0.55, 0.10, 0.3], "tcp_quat": TOP_DOWN.tolist(), "closed": False,
                 "opening": 0.085, "objects": {"obj": pose}, "flags": {}}]
        rows += [{"t": t, "tcp": [*tcp_xy, 0.02], "tcp_quat": TOP_DOWN.tolist(), "closed": True,
                  "opening": opening, "objects": {"obj": pose}, "flags": {}} for t in range(1, 15)]
        path = tmp_path / f"log{len(list(tmp_path.iterdir()))}.jsonl"
        path.write_text("".join(json.dumps(r) + "\n" for r in [header, *rows]))
        return relabel(path)

    held = log(bar, [0.55, 0.10], 0.04)
    assert held["relabeled"]["nearby"] and held["relabeled"]["grasp"]
    corner = log(ell, [0.51, 0.13], 0.02)
    assert corner["relabeled"]["nearby"] and not corner["relabeled"]["grasp"]
    assert corner["closest_strict"]["between"] == 0


def test_thin_feature_pinch_counts_once_carried():
    from mrrobo.embodiments.predicates import GRASP_HOLD_STEPS, SubtaskTracker
    from mrrobo.embodiments.scene_spec import Goal, SceneSpec

    # A bowl held by its rim: the pads pinch to 2 mm (an "empty" close), then the bowl rises with the hand.
    spec = SceneSpec(task_name="toy", instruction="", arena_env="toy", arena_args=(), goals=(Goal("obj", None),))
    bowl = _box_points([0.45, 0.0, 0.0], [0.61, 0.16, 0.06], n=3000, seed=4)
    tracker = SubtaskTracker(spec)
    tracker.start(_state(bowl, [0.46, 0.08, 0.3], opening=0.085, closed=False))
    for _ in range(GRASP_HOLD_STEPS + 1):  # pinched, still on the table: nothing yet
        flags = tracker.update(_state(bowl, [0.46, 0.08, 0.05], opening=0.002))
    assert not any(flags.values())
    for dz in np.linspace(0.0, 0.10, 30):
        flags = tracker.update(_state(bowl + [0, 0, dz], [0.46, 0.08, 0.05 + dz], opening=0.002))
    assert flags["grasp"] and flags["lift"] and not flags["nearby"]
