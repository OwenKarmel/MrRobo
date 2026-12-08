"""DROID warm start and GRPO pieces on CPU: teacher demonstrations through the real proxy and agent,
the teacher's call mapping, the success-spread keep rule, the CISPO loss, the reward and the plan."""

from __future__ import annotations

import json
import types

import numpy as np
import pytest

from mrrobo.train.advantages import Scored, group_advantages


def test_success_spread_keeps_only_groups_that_differ_in_success():
    eps = [
        # g0: same success, rewards differ only by a malformed-call penalty -> dropped
        Scored("a", "g0", 0.0, False), Scored("b", "g0", -0.05, False),
        # g1: one success -> kept
        Scored("c", "g1", 1.0, True), Scored("d", "g1", 0.02, False),
        # g2: all solved -> dropped
        Scored("e", "g2", 1.0, True), Scored("f", "g2", 1.0, True),
    ]
    adv, dropped = group_advantages(eps, keep="success_spread")
    assert set(adv) == {"c", "d"} and dropped == 2
    adv, dropped = group_advantages(eps, keep="reward_spread")
    assert set(adv) == {"a", "b", "c", "d"} and dropped == 1


def test_cispo_loss_keeps_gradient_on_clipped_tokens():
    torch = pytest.importorskip("torch")
    from mrrobo.train.loss import cispo_loss

    logp = torch.tensor([-1.0, -0.1, -2.0], requires_grad=True)
    sampler = torch.tensor([-1.0, -3.0, -2.0])  # token 1: ratio e^2.9, far above the clip
    loss, stats = cispo_loss(logp, sampler, torch.full((3,), 0.5), torch.ones(3), max_ratio=2.0, normalizer=3.0)
    loss.backward()
    assert torch.allclose(logp.grad, torch.tensor([-0.5, -1.0, -0.5]) / 3)  # weights 1, 2 (clipped), 1
    assert stats["clipped_frac"] == pytest.approx(1 / 3)


def test_success_tiebreak_reward():
    from mrrobo.reward import EpisodeOutcome, episode_reward

    base = dict(scene_id="s", seed=0, llm_calls=5, malformed_calls=1, status="scored")
    lifted = EpisodeOutcome(success=False, nearby=True, grasp=True, lift=True, transport=False, **base)
    solved = EpisodeOutcome(success=True, nearby=True, grasp=True, lift=True, transport=True, **base)
    assert episode_reward(solved, "success_tiebreak", 0.05, 0.1) == pytest.approx(0.95)
    assert episode_reward(lifted, "success_tiebreak", 0.05, 0.1) == pytest.approx(0.1 * lifted.partial_score - 0.05)


def test_plan_spreads_groups_by_rate(tmp_path):
    import dataclasses

    from mrrobo.config import PlanConfig, RunConfig, TrainConfig
    from mrrobo.train.droid_pipeline import plan

    rates = {"easy": {"success": 1.0}, "mid": {"success": 0.5}, "hard": {"success": 0.0}, "some": {"success": 0.25}}
    (tmp_path / "rates.json").write_text(json.dumps(rates))
    cfg = RunConfig(name="p", out_dir=str(tmp_path), train=TrainConfig(steps=10, groups_per_step=8),
                    plan=dataclasses.replace(PlanConfig(), seed_start=100))
    doc = json.loads(plan(cfg, tmp_path / "rates.json").read_text())
    main = [r for r in doc["rows"] if not r["spare"]]
    assert len(main) == 80 and all(sum(r["step"] == s for r in main) == 8 for s in range(1, 11))
    per = doc["groups_per_task"]
    assert per["mid"] > per["some"] > per["easy"] >= 1 and per["easy"] == per["hard"]
    seeds = [(r["task"], r["seed"]) for r in doc["rows"]]
    assert len(seeds) == len(set(seeds)) and min(s for _, s in seeds) == 100
    assert {r["step"] for r in doc["rows"] if r["spare"]} == {11}


class _Oracle:
    """Stands in for the scripted oracle: a fixed list of (target, hold, label), then done."""

    def __init__(self, plan):
        self.plan, self.goal = list(plan), types.SimpleNamespace(object="banana", destination="bowl")
        self.last_wp = None

    def act(self, obs):
        from inspect_robots import Action, ActionChunk, Termination

        from mrrobo.embodiments.oracle import Waypoint

        if not self.plan:
            return ActionChunk(actions=(), terminal=Termination("done", "oracle script complete"))
        target, hold, label = self.plan.pop(0)
        self.last_wp = Waypoint(np.asarray(target, float), hold_s=hold, label=label)
        return ActionChunk(actions=(Action(data=np.asarray(target, float)),))


def test_teacher_maps_waypoints_to_agent_calls():
    from mrrobo.train.teacher import OracleTeacher

    teacher = OracleTeacher.__new__(OracleTeacher)
    teacher.queue, teacher.commanded = [], None
    teacher.oracle = _Oracle([
        ([0.5, 0.1, 0.2, 0.3, 0.0], 0.4, "above the grasp"),
        ([0.5, 0.1, 0.03, 0.3, 0.0], 0.3, "descend"),
        ([0.5, 0.1, 0.03, 0.3, 1.0], 1.0, "close"),  # gripper only: no sleep (the agent closes slowly)
        ([0.5, 0.1, 0.15, 0.3, 1.0], 0.6, "lift"),  # a held move: followed by a sleep
        ([0.5, 0.1, 0.15, 0.3, 1.0], 2.0, "wait for the tracker"),  # a pure hold: a sleep
    ])
    teacher.observation = types.SimpleNamespace(state={"eef_state": [0.4, 0.0, 0.3, 0.0, 0.0]})
    calls = [teacher.next_call() for _ in range(7)]
    assert [c["name"] for c in calls] == ["move_to", "move_to", "move_to", "move_to", "sleep", "sleep", "done"]
    assert set(calls[0]["arguments"]["targets"]) == {"x", "y", "z", "yaw", "gripper"}  # first move: every dimension
    assert calls[1]["arguments"]["targets"] == {"z": 0.03}
    assert calls[2]["arguments"]["targets"] == {"gripper": 1.0}
    assert calls[4]["arguments"]["seconds"] == 0.6 and calls[5]["arguments"]["seconds"] == 2.0
    assert "banana" in calls[1]["arguments"]["note"]


transformers = pytest.importorskip("transformers")
MODEL, REVISION = "Qwen/Qwen3.5-4B", "851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a"


def test_teacher_demonstration_through_proxy(tmp_path):
    """The real agent with the teacher's transport, against the real proxy with no model: the
    teacher's calls are executed by the agent and logged as the sampled tokens."""
    pytest.importorskip("fastapi")
    from fastapi.testclient import TestClient
    from inspect_robots import Scene, Task
    from inspect_robots import eval as inspect_eval
    from inspect_robots_agent import LLMAgentPolicy

    from mrrobo.proxy.render import QwenRenderer
    from mrrobo.proxy.sampler import TeacherOnlySampler
    from mrrobo.proxy.server import Proxy, make_app
    from mrrobo.reward import episode_scorers, outcomes_from_eval_log
    from mrrobo.train.teacher import TeacherTransport
    from tests.test_proxy_e2e import _Bridge

    try:
        processor = transformers.AutoProcessor.from_pretrained(MODEL, revision=REVISION)
    except Exception as exc:  # offline
        pytest.skip(f"processor unavailable: {exc}")
    renderer = QwenRenderer(processor)
    proxy = Proxy(renderer, TeacherOnlySampler(), max_output_tokens=256, temperature=1.0, max_model_len=16384,
                  episodes_dir=tmp_path / "episodes")
    client = TestClient(make_app(proxy))
    calls = [{"name": "sleep", "arguments": {"seconds": 0.5, "note": "Wait and look."}},
             {"name": "done", "arguments": {"summary": "finished"}}]
    teacher = types.SimpleNamespace(next_call=lambda: calls.pop(0))
    transport = TeacherTransport(teacher, inner=_Bridge(client))

    class Policy(LLMAgentPolicy):
        def act(self, observation):
            transport.turn_requests = 0
            return super().act(observation)

    key = "w0/demo1"
    policy = Policy(model="mrrobo", base_url="http://testserver/v1", api_key_env="K", env={"K": key},
                    transport=transport, max_llm_calls=15, image_horizon=None, depth="off")
    task = Task(name="reach", scenes=[Scene(id="s0", instruction="reach the cube", init_seed=0, metadata={"seed": 0})],
                scorer=episode_scorers(), max_steps=50)
    logs = inspect_eval(task, policy, "cubepick", log_dir=str(tmp_path / "logs"))
    [outcome] = outcomes_from_eval_log(logs[0])
    assert outcome.status == "scored" and outcome.llm_calls == 2 and outcome.malformed_calls == 0
    assert transport.clean and not calls

    path = proxy.finish_episode(key, {})
    data = np.load(path / "tokens.npz")
    ids, mask = data["token_ids"].tolist(), data["loss_mask"].astype(bool)
    sampled = [t for t, m in zip(ids, mask) if m]
    expected = (renderer.assistant_call_ids("sleep", {"seconds": 0.5, "note": "Wait and look."})
                + renderer.assistant_call_ids("done", {"summary": "finished"}))
    assert sampled == expected
    assert json.loads((path / "episode.json").read_text())["turns"][0]["well_formed"]


def test_resume_runs_the_remaining_steps_with_their_schedule_rows_and_unused_spares(tmp_path):
    import asyncio
    import dataclasses
    import time

    from mrrobo.config import EvalConfig, RunConfig, TrainConfig
    from mrrobo.train.loop import RLRun

    cfg = RunConfig(name="r", train=dataclasses.replace(TrainConfig(), steps=20, start_step=12, start_spares_used=11),
                    eval=dataclasses.replace(EvalConfig(), dev_every_steps=0))
    run = object.__new__(RLRun)  # no proxy, workers or model: only the step loop and the schedule
    run.cfg, run.started, run.run_dir = cfg, time.monotonic(), tmp_path
    run._pool = types.SimpleNamespace(check=lambda: None)
    run.train_tasks = {"/t/task_a": None}
    run.schedule = [{"step": s, "task": "task_a", "seed": 1000 * s + i} for s in range(1, 21) for i in range(2)]
    run.schedule += [{"step": 21, "task": "task_a", "seed": 99000 + i, "spare": True} for i in range(15)]
    run._spares_used = cfg.train.start_spares_used
    ran = []

    async def start():
        pass

    async def train_step(step):
        ran.append(step)

    run.start, run.stop, run.train_step = start, lambda: None, train_step
    asyncio.run(run.run())
    assert ran == list(range(12, 20))
    # step index 12 samples the schedule's step-13 rows and would save adapters/step013
    assert run._planned_groups(12) == [("/t/task_a", 13000), ("/t/task_a", 13001)]
    assert run._spare_groups(2) == [("/t/task_a", 99011), ("/t/task_a", 99012)]

    (tmp_path / "STOP").touch()  # ends the run after the current step
    ran.clear()
    run._log = lambda row: None
    asyncio.run(run.run())
    assert ran == [12]

    run.cfg = dataclasses.replace(cfg, train=dataclasses.replace(cfg.train, start_step=20))
    with pytest.raises(AssertionError):
        asyncio.run(run.run())


def test_prestarted_spares_top_up_like_the_sequential_rule(tmp_path, monkeypatch):
    """With train.prestart_spares the spares run alongside the planned groups, but only the first
    ``min_kept_groups - kept`` are used (in schedule order); the rest are cancelled or discarded."""
    import asyncio
    import dataclasses
    import time

    import mrrobo.train.trainer as trainer_mod
    from mrrobo.config import RunConfig, TrainConfig
    from mrrobo.proxy.jobs import JobQueue
    from mrrobo.train.loop import RLRun

    train = dataclasses.replace(TrainConfig(), steps=1, group_size=2, groups_per_step=2, min_kept_groups=2,
                                keep="success_spread", prestart_spares=True)
    cfg = RunConfig(name="r", train=train)
    run = object.__new__(RLRun)
    run.cfg, run.started, run.run_dir = cfg, time.monotonic(), tmp_path
    run._pool = None
    run.train_tasks = {"/t/task_a": None}
    run.schedule = [{"step": 1, "task": "task_a", "seed": s} for s in (1, 2)]
    run.schedule += [{"step": 2, "task": "task_a", "seed": 100 + i, "spare": True} for i in range(4)]
    run._spares_used = 0
    run.curriculum = types.SimpleNamespace(record=lambda *a: False, state=lambda: {})
    run._agent_params = lambda: {}
    logged = []
    run._log = logged.append
    queue = JobQueue()
    finished = []

    def finish_episode(key, extra):
        d = tmp_path / key.replace("/", "__")
        d.mkdir(parents=True)
        (d / "episode.json").write_text(json.dumps({"num_tokens": 1}))
        finished.append(key)
        return d

    async def nop(*a):
        pass

    run.proxy = types.SimpleNamespace(jobs=queue, store=types.SimpleNamespace(pop=lambda k: None),
                                      finish_episode=finish_episode, sleep=nop, wake=nop)
    trained = []
    monkeypatch.setattr(trainer_mod, "make_trainer", lambda c: types.SimpleNamespace(
        train_step=lambda batch, *a: trained.append(batch) or {},
        save_adapter=lambda p: p, save_optimizer=lambda p: None, offload=lambda: None))
    run.trainer = None

    async def worker():
        while True:
            job = await queue.next("w")
            if job is None:
                continue
            # planned seed 1 differs in success (kept), seed 2 does not; every spare differs
            k = int(job["job_id"].rsplit("-e", 1)[1])
            success = (job["seed"] == 1 or job["seed"] >= 100) and k == 0
            out = {"scene_id": "s", "seed": job["seed"], "success": success, "grasp": False, "lift": False,
                   "transport": False, "llm_calls": 1, "malformed_calls": 0, "status": "scored"}
            queue.complete({"job_id": job["job_id"], "status": "scored", "outcome": out})

    async def main():
        w = asyncio.create_task(worker())
        await run.train_step(0)
        w.cancel()

    asyncio.run(main())
    row = logged[-1]
    assert row["topped_up"] == 1 and row["spares_used"] == 1 and run._spares_used == 1
    assert row["episodes"] == 6  # 2 planned groups + the first spare group, 2 tries each
    assert sorted({k.split("/")[1].split("-e")[0] for k in finished}) == ["step000-g0", "step000-g1", "step000t-g0"]
    assert len(trained[0]) == 4  # planned g0 and spare g0 kept
    assert run._peek_spare_groups(1) == [("/t/task_a", 101)]


