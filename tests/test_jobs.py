import asyncio

from mrrobo.proxy.jobs import Job, JobQueue


def test_shutdown_drains_idle_long_polls_without_leasing_more_jobs():
    import pytest

    async def scenario():
        q = JobQueue()
        idle = asyncio.create_task(q.next_group("w1", 8))
        await asyncio.sleep(0)
        assert not idle.done()
        await q.close()
        assert await asyncio.wait_for(idle, 1) == []
        assert await asyncio.wait_for(q.next("w2"), 1) is None
        with pytest.raises(RuntimeError, match="shutdown"):
            await q.submit([Job("a", "g", "/t/A", 0, "k/a")])
        pending = JobQueue()
        await pending.submit([Job("a", "g", "/t/A", 0, "k/a")])
        await pending.close()
        assert await pending.next_group("w0", 8) == []

    asyncio.run(scenario())


def test_affinity_and_infra_retry():
    async def scenario():
        q = JobQueue(max_attempts=2)
        await q.submit([Job("a", "g", "/t/A", 0, "k/a"), Job("b", "g", "/t/B", 0, "k/b"), Job("c", "g", "/t/A", 1, "k/c")])
        first = await q.next("w0")
        assert first["task_dir"] == "/t/A"
        second = await q.next("w0")
        assert second["job_id"] == "c", "worker should keep its loaded task"
        q.complete({"job_id": "a", "status": "infra_error"})  # retried once with a fresh episode key
        retry = await q.next("w1")
        assert retry["job_id"] == "a" and retry["episode_key"] == "k/a-r1"
        q.complete({"job_id": "a", "status": "scored"})
        q.complete({"job_id": "c", "status": "scored"})
        b = await q.next("w1")
        q.complete({"job_id": b["job_id"], "status": "scored"})
        results = await q.wait_all(["a", "b", "c"], timeout_s=60, poll_s=0.01)
        assert set(results) == {"a", "b", "c"}

    asyncio.run(scenario())


def test_dead_worker_jobs_are_retried_then_failed():
    async def scenario():
        q = JobQueue(max_attempts=2)
        await q.submit([Job("a", "g", "/t/A", 0, "k/a")])
        await q.next("w0")
        assert q.release_worker("w0") == 1  # the worker crashed: retried with a fresh key
        retry = await q.next("w1")
        assert retry["episode_key"] == "k/a-r1"
        assert q.release_worker("w1") == 1  # out of attempts: an infra error, not a hang
        results = await q.wait_all(["a"], timeout_s=60, poll_s=0.01)
        assert results["a"]["status"] == "infra_error"

    asyncio.run(scenario())


def test_worker_pool_restarts_exited_workers(tmp_path):
    import sys

    import pytest

    from mrrobo.config import RunConfig, WorkersConfig
    from mrrobo.train.loop import WorkerPool

    fake = tmp_path / "python"  # a "worker" that exits at once
    fake.write_text(f"#!/bin/sh\nexec {sys.executable} -c 'raise SystemExit(3)'\n")
    fake.chmod(0o755)
    cfg = RunConfig(name="pool", workers=WorkersConfig(per_gpu={0: 1}, worker_python=str(fake)))
    released = []
    pool = WorkerPool(cfg, "http://x", tmp_path / "workers", on_restart=released.append, max_restarts=2)
    for _ in range(2):
        pool.procs["g0w0"].wait()
        pool.check()
    assert released == ["g0w0", "g0w0"] and pool.restarts == 2
    pool.procs["g0w0"].wait()
    with pytest.raises(RuntimeError, match="3 worker exits"):
        pool.check()


def test_native_backend_is_scoped_to_grouped_policy_workers(tmp_path, monkeypatch):
    import os

    import pytest

    from mrrobo.config import RunConfig, WorkersConfig
    from mrrobo.train.loop import WorkerPool

    with pytest.raises(ValueError, match="rollout_lanes"):
        WorkersConfig(rollout_backend="batched")
    with pytest.raises(ValueError, match="rollout_backend"):
        WorkersConfig(rollout_backend="accelerated", rollout_lanes=8)
    with pytest.raises(ValueError, match="compact_pairs"):
        WorkersConfig(rollout_lanes=16, compact_pairs=True)
    monkeypatch.delenv("ISAAC_PHYSX_BACKEND", raising=False)
    monkeypatch.setattr(WorkerPool, "_spawn", lambda *a: None)
    for backend in ("stock", "graphs", "batched"):
        workers = WorkersConfig(per_gpu={1: 1}, worker_python="worker", rollout_lanes=8, rollout_backend=backend,
                                compact_pairs=backend == "batched")
        cfg = RunConfig(name="pool", workers=workers)
        for teacher in (True, False):
            pool = WorkerPool(cfg, "http://x", tmp_path, teacher_only=teacher)
            cmd, env, _ = pool._spawn_args["g1w0"]
            assert env["CUDA_VISIBLE_DEVICES"] == "1"
            assert ("--rollout-lanes" in cmd) == (not teacher)
            assert ("--compact-pairs" in cmd) == (not teacher and backend == "batched")
            if teacher or backend == "stock":
                assert cmd[:3] == ["worker", "-m", "mrrobo.train.worker"]
                assert "ISAAC_PHYSX_BACKEND" not in env
            else:
                assert cmd[:9] == ["worker", "-m", "isaac_sim_accelerator", "worker", "-u", "-m",
                                   "isaac_sim_accelerator.lab", "-m", "mrrobo.train.worker"]
                assert env["ISAAC_PHYSX_BACKEND"] == backend
                assert env["EHSBENCH_PREFILL_LAYOUTS"] == "0"
    assert "ISAAC_PHYSX_BACKEND" not in os.environ


def test_group_lease_is_atomic_and_does_not_mix_prompts():
    async def scenario():
        q = JobQueue()
        await q.submit([Job("a", "g", "A", 0, "a"), Job("b", "g", "A", 1, "b"),
                        Job("c", "h", "A", 0, "c"), Job("d", "g", "A", 0, "d"),
                        Job("e", "g", "A", 0, "e", agent={"view": "random"}),
                        Job("f", "g", "B", 0, "f"), Job("g", "g", "A", 0, "g")])
        batch = await q.next_group("w", 2)
        assert [j["job_id"] for j in batch] == ["a", "d"]
        assert [j["job_id"] for j in await q.next_group("w2", 8)] == ["b"]
        assert q.release_worker("w") == 2
        retry = await q.next_group("w3", 8)
        assert {j["episode_key"] for j in retry} == {"a-r1", "d-r1", "g"}
        assert q.release_worker("w3") == 3
        assert (await q.next("w4"))["episode_key"] == "g-r1"

    asyncio.run(scenario())


def test_cost_order_only_affects_submission():
    from types import SimpleNamespace

    from mrrobo.config import RunConfig, WorkersConfig
    from mrrobo.train.loop import RLRun

    run = object.__new__(RLRun)
    run.cfg = RunConfig("order", workers=WorkersConfig(rollout_lanes=8, longest_first=True))
    run.teacher_only = False
    run.train_tasks = {name: SimpleNamespace(goals=list(range(n)), max_env_steps=length)
                       for name, n, length in (("a", 1, 100), ("b", 3, 90), ("c", 1, 300))}
    jobs = run._jobs([("a", 123), ("b", 124), ("c", 125)], 2, "tag")
    original = [j.episode_key for j in jobs]
    ordered = run._queue_order(jobs)
    assert [j.task_dir for j in ordered] == ["b", "b", "c", "c", "a", "a"]
    assert [j.episode_key for j in ordered] == original[2:] + original[:2]
    assert [j.episode_key for j in jobs] == original
    run.teacher_only = True
    assert run._queue_order(jobs) is jobs


def test_old_poll_and_stale_result_cannot_take_a_replacement_lease():
    async def scenario():
        q = JobQueue()
        first_poll = asyncio.create_task(q.next_group("w", 8))
        await asyncio.sleep(0)
        assert q.release_worker("w") == 0
        await q.submit([Job("a", "g", "A", 0, "k")])
        assert await first_poll == []
        job = await q.next("w")
        assert q.release_worker("w") == 1
        retry = await q.next("w")
        q.complete({**job, "status": "scored", "worker": "w"})
        q.complete({**retry, "status": "scored", "worker": "other"})
        q.complete({**retry, "status": "policy_error", "worker": "w"})
        results = await q.wait_all(["a"], 5)
        assert results["a"]["status"] == "policy_error"
        assert results["a"]["episode_key"] == "k-r1"

    asyncio.run(scenario())
