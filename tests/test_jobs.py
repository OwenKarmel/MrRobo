import asyncio

from mrrobo.proxy.jobs import Job, JobQueue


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
