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
