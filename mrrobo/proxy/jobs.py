"""A minimal in-process job queue that simulator workers poll over HTTP.

Jobs from the same group (task, seed) go to the same worker when possible, so the Arena scene
is built once per group rather than once per episode.
"""

from __future__ import annotations

import asyncio
import time
from collections import deque
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from typing import Any

POLL_WAIT_S = 20.0


@dataclass
class Job:
    job_id: str
    group_id: str
    task_dir: str
    seed: int
    episode_key: str
    agent: dict[str, Any] = field(default_factory=dict)
    """Agent-policy parameters (max tool calls, temperature, image horizon...)."""
    attempts: int = 0


class JobQueue:
    def __init__(self, max_attempts: int = 2):
        self._pending: deque[Job] = deque()
        self._inflight: dict[str, tuple[Job, str, float]] = {}
        self._results: dict[str, dict[str, Any]] = {}
        self._worker_task: dict[str, str] = {}
        self._generation: dict[str, int] = {}
        self._cv = asyncio.Condition()
        self._closed = False
        self.max_attempts = max_attempts

    async def close(self) -> None:
        """Release idle HTTP long polls before the trainer shuts down its proxy."""
        async with self._cv:
            self._closed = True
            self._cv.notify_all()

    async def submit(self, jobs: list[Job]) -> None:
        async with self._cv:
            if self._closed:
                raise RuntimeError("Cannot submit jobs after shutdown")
            self._pending.extend(jobs)
            self._cv.notify_all()

    async def next(self, worker: str) -> dict[str, Any] | None:
        jobs = await self.next_group(worker, 1)
        return jobs[0] if jobs else None

    async def next_group(self, worker: str, limit: int) -> list[dict[str, Any]]:
        """Lease up to limit attempts of one prompt atomically. Never pad with another prompt."""
        if limit < 1:
            raise ValueError("limit must be positive")
        generation = self._generation.get(worker, 0)
        deadline = time.monotonic() + POLL_WAIT_S
        async with self._cv:
            while not self._pending and not self._closed:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    return []
                try:
                    await asyncio.wait_for(self._cv.wait(), remaining)
                except TimeoutError:
                    return []
            # A disconnected long poll may still be waiting when a replacement
            # worker takes over the same name after an update or Kit exit.
            if self._closed or generation != self._generation.get(worker, 0):
                return []
            first = self._pick(worker)
            jobs = [first]
            if limit > 1 and not first.agent.get("teacher"):
                remaining = deque()
                for job in self._pending:
                    if (len(jobs) < limit and job.group_id == first.group_id and job.seed == first.seed
                            and job.task_dir == first.task_dir and job.agent == first.agent):
                        jobs.append(job)
                    else:
                        remaining.append(job)
                self._pending = remaining
            self._worker_task[worker] = first.task_dir
            for job in jobs:
                job.attempts += 1
                self._inflight[job.job_id] = (job, worker, time.monotonic())
            return [asdict(job) for job in jobs]

    def _pick(self, worker: str) -> Job:
        """Prefer a job whose task this worker's simulator already has loaded."""
        loaded = self._worker_task.get(worker)
        if loaded is not None:
            for i, job in enumerate(self._pending):
                if job.task_dir == loaded:
                    del self._pending[i]
                    return job
        return self._pending.popleft()

    async def cancel_pending(self, job_ids: list[str]) -> list[str]:
        """Drop these jobs if no worker has taken them yet; returns the ids that were dropped."""
        wanted = set(job_ids)
        async with self._cv:
            dropped = [j.job_id for j in self._pending if j.job_id in wanted]
            self._pending = deque(j for j in self._pending if j.job_id not in wanted)
        return dropped

    def complete(self, result: dict[str, Any]) -> None:
        job_id = result["job_id"]
        entry = self._inflight.get(job_id)
        if entry is None:
            return
        job, owner, _ = entry
        if result.get("worker", owner) != owner or result.get("episode_key", job.episode_key) != job.episode_key:
            return
        del self._inflight[job_id]
        if result.get("status") == "infra_error" and job.attempts < self.max_attempts:
            job.episode_key = f"{job.episode_key}-r{job.attempts}"
            self._pending.appendleft(job)
            return
        self._results[job_id] = result

    def release_worker(self, worker: str) -> int:
        """Return a dead worker's in-flight jobs to the queue (as a retry); the count released."""
        self._generation[worker] = self._generation.get(worker, 0) + 1
        self._worker_task.pop(worker, None)
        mine = [jid for jid, (_, w, _) in self._inflight.items() if w == worker]
        for jid in mine:
            job, _, _ = self._inflight.pop(jid)
            if job.attempts < self.max_attempts:
                job.episode_key = f"{job.episode_key}-r{job.attempts}"
                self._pending.appendleft(job)
            else:
                self._results[jid] = {"job_id": jid, "status": "infra_error", "error": f"worker {worker} exited"}
        return len(mine)

    def requeue_stale(self, timeout_s: float) -> int:
        """Return jobs whose worker went silent to the queue; the count requeued."""
        now = time.monotonic()
        stale = [jid for jid, (_, _, t) in self._inflight.items() if now - t > timeout_s]
        for jid in stale:
            job, _, _ = self._inflight.pop(jid)
            if job.attempts < self.max_attempts:
                job.episode_key = f"{job.episode_key}-r{job.attempts}"
                self._pending.appendleft(job)
            else:
                self._results[jid] = {"job_id": jid, "status": "infra_error", "error": "worker timeout"}
        return len(stale)

    async def wait_all(
        self, job_ids: list[str], timeout_s: float, poll_s: float = 2.0, *,
        check_workers: Callable[[], None] | None = None,
    ) -> dict[str, dict[str, Any]]:
        while True:
            if all(jid in self._results for jid in job_ids):
                return {jid: self._results.pop(jid) for jid in job_ids}
            if check_workers is not None:
                check_workers()
            async with self._cv:
                self.requeue_stale(timeout_s)
                if self._pending:
                    self._cv.notify_all()
            await asyncio.sleep(poll_s)
