"""Drive blocking Inspect policies concurrently while keeping Kit on the main thread."""

from __future__ import annotations

from collections.abc import Callable
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
from queue import SimpleQueue
from typing import Any


@dataclass
class Request:
    index: int
    kind: str
    payload: Any
    reply: Future


class Lockstep:
    """One outstanding operation per policy. A slow policy never advances its peers' clocks.

    Image reads do not advance time. Episodes may finish at different steps, including
    before the first action or when a request fails. Inactive indices are never reused
    in the same group. The simulator owns all reads and writes on the calling thread.
    """

    def __init__(self):
        self.queue: SimpleQueue[Request] = SimpleQueue()

    def call(self, index: int, kind: str, payload=None):
        request = Request(index, kind, payload, Future())
        self.queue.put(request)
        return request.reply.result()

    def run(self, size: int, episode: Callable, simulator: Any) -> list:
        def run_one(i):
            try:
                return episode(i)
            finally:
                self.queue.put(Request(i, "done", None, Future()))

        live = set(range(size))
        pending: dict[int, Request] = {}
        failure = None
        with ThreadPoolExecutor(max_workers=size) as pool:
            results = [pool.submit(run_one, i) for i in range(size)]
            while live:
                request = self.queue.get()
                i = request.index
                if request.kind == "done":
                    live.remove(i)
                elif failure is not None:
                    request.reply.set_exception(RuntimeError("simulation failed"))
                    continue
                else:
                    pending[i] = request
                try:
                    if request.kind == "image":
                        request.reply.set_result(simulator.image(i))
                        del pending[i]
                    if pending and pending.keys() == live:
                        kinds = {r.kind for r in pending.values()}
                        if len(kinds) != 1 or not kinds <= {"step", "reset"}:
                            raise RuntimeError(f"Invalid rollout requests: {kinds}")
                        replies = getattr(simulator, kinds.pop())({i: r.payload for i, r in pending.items()})
                        if replies.keys() != pending.keys():
                            raise RuntimeError("Missing simulator reply")
                        for j, r in pending.items():
                            r.reply.set_result(replies[j])
                        pending.clear()
                except BaseException as exc:  # noqa: BLE001 - re-raised after draining all waiters
                    # Even on cancellation, unblock the pool before propagating
                    # the original error on Kit's owning thread.
                    failure = exc
                    for r in pending.values():
                        if not r.reply.done():
                            r.reply.set_exception(RuntimeError(f"simulation failed: {exc}"))
                    pending.clear()
        if failure is not None:
            raise failure
        return [r.result() for r in results]
