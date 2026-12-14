"""Run every robot call on one thread: the thread that made the :class:`OwnerThread`.

Isaac Sim must start on the main thread (``SimulationApp`` installs signal handlers, which Python
allows only there) and is stepped on the thread that started it. ``robotd serve`` therefore makes
the owner on the main thread and serves it there, while the HTTP server answers requests on its
own threads; each request hands its robot call over and waits for the result.
"""

from __future__ import annotations

import queue
import threading
from collections.abc import Callable
from concurrent.futures import Future
from typing import Any, TypeVar

T = TypeVar("T")


class OwnerClosed(RuntimeError):
    """The server is shutting down; the call did not run."""


class OwnerThread:
    def __init__(self) -> None:
        self.ident = threading.get_ident()
        self._calls: queue.SimpleQueue[tuple[Future, Callable[..., Any], tuple, dict]] = queue.SimpleQueue()
        self._lock = threading.Lock()
        self._closed = False

    def on_owner(self) -> bool:
        return threading.get_ident() == self.ident

    def submit(self, fn: Callable[..., T], *args: Any, **kwargs: Any) -> Future[T]:
        """Queue ``fn`` for the owner thread; returns at once."""
        future: Future[T] = Future()
        with self._lock:
            if self._closed:
                future.set_exception(OwnerClosed("the robot server is shutting down"))
            else:
                self._calls.put((future, fn, args, kwargs))
        return future

    def call(self, fn: Callable[..., T], *args: Any, **kwargs: Any) -> T:
        """Run ``fn`` on the owner thread and return its result (directly when already there)."""
        if self.on_owner():
            return fn(*args, **kwargs)
        return self.submit(fn, *args, **kwargs).result()

    def serve(self, stop: threading.Event, poll_s: float = 0.2) -> None:
        """Run queued calls until ``stop`` is set. Only the owner thread may serve."""
        if not self.on_owner():
            raise RuntimeError("OwnerThread.serve must run on the thread that created it")
        while not stop.is_set():
            try:
                item = self._calls.get(timeout=poll_s)
            except queue.Empty:
                continue
            self._run(item)

    def close(self) -> None:
        """Refuse new calls and fail the queued ones, so no request thread waits forever."""
        with self._lock:
            self._closed = True
        while True:
            try:
                future, *_ = self._calls.get_nowait()
            except queue.Empty:
                return
            if future.set_running_or_notify_cancel():
                future.set_exception(OwnerClosed("the robot server is shutting down"))

    @staticmethod
    def _run(item: tuple[Future, Callable[..., Any], tuple, dict]) -> None:
        future, fn, args, kwargs = item
        if not future.set_running_or_notify_cancel():
            return
        try:
            result = fn(*args, **kwargs)
        except BaseException as exc:
            future.set_exception(exc)
            if not isinstance(exc, Exception):  # KeyboardInterrupt, SystemExit: stop serving too
                raise
        else:
            future.set_result(result)
