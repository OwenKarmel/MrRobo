"""Own the episode, publish read-only status, and serialize private control operations."""

import itertools
import queue
import time
from concurrent.futures import Future

from .endpoints import StatusServer, serving
from .runtime import Episode


class Server:
    def __init__(self, host, port, token, *, status_listener=None, **options):
        if not token:
            raise ValueError("empty token")
        self.token = token
        self.options = options
        self.requests = queue.PriorityQueue(64)
        self.seq = itertools.count()
        self.http = StatusServer((host, port), status_listener)
        self.episode = Episode(**options)
        self.shutdown = False

    def submit(self, path, data):
        future = Future()
        self.requests.put_nowait((path != "/estop", next(self.seq), path, data, future))
        try:
            return future.result(30)
        except TimeoutError:
            future.cancel()
            raise

    def publish_status(self, ep, now):
        ready = (
            len(ep.cameras.ready) == 3
            and not ep.cameras.error
            and not ep.ended
            and ep.guard.phase == "running"
        )
        if ep.real:
            ready = ready and all(
                (m.enabled or now - m.mit_confirmed < 0.1) and now - m.last_feedback < 0.1
                for m in ep.guard.motors.values()
            )
        self.http.publish(ready, ep.guard.phase, ep.events)

    def api(self, path, data):
        ep = self.episode
        now = time.monotonic() - ep.start
        if path == "/end":
            ep.end()
            return (200 if ep.ended else 202), {"ended": ep.ended}
        if path == "/result":
            return (200, ep.result) if ep.result else (202, {"pending": True})
        if path == "/log":
            return (200, ep.record.path / "episode.jsonl") if ep.ended else (409, {})
        if path == "/judge" and ep.real and ep.ended and not ep.result and type(data.get("success")) is bool:
            ep.publish(data["success"])
            return 200, ep.result
        if path == "/reset" and ep.result and type(data.get("seed")) is int:
            self.http.publish(False, "starting", ())
            self.options["seed"] = data["seed"]
            if self.options.get("isaac"):
                self.options["isaac"].reset(data["seed"])
            self.episode = Episode(**self.options)
            return 200, {"episode": self.episode.record.path.name}
        if path in ("/park", "/estop") and not ep.ended:
            ep.guard.trip(path[1:], now, "estop" if path == "/estop" else "parking")
            return 200, {"phase": ep.guard.phase}
        return 409, {"error": "invalid episode transition or argument"}

    def run(self):
        try:
            with serving(self.http, self, self.episode.real):
                self._run()
        finally:
            self.episode.buses.close()
            if self.options.get("isaac"):
                self.options["isaac"].close()

    def _run(self):
        next_status = 0
        while True:
            try:
                _, _, path, data, future = self.requests.get_nowait()
            except queue.Empty:
                pass
            else:
                if future.set_running_or_notify_cancel():
                    future.set_result(self.api(path, data))
            ep = self.episode
            if self.shutdown:
                ep.end()
                if ep.ended:
                    break
            stamp = time.monotonic()
            now = stamp - ep.start
            ep.advance(now)
            if stamp >= next_status:
                self.publish_status(ep, now)
                next_status = stamp + 0.05
            delay = min(0.001, max(0, ep.pending[0][0] - now)) if ep.pending else 0.001
            for key, _ in ep.buses.poll.select(delay):
                try:
                    raw = key.fileobj.recv(72)
                except BlockingIOError:
                    continue
                except OSError:
                    if key.data[0] or not ep.real:
                        raise
                    ep.buses.poll.unregister(key.fileobj)
                    if not ep.ended:
                        ep.disconnect(key.data[1], time.monotonic() - ep.start)
                    continue
                ep.receive(*key.data, raw, time.monotonic() - ep.start)
