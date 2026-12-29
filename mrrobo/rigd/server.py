"""Own the episode, publish read-only status, and serialize private control operations."""

import itertools
import os
import queue
import secrets
import time
from concurrent.futures import Future

from .client import control_path
from .endpoints import StatusServer, serving
from .runtime import Episode
from .safety import STARTUP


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
        self.quit_deadline = None
        self.recovery_file = None
        self.operator_alive = None

    def submit(self, path, data):
        future = Future()
        self.requests.put_nowait((path != "/estop", next(self.seq), path, data, future))
        try:
            return future.result(30)
        except TimeoutError:
            future.cancel()
            raise

    def ready(self, ep, now):
        ready = (
            len(ep.cameras.ready) == 3
            and not ep.cameras.error
            and not ep.ended
            and ep.guard.phase == "running"
        )
        if ep.real:
            ready = ready and all(
                (m.enabled or now - m.mit_confirmed < 0.1)
                and now - m.last_feedback < 0.1
                for m in ep.guard.motors.values()
            )
        return ready

    def publish_status(self, ep, now):
        self.http.publish(self.ready(ep, now))

    def advance(self, ep, now):
        ep.advance(now)

    def api(self, path, data):
        ep = self.episode
        now = time.monotonic() - ep.start
        if path == "/safety":
            phase = ep.guard.phase
            if phase in STARTUP and ep.guard.recovery_started is not None:
                phase = "parking"
            return 200, {
                "phase": phase,
                "graded": bool(ep.result),
                "reward": ep.result["reward"] if ep.result else None,
                "recovered": ep.ended,
                "operator_ended": ep.operator_ended,
                "termination": ep.guard.termination,
                "events": list(ep.events),
                "task_ended": ep.ended or ep.guard.phase != "running",
            }
        if path == "/estop" and ep.real and data.get("quit") is True:
            # Only the authenticated operator listener accepts /estop.
            if self.quit_deadline is None:
                self.quit_deadline = now + 3
                if not ep.ended:
                    ep.operator_ended = ep.ending = True
                    ep.guard.operator_stop(now)
                self.shutdown = True
            return 200, {"phase": ep.guard.phase}
        if self.recovery_file and path not in ("/end", "/result"):
            return 409, {"error": "disconnected controller"}
        if self.quit_deadline is not None and path != "/log":
            return 409, {"error": "quitting"}
        if path == "/end":
            ep.end()
            return (200 if ep.ended else 202), {"ended": ep.ended}
        if path == "/result":
            return (200, ep.result) if ep.result else (202, {"pending": True})
        if path == "/log":
            return (200, ep.record.path / "episode.jsonl") if ep.ended else (409, {})
        if (
            path == "/judge"
            and ep.real
            and ep.ended
            and not ep.result
            and type(data.get("success")) is bool
        ):
            ep.publish(data["success"])
            return 200, ep.result
        if path == "/reset" and ep.result and type(data.get("seed")) is int:
            self.http.publish(False)
            self.options["seed"] = data["seed"]
            if self.options.get("isaac"):
                self.options["isaac"].reset(data["seed"])
            self.episode = Episode(**self.options)
            return 200, {"episode": self.episode.record.path.name}
        if path in ("/park", "/estop", "/hold", "/cancel", "/release") and not ep.ended:
            if path == "/cancel" and ep.guard.phase == "holding":
                return 200, {"phase": "holding"}
            if path == "/cancel" and ep.guard.phase not in ("parking", *STARTUP):
                return 409, {"error": "not parking"}
            if path == "/park":
                if not ep.guard.operator_park(now):
                    return 409, {"error": "park unavailable"}
            elif path in ("/hold", "/cancel"):
                if not ep.guard.operator_hold(now):
                    return 409, {"error": "hold unavailable"}
            elif path == "/release":
                if not ep.guard.operator_release(now):
                    return 409, {"error": "release unavailable"}
            else:
                # Explicit operator request only. This software command is not a hardware E-stop.
                ep.guard.operator_stop(now)
            ep.operator_ended = True
            ep.ending = True
            return 200, {"phase": ep.guard.phase}
        return 409, {"error": "invalid episode transition or argument"}

    def run(self):
        try:
            with serving(self.http, self, self.episode.real):
                self._run()
                if (
                    self.quit_deadline is not None
                    and self.episode.ended
                    and self.episode.guard.phase == "stopped"
                    and os.getenv("RIG_CONTROL_DIR")
                ):
                    control_path().with_name("disabled").touch(
                        mode=0o600, exist_ok=False
                    )
        finally:
            self.episode.buses.close()
            if self.recovery_file:
                self.recovery_file.unlink(missing_ok=True)
            if self.options.get("isaac"):
                self.options["isaac"].close()

    def allow_recovery(self):
        # The operator socket directory is private and never mounted in the guest.
        # After a disconnect, let the next local UI recover without persisting
        # the original admin credential. A filesystem error must not stop hold.
        if not os.getenv("RIG_CONTROL_DIR"):
            return
        path = control_path().with_name("recover")
        try:
            token = secrets.token_hex(32).encode()
            with open(path, "xb", opener=lambda p, f: os.open(p, f, 0o600)) as out:
                out.write(token)
            self.token = token
            self.recovery_file = path
        except OSError:
            self.episode.event("unable to publish console recovery")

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
                if (
                    ep.real
                    and not ep.ended
                    and self.quit_deadline is None
                    and not ep.ever_enabled
                    and not any(m.enabled for m in ep.guard.motors.values())
                ):
                    ep.finish()
                ep.end()
                if ep.ended:
                    break
            stamp = time.monotonic()
            now = stamp - ep.start
            if self.quit_deadline is not None and now >= self.quit_deadline:
                ep.event("quit without confirmed disable")
                ep.finish()
                break
            if (
                (stamp >= next_status or ep.guard.phase in STARTUP)
                and self.operator_alive
                and not self.operator_alive()
            ):
                self.operator_alive = None
                self.shutdown = True
                if not ep.ended and self.quit_deadline is None:
                    ep.operator_ended = ep.ending = True
                    if ep.guard.phase not in ("disable", "confirming", "stopped"):
                        ep.guard.trip("operator console lost", now)
                    if ep.ever_enabled or any(
                        m.enabled for m in ep.guard.motors.values()
                    ):
                        self.allow_recovery()
            self.advance(ep, now)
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
