"""Small operator and verifier API. No HTTP motor commands or simulator state."""

import hmac
import itertools
import json
import queue
import threading
import time
from concurrent.futures import Future
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from .record import canonical
from .runtime import Episode


class Handler(BaseHTTPRequestHandler):
    timeout = 10

    def do_GET(self):
        self.handle_api("GET")

    def do_POST(self):
        self.handle_api("POST")

    def handle_api(self, method):
        try:
            if method == "POST" and self.path in ("/judge", "/reset", "/park", "/estop"):
                auth = self.headers.get("Authorization", "")
                if not hmac.compare_digest(auth.encode(), b"Bearer " + self.server.owner.token):
                    self.send_error(403)
                    return
            elif (method, self.path) not in {
                ("GET", "/safety"),
                ("GET", "/health"),
                ("GET", "/log"),
                ("GET", "/result"),
                ("POST", "/end"),
            }:
                self.send_error(404)
                return
            length = int(self.headers.get("Content-Length", 0))
            if not 0 <= length <= 4096:
                raise ValueError
            data = json.loads(self.rfile.read(length) or b"{}")
            if not isinstance(data, dict):
                raise ValueError
            status, body = self.server.owner.submit(self.path, data)
        except (ValueError, UnicodeError):
            self.send_error(400)
            return
        except (TimeoutError, queue.Full):
            self.send_error(503)
            return
        is_log = self.path == "/log" and status == 200
        payload = body.read_bytes() if is_log else canonical(body)
        self.send_response(status)
        self.send_header("Content-Type", "application/x-ndjson" if is_log else "application/json")
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)


class Server:
    def __init__(self, host, port, token, **options):
        self.token = token
        self.options = options
        self.requests = queue.PriorityQueue(64)
        self.seq = itertools.count()
        self.http = ThreadingHTTPServer((host, port), Handler)
        self.http.owner = self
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

    def api(self, path, data):
        ep = self.episode
        now = time.monotonic() - ep.start
        if path == "/health":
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
            return (200 if ready else 503), {"ready": ready}
        if path == "/safety":
            return 200, dict(phase=ep.guard.phase, events=list(ep.events))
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
        threading.Thread(target=self.http.serve_forever, daemon=True).start()
        try:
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
                now = time.monotonic() - ep.start
                ep.advance(now)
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
        finally:
            self.http.shutdown()
            self.http.server_close()
            self.episode.buses.close()
            if self.options.get("isaac"):
                self.options["isaac"].close()
