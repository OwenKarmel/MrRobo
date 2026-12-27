"""Read-only TCP status and pathname-only control listeners for Rigd."""

import hmac
import json
import os
import queue
import stat
import threading
from contextlib import ExitStack, contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from socketserver import ThreadingUnixStreamServer

from .access import authorize, public_event
from .client import control_path
from .record import canonical


class Handler(BaseHTTPRequestHandler):
    timeout = 10

    def log_message(self, *args):
        # Never copy client-provided request lines into the operator's logs.
        pass

    def do_GET(self):
        self.handle_api("GET")

    def do_POST(self):
        self.handle_api("POST")

    def handle_api(self, method):
        server = self.server
        authenticated = server.listener == "operator" and hmac.compare_digest(
            self.headers.get("Authorization", "").encode(), b"Bearer " + server.owner.token
        )
        path = authorize((server.listener, method, self.path, authenticated))
        if path is None:
            self.send_error(403)
            return

        try:
            length = int(self.headers.get("Content-Length", 0))
            if (
                "Transfer-Encoding" in self.headers
                or len(self.headers.get_all("Content-Length", [])) > 1
                or not 0 <= length <= 4096
                or (method == "GET" and length)
            ):
                raise ValueError
            status, payload = server.reply(path, self.rfile.read(length))
        except (ValueError, UnicodeError, RecursionError):
            self.send_error(400)
            return
        except (TimeoutError, queue.Full):
            self.send_error(503)
            return
        is_log = path == "/log" and status == 200
        self.send_response(status)
        self.send_header("Content-Type", "application/x-ndjson" if is_log else "application/json")
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)


class StatusServer(ThreadingHTTPServer):
    """TCP handlers can only read a snapshot. They have no episode or command queue."""

    listener = "tcp"

    def __init__(self, address, listener=None):
        self.publish(False, "starting", ())
        super().__init__(address, Handler, bind_and_activate=listener is None)
        if listener is not None:
            self.socket.close()
            self.socket = listener
            self.server_name, self.server_port = address

    def publish(self, ready, phase, events):
        visible = [public_event(event) for event in events]
        self.responses = {
            "/health": (200 if ready else 503, canonical({"ready": ready})),
            "/safety": (200, canonical({"phase": phase, "events": visible})),
        }

    def reply(self, path, body):
        return self.responses[path]


class LocalServer(ThreadingUnixStreamServer):
    daemon_threads = True

    def reply(self, path, body):
        data = json.loads(body or b"{}")
        if not isinstance(data, dict):
            return 400, canonical({"error": "expected a JSON object"})
        status, result = self.owner.submit(path, data)
        return status, result.read_bytes() if path == "/log" and status == 200 else canonical(result)


def _bind(stack, path, listener, owner):
    directory = path.parent
    directory.mkdir(mode=0o700, parents=True, exist_ok=True)
    info = directory.lstat()
    if not stat.S_ISDIR(info.st_mode) or info.st_uid != os.geteuid() or info.st_mode & 0o077:
        raise PermissionError(f"{directory} must be a private directory owned by the Rigd user")
    # Pathname sockets only. Refuse an occupied path, even after a crash.
    server = stack.enter_context(LocalServer(os.fspath(path), Handler))
    stack.callback(path.unlink, missing_ok=True)
    path.chmod(0o600)
    server.listener = listener
    server.owner = owner
    return server


@contextmanager
def serving(http, owner, hardware=False):
    """Start all listeners together. Only the hardware sidecar gets a collector socket."""
    with ExitStack() as stack:
        stack.enter_context(http)
        servers = [http, _bind(stack, control_path(), "operator", owner)]
        if hardware and os.environ.get("RIG_COLLECT_DIR"):
            path = Path(os.environ["RIG_COLLECT_DIR"]) / "collect.sock"
            operator = control_path().parent.resolve()
            collector = path.parent.resolve()
            if operator.is_relative_to(collector) or collector.is_relative_to(operator):
                raise PermissionError("collector and operator directories must be separate")
            servers.append(_bind(stack, path, "collector", owner))
        for server in servers:
            threading.Thread(target=server.serve_forever, args=(0.05,), daemon=True).start()
            stack.callback(server.shutdown)
        yield
