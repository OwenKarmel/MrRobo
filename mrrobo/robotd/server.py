"""HTTP front end of a :class:`~mrrobo.robotd.session.Session` (stdlib only).

Agent endpoints::

    GET  /health                     {"ready": bool, "error": ...}
    GET  /info                       arms, workspace, cameras, control rate, frame
    GET  /state                      measured and commanded pose of every arm
    GET  /look?camera=a&camera=b     {"images": {name: base64 PNG}} (all cameras by default)
    POST /cmd                        one command, e.g. {"op": "go", "arm": "left", "x": 0.4}

Verifier and operator endpoints::

    GET  /result                     outcome once the episode is over ({"status": "running"} before)
    GET  /log                        the episode's JSONL log, once it is over
    POST /admin/reset {"seed": N}    start a new episode (hardware: after resetting the scene)
    POST /admin/judge {"success": true, "notes": ""}   the operator's verdict (hardware)

Admin endpoints need ``Authorization: Bearer <token>`` and are off unless the server was given a
token. Keep the token out of the agent's environment.

Requests are answered on the server's threads. When the session has an owner thread (``robotd
serve`` makes the main thread the owner), resets and commands run there instead; see
:mod:`mrrobo.robotd.owner`.
"""

from __future__ import annotations

import base64
import hmac
import json
import logging
import threading
from concurrent.futures import Future
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any
from urllib.parse import parse_qs, urlparse

from mrrobo.robotd.session import CommandError, Session

logger = logging.getLogger("mrrobo.robotd")
MAX_BODY = 1 << 20


class RobotServer(ThreadingHTTPServer):
    daemon_threads = True

    def __init__(self, session: Session, host: str = "0.0.0.0", port: int = 7311, admin_token: str | None = None) -> None:
        self.session = session
        self.admin_token = admin_token or None
        super().__init__((host, port), _Handler)

    def start_episode(self) -> Future[None]:
        """Reset the robot without waiting; /health reports ready when it is done.

        On the session's owner thread if it has one (queued, runs when the owner serves), else on a
        thread of its own. The future completes when the reset has finished, failed or not.
        """
        owner = self.session.owner
        if owner is not None:
            return owner.submit(self._start)
        future: Future[None] = Future()
        threading.Thread(target=lambda: future.set_result(self._start()), name="robotd-reset", daemon=True).start()
        return future

    def _start(self) -> None:
        try:
            self.session.start()
        except Exception:
            pass  # recorded in session.start_error, reported by /health and every command


class _Handler(BaseHTTPRequestHandler):
    server: RobotServer
    protocol_version = "HTTP/1.1"

    def log_message(self, fmt: str, *args: Any) -> None:
        logger.debug("%s " + fmt, self.address_string(), *args)

    # ------------------------------------------------------------------ plumbing

    def _send(self, code: int, body: Any, content_type: str = "application/json") -> None:
        data = body if isinstance(body, bytes) else json.dumps(body, default=str).encode()
        self.send_response(code)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def _body(self) -> Any:
        length = int(self.headers.get("Content-Length") or 0)
        if length > MAX_BODY:
            raise CommandError("request body too large")
        raw = self.rfile.read(length) if length else b"{}"
        try:
            return json.loads(raw or b"{}")
        except json.JSONDecodeError as exc:
            raise CommandError(f"body is not JSON: {exc}") from None

    def _admin(self) -> bool:
        token = self.server.admin_token
        given = (self.headers.get("Authorization") or "").removeprefix("Bearer ").strip()
        if token is None or not hmac.compare_digest(given.encode(), token.encode()):
            self._send(403, {"ok": False, "error": "admin endpoints need the operator's token"})
            return False
        return True

    # ------------------------------------------------------------------ routes

    def do_GET(self) -> None:  # noqa: N802
        session = self.server.session
        url = urlparse(self.path)
        try:
            if url.path == "/health":
                self._send(200, {"ready": session.ready.is_set() and not session.start_error, "error": session.start_error})
            elif url.path == "/info":
                self._send(200, session.handle({"op": "info"}))
            elif url.path == "/state":
                self._send(200, session.handle({"op": "state"}))
            elif url.path == "/look":
                cameras = parse_qs(url.query).get("camera")
                images = session.look(cameras)
                self._send(200, {"ok": True, "images": {k: base64.b64encode(v).decode() for k, v in images.items()}})
            elif url.path == "/result":
                self._send(200, session.result())
            elif url.path == "/log":
                if not session.over:
                    self._send(409, {"ok": False, "error": "the log is served once the episode is over"})
                elif session.log_path is None or not session.log_path.exists():
                    self._send(404, {"ok": False, "error": "no log"})
                else:
                    self._send(200, session.log_path.read_bytes(), "application/jsonl")
            else:
                self._send(404, {"ok": False, "error": f"no route {url.path}"})
        except CommandError as exc:
            self._send(400, {"ok": False, "error": str(exc)})
        except Exception as exc:  # keep serving; the agent sees the error
            logger.exception("GET %s failed", url.path)
            self._send(500, {"ok": False, "error": f"{type(exc).__name__}: {exc}"})

    def do_POST(self) -> None:  # noqa: N802
        session = self.server.session
        path = urlparse(self.path).path
        try:
            body = self._body()
            if path == "/cmd":
                if not isinstance(body, dict):
                    raise CommandError("the command must be a JSON object")
                self._send(200, session.handle(body))
            elif path == "/admin/reset":
                if self._admin():
                    session.seed = int(body.get("seed", session.seed))
                    session.ready.clear()
                    session.start_error = None
                    self.server.start_episode().result()
                    self._send(200, {"ok": session.start_error is None, "error": session.start_error, "seed": session.seed})
            elif path == "/admin/judge":
                if self._admin():
                    if not isinstance(body.get("success"), bool):
                        raise CommandError("judge needs 'success': true or false")
                    session.judge(body["success"], str(body.get("notes", "")))
                    self._send(200, {"ok": True})
            else:
                self._send(404, {"ok": False, "error": f"no route {path}"})
        except CommandError as exc:
            self._send(400, {"ok": False, "error": str(exc)})
        except Exception as exc:
            logger.exception("POST %s failed", path)
            self._send(500, {"ok": False, "error": f"{type(exc).__name__}: {exc}"})
