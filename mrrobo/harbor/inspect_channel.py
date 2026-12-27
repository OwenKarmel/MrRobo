"""One Inspect Robots episode. Only chat messages cross the agent socket.

The worker owns the socket, task, launch settings, credentials and private export.
The agent connects once per turn. The first line must be null. Every subsequent
line is a chat-completions response. Each connection returns a single request
body, or null after the episode closes. No HTTP headers cross this channel.
"""

from __future__ import annotations

import base64
import json
import os
import socket
import sys
from contextlib import contextmanager
from pathlib import Path

import httpx

SOCKET = Path("/policy/agent.sock")
SETTINGS = Path("/tmp/inspect-settings.json")  # private to the trusted service
EXPORT = Path("/inspect-export")
MAX_REPLY = 65536  # Includes the final line feed.
FRAME = "MRROBO_CHAT "


def episode_key(label, project):
    """Pin proxy history to the canonical, slash-free Compose project name."""
    return "harbor/" + label + "/" + project


def chat_post(base_url, key, body):
    """Host-side request parameters. Treat the entire chat payload as opaque."""
    return {
        "url": base_url + "/chat/completions",
        "headers": {"Authorization": "Bearer " + key},
        "json": body,
        "follow_redirects": False,
    }


def _read_reply(conn: socket.socket) -> bytes:
    with conn.makefile("rb") as stream:
        line = stream.readline(MAX_REPLY + 1)
    if len(line) > MAX_REPLY or not line.endswith(b"\n"):
        raise ValueError("expected one bounded chat reply")
    return line


class AgentChannel(httpx.BaseTransport):
    """Synchronous rendezvous for the pinned Inspect Robots chat client."""

    def __init__(self, listener: socket.socket):
        self.listener = listener
        self.conn: socket.socket | None = None

    def receive(self) -> bytes:
        self.conn, _ = self.listener.accept()
        self.conn.settimeout(30)
        return _read_reply(self.conn)

    def send(self, value: bytes) -> None:
        if self.conn is None:
            raise RuntimeError("no pending agent turn")
        with self.conn:
            self.conn.sendall(value + b"\n")
        self.conn = None

    def handle_request(self, request: httpx.Request) -> httpx.Response:
        if request.method != "POST" or request.url != httpx.URL("http://policy/v1/chat/completions"):
            raise ValueError("unexpected model request")
        self.send(request.content)
        return httpx.Response(200, content=self.receive())


@contextmanager
def session(path: Path):
    # Keep a marker even after a normal shutdown. A stale volume must not
    # become the public channel for a different episode.
    if any(path.parent.iterdir()):
        raise ValueError("expected an empty policy volume")
    (path.parent / ".claimed").touch(exist_ok=False)
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as listener:
        listener.bind(str(path))  # fail on stale sockets
        try:
            listener.listen(1)
            channel = AgentChannel(listener)
            try:
                if channel.receive() != b"null\n":
                    raise ValueError("expected start of episode")
                yield channel
                channel.send(b"null")
            finally:
                if channel.conn is not None:
                    channel.conn.close()
        finally:
            path.unlink(missing_ok=True)


def turn(reply: bytes, path: Path = SOCKET) -> bytes:
    """Send a single-line reply, wait for the next public observation."""
    if len(reply) >= MAX_REPLY or b"\n" in reply:
        raise ValueError("expected one bounded chat reply")
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as conn:
        conn.connect(str(path))
        conn.sendall(reply + b"\n")
        with conn.makefile("rb") as stream:
            result = stream.readline()
    if not result.endswith(b"\n"):
        raise RuntimeError("worker closed without a response")
    return result


def serve() -> None:
    from mrrobo.embodiments.scene_spec import SceneSpec
    from mrrobo.train.worker import run_episode

    with session(SOCKET) as channel:
        task = Path("/task")
        spec = SceneSpec.load(task)
        settings = json.loads(SETTINGS.read_text()) if SETTINGS.exists() else {}
        seed = int(settings.get("seed") or os.getenv("MRROBO_SEED") or spec.seed_range[0])
        # Some base images have a mode 0555 root. The build creates the
        # directory so the runtime needs no permission override capability.
        EXPORT.mkdir(mode=0o700, exist_ok=True)
        if EXPORT.is_symlink() or any(EXPORT.iterdir()):
            raise ValueError("Inspect requires a fresh export directory")
        binding = os.environ.get("MRROBO_EMBODIMENT", "franka")
        oracle = os.environ.get("MRROBO_ORACLE", "0")
        if binding not in {"franka", "rebot"} or oracle not in {"0", "1"}:
            raise ValueError("invalid Inspect worker mode")
        if oracle == "1":
            # Only the trusted launcher can select a privileged oracle. It never
            # sends a prompt, observation or result to the policy socket.
            from mrrobo.harbor.oracle_episode import main

            args = ["--seed", str(seed), "--out", str(EXPORT), "--log-dir", str(EXPORT / "inspect")]
            # Shutting down Isaac can exit the process. Finish the socket
            # exchange first, then exit the one-shot worker below.
            main(args + (["--rebot"] if binding == "rebot" else []), close=False)
            return
        if binding == "rebot":
            from mrrobo.rebot.inspect import InspectReBot as Embodiment
        else:
            from mrrobo.embodiments.embodiment import ArenaEmbodiment as Embodiment

        job = {
            "task_dir": str(task),
            "seed": seed,
            "episode_key": "trial",
            "agent": settings.get("agent", {}),
        }
        result = run_episode(
            Embodiment(spec, device="cuda:0"), job, "http://policy", EXPORT / "inspect", transport=channel
        )
        result["seed"] = seed
        tmp = EXPORT / "result.tmp"
        tmp.write_text(json.dumps(result, default=str))
        tmp.replace(EXPORT / "result.json")


if __name__ == "__main__":
    if sys.argv[1:] == ["turn"]:
        # Only the trusted Harbor adapter runs this client inside the service.
        # Untrusted clients have access to the socket, never this environment.
        if "MRROBO_SETTINGS" in os.environ:
            with SETTINGS.open("x") as out:
                out.write(os.environ["MRROBO_SETTINGS"])
        reply = base64.b64decode(os.environ["MRROBO_REPLY"], validate=True)
        sys.stdout.buffer.write(FRAME.encode() + turn(reply))
    elif sys.argv[1:] == ["serve"]:
        serve()
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(0)  # Isaac Sim can hang in interpreter shutdown
    else:
        raise SystemExit("expected serve or turn")
