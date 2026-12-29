"""Attended Inspect Compose project. Only the host relays model traffic."""

import json
import os
import socket
import subprocess
import sys
import time
from contextlib import contextmanager
from dataclasses import asdict
from pathlib import Path

import httpx

from .inspect_channel import MAX_REPLY, chat_post
from .trace import record_turn

COMPOSE = Path(__file__).resolve().parents[2] / "docker/inspect-physical.yaml"

# The public client has only the read-only policy volume and the Python stdlib.
TURN = """import socket,sys
with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as s:
    s.connect('/policy/agent.sock')
    s.sendall(sys.stdin.buffer.readline(65537))
    sys.stdout.buffer.write(s.makefile('rb').readline())
"""


def compose_command(root, *args):
    env = {
        "PATH": os.environ["PATH"],
        "HOME": str(Path.home()),
        "MRROBO_WORKER_UID": str(os.getuid()),
        "MRROBO_WORKER_GID": str(os.getgid()),
        "MRROBO_BENCH_DIR": str(root / "bench"),
    }
    return (
        [
            "docker",
            "compose",
            "--env-file",
            "/dev/null",
            "-f",
            str(COMPOSE),
            "-p",
            "mrrobo-" + root.name,
            *args,
        ],
        env,
    )


def compose(root, *args, check=False, **kwargs):
    command, env = compose_command(root, *args)
    return subprocess.run(command, env=env, check=check, **kwargs)


def turn(root, reply):
    if len(reply) >= MAX_REPLY or b"\n" in reply:
        raise ValueError("Expected one bounded model response")
    result = compose(
        root,
        "exec",
        "-T",
        "main",
        "python",
        "-c",
        TURN,
        input=reply + b"\n",
        stdout=subprocess.PIPE,
        timeout=120,
        check=True,
    )
    if not result.stdout.endswith(b"\n"):
        raise RuntimeError("Inspect worker closed without a response")
    return json.loads(result.stdout)


def relay(root):
    key = "physical/" + root.name
    url = os.getenv("MRROBO_BASE_URL", "http://127.0.0.1:8400/v1").rstrip("/")
    reply = b"null"
    steps = []
    with httpx.Client(timeout=600, trust_env=False) as client:
        while (request := turn(root, reply)) is not None:
            response = client.post(**chat_post(url, key, request))
            response.raise_for_status()
            reply = json.dumps(
                response.json(), allow_nan=False, separators=(",", ":")
            ).encode()
            record_turn(root / "operator.json", steps, reply)


@contextmanager
def stack(root, spec, layout, cancelled=None):
    bench = root / "bench"
    bench.mkdir(mode=0o700)
    (bench / "scene.json").write_text(spec.to_json())
    (bench / "layout.json").write_text(json.dumps(asdict(layout)))
    path = bench / "arm.sock"
    with socket.socket(socket.AF_UNIX, socket.SOCK_SEQPACKET) as listener:
        listener.bind(str(path))
        listener.listen(1)
        listener.setblocking(False)
        try:
            if cancelled is None:
                compose(root, "up", "-d", "--build", check=True, timeout=600)
            else:
                # Poll during image builds so a lost or cancelled console
                # cannot be followed by automatic parking.
                command, env = compose_command(root, "up", "-d", "--build")
                with subprocess.Popen(command, env=env) as build:
                    deadline = time.monotonic() + 600
                    while build.poll() is None:
                        if cancelled() or time.monotonic() > deadline:
                            build.terminate()
                            try:
                                build.wait(timeout=2)
                            except subprocess.TimeoutExpired:
                                build.kill()
                            raise RuntimeError("Inspect startup cancelled or timed out")
                        time.sleep(0.1)
                    if build.returncode:
                        raise RuntimeError("Inspect container build or startup failed")
            deadline = time.monotonic() + 30
            while compose(
                root,
                "exec",
                "-T",
                "main",
                "test",
                "-S",
                "/policy/agent.sock",
                timeout=5,
            ).returncode:
                if (cancelled and cancelled()) or time.monotonic() > deadline:
                    compose(root, "logs", "--tail", "20", timeout=5)
                    raise RuntimeError(
                        "Inspect container did not open the policy socket"
                    )
                time.sleep(0.25)
            yield listener
        finally:
            path.unlink(missing_ok=True)
            compose(
                root,
                "down",
                "--timeout",
                "1",
                "--volumes",
                "--remove-orphans",
                "--rmi",
                "local",
                check=True,
                timeout=45,
            )


if __name__ == "__main__":
    relay(Path(sys.argv[1]))
