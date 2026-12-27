"""Host-side scoring only for supervised direct trials. Never opens a bus."""

import os
import signal
import sys
import threading
import time
from pathlib import Path

from .endpoints import StatusServer, serving
from .record import atomic


class Judge:
    def __init__(self, root):
        self.token = os.environ["RIG_ADMIN_TOKEN"].encode()
        if not self.token:
            raise ValueError("empty token")
        self.lock = threading.Lock()
        self.root = root
        self.started = time.monotonic()
        self.ended = False
        self.result = None

    def submit(self, path, data):
        with self.lock:
            return self._handle(path, data)

    def _handle(self, path, data):
        if path == "/end":
            self.ended = True
            return 200, {"ended": True}
        if path == "/judge" and self.ended and self.result is None and type(data.get("success")) is bool:
            self.result = {
                "reward": int(data["success"]),
                "backend": "direct",
                "task": os.environ.get("RIG_TASK", "touch"),
                "episode": self.root.name,
                "seconds": time.monotonic() - self.started,
            }
            atomic(self.root / "result.json", self.result)
        if path == "/result" or self.result and path == "/judge":
            return (200, self.result) if self.result else (202, {"pending": True})
        return 409, {}


if __name__ == "__main__":
    judge = Judge(Path(sys.argv[1]))
    stopped = threading.Event()
    for sig in (signal.SIGINT, signal.SIGTERM):
        signal.signal(sig, lambda *_: stopped.set())
    http = StatusServer(("127.0.0.1", 7400))
    http.publish(True, "direct", ())
    with serving(http, judge, hardware=True):
        stopped.wait()
