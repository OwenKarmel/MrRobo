"""Private Rigd client. The hardware collector image copies only this stdlib module."""

import json
import os
import socket
import time
from http.client import HTTPConnection
from pathlib import Path


def control_path():
    default = Path.home() / ".cache" / "mrrobo" / "rigd"
    return Path(os.environ.get("RIG_CONTROL_DIR", default)) / "control.sock"


class _LocalConnection(HTTPConnection):
    def __init__(self, address):
        super().__init__("localhost", timeout=35)
        self.address = address

    def connect(self):
        self.sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        self.sock.settimeout(self.timeout)
        self.sock.connect(os.fspath(self.address))


def local_request(address, method, path, data=None, token=None, *, timeout=35):
    """Connect directly to a pathname socket. Never follow redirects or use HTTP proxies."""
    headers = {} if token is None else {"Authorization": "Bearer " + token}
    body = json.dumps(data).encode() if data is not None else None
    connection = _LocalConnection(address)
    connection.timeout = timeout
    try:
        connection.request(method, path, body, headers)
        with connection.getresponse() as response:
            if response.status == 403:
                raise PermissionError("Rigd refused this request")
            if response.status not in (200, 202):
                raise RuntimeError(f"Rigd {path} returned {response.status}")
            return response.status, response.read()
    finally:
        connection.close()


def collect_hardware(address, directory):
    """Run in the isolated collector service after Harbor stops the agent."""
    local_request(address, "POST", "/end")
    for _ in range(300):
        status, result = local_request(address, "GET", "/result")
        if status == 200:
            directory.mkdir(parents=True, exist_ok=True)
            (directory / "result.json").write_bytes(result)
            return
        time.sleep(1)
    raise TimeoutError("no operator judgment")


if __name__ == "__main__":
    collect_hardware("/run/rigd/collect.sock", Path("/rig-export"))
