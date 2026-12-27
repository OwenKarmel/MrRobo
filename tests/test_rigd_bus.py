"""Negative handoff checks with local Unix descriptors, no CAN devices."""

import socket
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

import pytest

from mrrobo.rigd import bus


@pytest.mark.parametrize(("payload", "count", "shared", "error", "reason"), [
    (b"R", 2, False, ValueError, "invalid Rigd handoff"),
    (b"R", 4, False, ValueError, "invalid Rigd handoff"),
    (b"RR", 3, False, ValueError, "invalid Rigd handoff"),
    (b"?", 3, False, ValueError, "invalid Rigd handoff"),
    (b"R", 3, False, ValueError, "expected virtual CAN"),
    (b"R", 3, True, RuntimeError, "private network namespace"),
])
def test_only_fixed_public_sockets_and_private_namespace(monkeypatch, payload, count, shared, error, reason):
    with TemporaryDirectory(dir="/tmp") as tmp:
        path = Path(tmp) / "bus.sock"
        monkeypatch.setattr(bus, "HANDOFF", path)
        actual = socket.recv_fds
        received = []

        def receive(*args):
            data = actual(*args)
            received.append(True)
            return data

        def interfaces():
            # Simulate a concurrently starting bus. A premature check sees
            # only loopback, even in the shared case.
            if received and shared:
                return [(1, "lo"), (2, "can0"), (3, "can1")]
            return [(1, "lo")]

        monkeypatch.setattr(socket, "recv_fds", receive)
        monkeypatch.setattr(socket, "if_nameindex", interfaces)
        with socket.socket(socket.AF_UNIX, socket.SOCK_SEQPACKET) as listener:
            listener.bind(str(path))
            listener.listen(1)
            listener.settimeout(5)

            def provide():
                conn, _ = listener.accept()
                with conn:
                    socket.send_fds(conn, [payload], [listener.fileno()] * count)

            with ThreadPoolExecutor(1) as thread:
                sent = thread.submit(provide)
                with pytest.raises(error, match=reason):
                    bus.receive()
                sent.result(timeout=5)
