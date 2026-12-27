#!/bin/sh
# Trusted operator sets MRROBO_ORACLE=1 on the service for reference runs.
set -eu
python3 -I -S - <<'PYTHON'
import socket
with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as conn:
    conn.connect("/policy/agent.sock")
    conn.sendall(b"null\n")
    reply = conn.makefile("rb").readline()
    if not reply:
        raise RuntimeError("Inspect worker ended without a result")
    if reply != b"null\n":
        raise RuntimeError("reference trials require MRROBO_ORACLE=1 on the host")
PYTHON
