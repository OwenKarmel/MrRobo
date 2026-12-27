"""One-shot handoff of the three public sockets to an offline Rigd.

The bus helper shares its network namespace with the guest. Only the helper
and Rigd mount the handoff volume. Neither the simulator nor any of its
extensions creates sockets in the guest namespace.
"""

import os
import socket
import sys
import time
from contextlib import ExitStack
from pathlib import Path

INTERFACES = ("can0", "can1")
ADDRESS = ("127.0.0.1", 7400)
HANDOFF = Path("/bus/rig.sock")


def claim(directory):
    """Reserve a freshly mounted volume, including across service restarts."""
    if any(directory.iterdir()):
        raise ValueError("expected an empty Rigd volume")
    (directory / ".claimed").touch(exist_ok=False)


def provide():
    from pyroute2 import IPRoute

    if {name for _, name in socket.if_nameindex()} != {"lo"}:
        raise RuntimeError("the bus requires an empty network namespace")
    # Never reuse an earlier trial's volume, even after the handoff.
    claim(HANDOFF.parent)
    with IPRoute() as ip:
        for dev in INTERFACES:
            ip.link("add", ifname=dev, kind="vcan")
            ip.link("set", index=ip.link_lookup(ifname=dev)[0], state="up")
    with ExitStack() as stack:
        channels = []
        for dev in INTERFACES:
            channel = stack.enter_context(socket.socket(socket.PF_CAN, socket.SOCK_RAW, socket.CAN_RAW))
            channel.bind((dev,))
            channels.append(channel)
        status = stack.enter_context(socket.create_server(ADDRESS))
        listener = stack.enter_context(socket.socket(socket.AF_UNIX, socket.SOCK_SEQPACKET))
        listener.bind(str(HANDOFF))
        HANDOFF.chmod(0o600)
        listener.listen(1)
        listener.settimeout(900)
        conn, _ = listener.accept()
        with conn:
            socket.send_fds(conn, [b"R"], [s.fileno() for s in (*channels, status)])
        HANDOFF.unlink()


def receive():
    """Acquire pre-bound sockets. Never bind new endpoints on the private network."""
    with socket.socket(socket.AF_UNIX, socket.SOCK_SEQPACKET) as conn:
        deadline = time.monotonic() + 60
        conn.settimeout(10)
        while True:
            try:
                conn.connect(str(HANDOFF))
                break
            except (FileNotFoundError, ConnectionRefusedError):
                if time.monotonic() >= deadline:
                    raise
                time.sleep(0.1)
        data, fds, flags, _ = socket.recv_fds(conn, 1, 3, socket.MSG_CMSG_CLOEXEC)
    with ExitStack() as stack:
        sockets = [stack.enter_context(socket.socket(fileno=fd)) for fd in fds]
        for sock in sockets:
            sock.set_inheritable(False)
        # The provider has now created both interfaces. Checking earlier
        # could miss a shared namespace during simultaneous startup.
        if {name for _, name in socket.if_nameindex()} != {"lo"}:
            raise RuntimeError("the simulator requires a private network namespace")
        if data != b"R" or flags & (socket.MSG_TRUNC | socket.MSG_CTRUNC) or len(sockets) != 3:
            raise ValueError("invalid Rigd handoff")
        left, right, status = sockets
        for channel in (left, right):
            # Linux may report SO_PROTOCOL=0 for a received CAN_RAW fd.
            # Check the socket family/type and a raw CAN option directly.
            if (channel.family != socket.PF_CAN or channel.type != socket.SOCK_RAW
                    or channel.getsockopt(socket.SOL_CAN_RAW, socket.CAN_RAW_RECV_OWN_MSGS) != 0):
                raise ValueError("expected virtual CAN")
        if (status.family != socket.AF_INET or status.getsockname() != ADDRESS
                or not status.getsockopt(socket.SOL_SOCKET, socket.SO_ACCEPTCONN)):
            raise ValueError("expected an isolated status listener")
        stack.pop_all()
        return (left, right), status


if __name__ == "__main__":
    if sys.argv[1:] != ["provide"]:
        raise SystemExit("expected provide")
    provide()
    # Keep the namespace alive. Only Harbor's pre-agent guest preflight
    # polls readiness, so no privileged helper needs to process public HTTP.
    os.execlp("sleep", "sleep", "infinity")
