"""Harbor readiness check in the clean guest image, before policy installation."""

import http.client
import os
import socket
import sys
from pathlib import Path


def require(ok, message):
    if not ok:
        raise RuntimeError(message)


def check(mode, video):
    inspect = mode == "inspect-robots"
    require(mode in ("inspect-robots", "rig-sim", "rig-fake", "rig-real", "rig-direct"), "unknown trial mode")
    require(video in ("none", "native", "streams"), "unknown camera mode")
    expected = {"lo"} if inspect else {"lo", "can0", "can1"}
    require({s for _, s in socket.if_nameindex()} == expected, "unexpected trial interfaces")
    fields = dict(line.split(":", 1) for line in Path("/proc/self/status").read_text().splitlines())
    caps = ("CapInh", "CapPrm", "CapEff", "CapBnd", "CapAmb")
    require(all(int(fields[k], 16) == 0 for k in caps), "unexpected capabilities")
    require(int(fields["NoNewPrivs"]) == 1, "no-new-privileges required")
    private = ("RIG_ADMIN_TOKEN", "RIG_HMAC_KEY", "RIG_CONTROL_DIR", "RIG_COLLECT_DIR",
               "MRROBO_EPISODE_KEY", "MRROBO_SETTINGS", "MRROBO_ORACLE")
    require(not set(private).intersection(os.environ), "private worker variables present")
    for path in ("/inspect-export", "/rig-export", "/episodes", "/run/rigd", "/bus",
                 "/var/run/docker.sock", "/run/podman/podman.sock", "/task/environment"):
        require(not Path(path).exists(), "private worker or host path present")
    require(not list(Path("/dev").glob("nvidia*")), "GPU device in agent")
    if inspect:
        require(Path("/policy/.claimed").is_file(), "uninitialized policy volume")
        require(Path("/policy/agent.sock").is_socket(), "waiting for policy socket")
        require(os.statvfs("/policy").f_flag & os.ST_RDONLY, "writable policy directory")
    if video == "streams":
        require(Path("/cameras/.claimed").is_file(), "uninitialized camera volume")
        require(os.statvfs("/cameras").f_flag & os.ST_RDONLY, "writable camera directory")
        require(all(Path(f"/cameras/video{i}").is_fifo() for i in (0, 2, 4)), "waiting for camera pipes")
        require(all(Path(f"/dev/video{i}").resolve(strict=True) == Path(f"/cameras/video{i}")
                    for i in (0, 2, 4)), "unexpected MJPEG links")
    if video == "native":
        nodes = [Path(f"/dev/video{i}") for i in (0, 2, 4)]
        require(all(p.is_char_device() and os.major(p.stat().st_rdev) == 81 for p in nodes), "missing video device")
        require(len({p.stat().st_rdev for p in nodes}) == 3, "duplicate video device")
    if mode in ("rig-fake", "rig-sim"):
        client = http.client.HTTPConnection("127.0.0.1", 7400, timeout=3)
        try:
            client.request("GET", "/health")
            require(client.getresponse().status == 200, "waiting for Rigd")
        finally:
            client.close()


if __name__ == "__main__":
    check(*sys.argv[1:])
