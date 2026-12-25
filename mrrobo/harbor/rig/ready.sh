#!/bin/sh
set -eu
python3 -I -S - <<'PY'
import os
import socket
import time
from pathlib import Path

def link(path, target):
    if path.is_symlink() and path.readlink() == target:
        return
    path.symlink_to(target)

for index in (0, 2, 4):
    node = Path(f"/dev/video{index}")
    if os.environ.get("RIG_MJPEG_DEVICES") == "1":
        link(node, Path("/cameras") / node.name)
    for kind, default in (("id", "C270"), ("path", "usb-C270")):
        name = os.environ.get(f"RIG_{kind.upper()}_{index}") or f"{default}-{index}"
        if name in (".", "..") or Path(name).name != name:
            raise ValueError("expected a camera symlink basename")
        root = Path("/dev/v4l") / f"by-{kind}"
        root.mkdir(parents=True, exist_ok=True)
        link(root / name, node)
while not {"can0", "can1"} <= {name for _, name in socket.if_nameindex()}:
    time.sleep(0.1)
PY
exec "$@"
