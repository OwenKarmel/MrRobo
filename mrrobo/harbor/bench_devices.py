"""Host-side bench assignments shared by diagnostics and physical launches."""

import json
import os
import tempfile
from pathlib import Path

SERIALS = ("36286F90", "EAD76F90", "82E56F90")
KEYS = ("RIG_CAN_LEFT", "RIG_CAN_RIGHT", "RIG_TOP", "RIG_LEFT", "RIG_RIGHT")
DEFAULTS = (
    "can1",
    "can0",
    *(f"/dev/v4l/by-id/usb-046d_C270_HD_WEBCAM_{s}-video-index0" for s in SERIALS),
)


def config_path():
    root = Path(os.getenv("XDG_CONFIG_HOME") or Path.home() / ".config")
    return root / "mrrobo/devices.json"


def saved():
    try:
        data = json.loads(config_path().read_text())
    except FileNotFoundError:
        return {}
    if not isinstance(data, dict) or not all(
        isinstance(data.get(k), str) and data[k] for k in KEYS
    ):
        raise ValueError("Invalid device file")
    ports = data.get("ports")
    if not isinstance(ports, dict) or any(
        not isinstance(ports.get(data[k]), str) or not ports[data[k]] for k in KEYS[:2]
    ):
        raise ValueError("Missing CAN port assignments")
    return data


def devices():
    config = saved()
    values = [
        os.getenv(key, config.get(key, default)) for key, default in zip(KEYS, DEFAULTS)
    ]
    return values[:2], values[2:]


def port(name):
    if name in ("", ".", "..") or "/" in name or name.startswith("-"):
        raise ValueError("Invalid CAN interface name")
    return Path("/sys/class/net", name, "device").resolve(strict=True).name


def validate(links, cameras):
    if (
        len(set(links)) != 2
        or len({Path(p).resolve(strict=True) for p in cameras}) != 3
    ):
        raise ValueError("Expected two distinct CAN links and three distinct cameras")


def check_ports(links):
    ports = saved().get("ports", {})
    for name in links:
        if name not in ports:
            continue
        try:
            current = port(name)
        except FileNotFoundError as exc:
            raise ValueError(f"{name} missing · reconnect and refresh with R") from exc
        if current != ports[name]:
            raise ValueError(f"{name} USB port changed · {ports[name]} → {current}")


def launch_env(mode):
    if mode == "rig-real" and not saved():
        left = os.getenv("RIG_CAN_LEFT", "rebot_l")
        right = os.getenv("RIG_CAN_RIGHT", "rebot_r")
        if left == right:
            raise ValueError("Choose two different CAN adapters")
        # Preserve the existing guarded launcher defaults until explicitly mapped.
        return {}
    links, cameras = devices()
    validate(links, cameras)
    check_ports(links)
    return dict(zip(KEYS, links + cameras, strict=True))


def store(links, cameras, ports):
    validate(links, cameras)
    if any(port(name) != ports.get(name) for name in links):
        raise ValueError("Adapters changed. Reopen the editor.")
    data = dict(zip(KEYS, links + cameras, strict=True))
    data["ports"] = {name: ports[name] for name in links}
    path = config_path()
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    with tempfile.TemporaryDirectory(dir=path.parent) as tmp:
        draft = Path(tmp) / "mapping"
        draft.write_text(json.dumps(data, indent=2) + "\n")
        draft.chmod(0o600)
        draft.replace(path)
    # A deliberate save supersedes shell overrides in this console only.
    for key in KEYS:
        os.environ.pop(key, None)
