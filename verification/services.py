"""Independent contract for the rendered service wiring, including trusted sidecars."""

import math
from pathlib import Path

from mrrobo.harbor.isolation import require

_LAUNCH = ["sh", "-c", "sleep infinity"]
_CDI = {"source": "nvidia.com/gpu=0", "target": "nvidia.com/gpu=0", "permissions": "rwm"}
_GPU = {"resources": {"reservations": {"devices": [{"driver": "nvidia", "count": 1, "capabilities": ["gpu"]}]}}}


def _rig_command(mode, argv, streams, native):
    # Parse the allowed argv language. No shell, forwarded options or
    # operator-supplied paths. Use the same fixed substitutions as render().
    sim = mode == "rig-sim"
    start = ["isaaclab.sh", "-p"] if sim else ["python"]
    start += ["-m", "mrrobo.rigd", "serve", "--isolated-bus", "--host", "127.0.0.1", "--backend", mode[4:]]
    require(argv[:len(start)] == start, "unexpected Rigd launcher or backend")
    args = argv[len(start):]
    droid = sim and args[:2] == ["--droid-scene", "/srv/scene.json"]
    if not droid:
        require(len(args) >= 2 and args[0] == "--task"
                and args[1] in {"lift", "touch", "block_in_bin", "block_on_plate"}, "unexpected Rigd task")
    require(args[2:6] == ["--log", "/episodes", "--seed", "0"], "unexpected Rigd log or seed")
    args = args[6:]
    if sim and args[:1] == ["--wall-limit"]:
        require(len(args) > 1 and 0 < float(args[1]) < math.inf, "unexpected wall limit")
        args = args[2:]
    expected = []
    if native:
        expected = ["--outputs", "/dev/rigcam0", "/dev/rigcam1", "/dev/rigcam2"]
    if streams:
        expected = ["--camera-dir", "/cameras", "--mjpeg-devices"]
    if sim and not droid:
        expected += ["--config", "/srv/layout.json"]
    require(args == expected, "unexpected Rigd argument")


def _volume(name):
    return {"type": "volume", "source": name, "target": "/" + name, "volume": {}}


def check_bus(bus: dict, context: Path) -> None:
    expected = {
        "build": {"context": str(context / "bus"), "dockerfile": "Dockerfile"},
        "cap_drop": ["ALL"], "cap_add": ["NET_ADMIN"], "security_opt": ["no-new-privileges:true"],
        "network_mode": "none", "command": ["python", "-I", "/srv/bus.py", "provide"],
        "volumes": [_volume("bus")],
    }
    require(bus.get("entrypoint") is None and {k: v for k, v in bus.items() if k != "entrypoint"} == expected,
            "unexpected bus helper")


def check_services(mode: str, context: Path, main: dict, worker: dict, judge: dict, env: dict) -> None:
    """Reject unexpected authority even if it originated in the generator itself."""
    inspect = mode == "inspect-robots"
    sim = mode == "rig-sim"
    virtual = mode in {"rig-fake", "rig-sim"}
    hardware = mode in {"rig-real", "rig-direct"}
    require(inspect or virtual or hardware, "unknown worker mode")
    for entry in (main, judge):
        require(entry.get("command") == _LAUNCH and entry.get("entrypoint") is None
                and entry.get("pull_policy") == "build", "unexpected Harbor process")
    require(main.get("network_mode") == ("service:bus" if virtual else "none"), "unexpected guest namespace")
    label = {"mrrobo.trial": env["RIG_TRIAL"]} if main.get("devices") else {}
    require(main.get("labels", {}) == label and worker.get("labels", {}) == (label if virtual else {}),
            "unexpected trial labels")
    dependencies = {"rig", "bus"} if virtual else {"inspect"} if inspect else set()
    require(set(main.get("depends_on", {})) == dependencies, "unexpected service dependencies")
    expected_build = {"context": str(context if inspect else context / "rig"),
                      "dockerfile": "Dockerfile.inspect" if inspect else "Dockerfile"}
    if hardware:
        expected_build["args"] = {"COLLECT_UID": env["MRROBO_WORKER_UID"],
                                  "COLLECT_GID": env["MRROBO_WORKER_GID"]}
    require(worker.get("build") == expected_build and worker.get("entrypoint") is None, "unexpected worker image")
    require(worker.get("cap_drop") == ["ALL"] and worker.get("security_opt") == ["no-new-privileges:true"]
            and not worker.get("cap_add"), "unexpected worker privileges")
    require(set(worker.get("depends_on", {})) == ({"bus"} if virtual else set())
            and "pull_policy" not in worker, "unexpected worker linkage")
    require(worker.get("network_mode") == "none", "unexpected worker namespace")
    native = bool(main.get("devices"))
    streams = not inspect and bool(main.get("volumes"))
    require(not native or not (streams or inspect), "unexpected video devices")
    require(not streams or sim, "unexpected camera mount")
    require(native or streams or inspect or mode == "rig-fake", "missing video devices")
    shared = "policy" if inspect else "cameras" if streams else None
    guest_volumes = [{**_volume(shared), "read_only": True}] if shared else []
    require(main.get("volumes", []) == guest_volumes, "unexpected guest volumes")
    cameras = [env[f"RIG_CAM_{name}"] for name in ("TOP", "LEFT", "RIGHT")] if native else []
    require(main.get("devices", []) == [
        {"source": path, "target": f"/dev/video{2*i}", "permissions": "rw"} for i, path in enumerate(cameras)
    ], "unexpected device mapping")
    guest_env = {f"RIG_{kind}_{i}": "" for kind in ("ID", "PATH") for i in (0, 2, 4)} if native or streams else {}
    if streams:
        guest_env["RIG_MJPEG_DEVICES"] = "1"
    require(main.get("environment", {}) == guest_env, "unexpected agent environment")

    server_volumes = []
    server_env = {}
    server_devices = []
    if inspect:
        server_volumes = [_volume("policy")]
        server_env = {"MRROBO_SEED": "", "MRROBO_ORACLE": "0",
                      "MRROBO_EMBODIMENT": worker["environment"]["MRROBO_EMBODIMENT"]}
        require(server_env["MRROBO_EMBODIMENT"] in {"franka", "rebot"}, "unexpected robot binding")
        require(worker.get("command") == [
            "sh", "-ec", "isaaclab.sh -p -m mrrobo.harbor.inspect_channel serve && exec sleep infinity"
        ], "unexpected Inspect launcher")
    elif hardware:
        server_volumes = [{"type": "bind", "source": env["RIG_COLLECT_DIR"], "target": "/run/rigd",
                           "read_only": True, "bind": {}}]
        require(worker.get("command") is None, "unexpected collector process")
    else:
        server_env = {key: env[key] for key in ("HARBOR_VERSION", "RIG_ADMIN_TOKEN", "RIG_HMAC_KEY")}
        server_volumes = [{"type": "bind", "source": env["RIG_LOG"], "target": "/episodes", "bind": {}}]
        server_volumes.append({**_volume("bus"), "read_only": True})
        if streams:
            server_volumes.append(_volume("cameras"))
        server_devices = [{"source": path, "target": f"/dev/rigcam{i}", "permissions": "rw"}
                          for i, path in enumerate(cameras)]
        _rig_command(mode, worker["command"], streams, native)
    if inspect and "deploy" in worker:
        deployment = dict(worker["deploy"])
        require(deployment.pop("placement", {}) == {} and deployment == _GPU, "unexpected GPU reservation")
    else:
        require("deploy" not in worker, "unexpected deployment resources")
        if inspect or sim:
            server_devices.append(_CDI)
    require(worker.get("devices", []) == server_devices, "unexpected worker devices")
    # Compose 2.40 spells out the existing short-syntax bind default.
    # Compose 5 omits it. Match the complete mount in either rendering.
    explicit_defaults = [
        {**mount, "bind": {"create_host_path": True}} if mount["type"] == "bind" else mount
        for mount in server_volumes
    ]
    require(worker.get("volumes", []) in (server_volumes, explicit_defaults), "unexpected worker volumes")
    require(worker.get("environment", {}) == server_env, "unexpected worker environment")
