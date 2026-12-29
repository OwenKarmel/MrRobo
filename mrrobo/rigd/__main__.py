"""Run rigd, operate it, or collect an immutable verifier snapshot."""

import argparse
import json
import math
import os
import select
import signal
import subprocess
import urllib.request
from pathlib import Path

from .client import control_path, local_request
from .geometry import LIMITS, MOTOR_LIMITS, BenchLayout, Layout
from .record import audit
from .runtime import Buses
from .scene import TASKS, valid_task_name
from .server import Server


def config(path, real, *, bench_defaults=False):
    values = json.loads(path.read_text()) if path else {}
    preset = real and path is None and bench_defaults
    if real and not preset and not (values.get("calibrated") is True and values.get("red_team_passed") is True):
        raise ValueError("hardware requires calibrated geometry and a passed red-team run")
    fields = {}
    sizes = {"bases": 2, "yaw": 2, "rest": 7}
    if not real:
        sizes.update(low=3, high=3, radii=6)
    for k, n in sizes.items():
        if preset or (not real and k not in values):
            continue
        v = values[k]
        if len(v) != n:
            raise ValueError(k)
        if k == "bases":
            if any(len(row) != 3 or not all(map(math.isfinite, row)) for row in v):
                raise ValueError(k)
            fields[k] = tuple(map(tuple, v))
        else:
            if not all(map(math.isfinite, v)):
                raise ValueError(k)
            fields[k] = tuple(v)
    layout = BenchLayout(**fields) if real else Layout(**fields)
    # Supported, unpowered J2/J3 may rest on the stop. Never send this
    # exception to the wire gate, including during operator parking.
    rest_limits = list(MOTOR_LIMITS if real else LIMITS)
    if real:
        for index in (1, 2):
            rest_limits[index] = (0., rest_limits[index][1])
    if (
        any(not lo <= p <= hi for p, (lo, hi) in zip(layout.rest, rest_limits))
        or (not real and (min(layout.radii) <= 0 or layout.violation(layout.rest, layout.rest, collisions=False)))
    ):
        raise ValueError("invalid layout or unsafe rest pose")
    return layout, values.get("cameras")


def check_physical(devices):
    for dev in devices:
        info = json.loads(subprocess.check_output(["ip", "-details", "-json", "link", "show", dev]))[0]
        if (
            "UP" not in info["flags"]
            or info["linkinfo"]["info_kind"] != "can"
            or info["linkinfo"]["info_data"]["bittiming"]["bitrate"] != 1000000
        ):
            raise ValueError(f"{dev} must be a physical CAN interface up at 1 Mbps")


def serve(a):
    # Spawned simulator and camera processes do not need operator secrets.
    token = os.environ.pop("RIG_ADMIN_TOKEN", "").encode()
    signing = os.environ.pop("RIG_HMAC_KEY", "").encode()
    if not token:
        raise ValueError("set RIG_ADMIN_TOKEN in the server environment")
    if not 0 <= a.latency_ms <= 100 or a.limit is not None and not 0 < a.limit < math.inf:
        raise ValueError("invalid latency or time limit")
    real = a.backend == "real"
    if not real and a.task is None:
        a.task = "touch"
    if not (valid_task_name(a.task) if real else a.task in TASKS):
        raise ValueError("invalid task for backend")
    if real and not (a.physical and a.inputs and a.outputs and a.operator_present):
        raise ValueError("real requires --physical, --inputs, --outputs and --operator-present")
    if not real and (a.physical or a.inputs):
        raise ValueError("physical devices require real mode")
    layout, cameras = config(a.config, real, bench_defaults=os.getenv("RIG_BENCH_PRESET") == "confirmed")
    if (a.droid_scene or a.camera_dir or a.wall_limit is not None) and a.backend != "sim":
        raise ValueError("DROID, camera export and wall limit are simulation-only")
    if a.mjpeg_devices and not a.camera_dir:
        raise ValueError("--mjpeg-devices requires --camera-dir")
    if a.wall_limit is not None and not 0 < a.wall_limit < math.inf:
        raise ValueError("invalid wall limit")
    if a.droid_scene:
        from mrrobo.embodiments.scene_spec import SceneSpec
        from mrrobo.rebot.calibration import LAYOUT

        if a.config:
            raise ValueError("DROID uses its own fixed simulation calibration")
        spec = SceneSpec.load(a.droid_scene)
        if spec.metadata.get("family") != "robolab_droid":
            raise ValueError("expected a RoboLab DROID agent scene")
        layout = LAYOUT
        a.task = spec.task_name
    virtual = listener = None
    if a.isolated_bus:
        from .bus import ADDRESS, INTERFACES, claim, receive

        if real or tuple(a.agent) != INTERFACES or (a.host, a.port) != ADDRESS:
            raise ValueError("the isolated bus requires the standard virtual interfaces")
        if a.camera_dir:
            claim(a.camera_dir)
        virtual, listener = receive()
    if a.create_vcan:
        if real:
            raise ValueError("vcan is for simulation only")
        from pyroute2 import IPRoute

        with IPRoute() as ip:
            for dev in a.agent:
                ip.link("add", ifname=dev, kind="vcan")
                ip.link("set", index=ip.link_lookup(ifname=dev)[0], state="up")
    for dev in [] if a.create_vcan or a.isolated_bus else a.agent:
        kind = json.loads(subprocess.check_output(["ip", "-details", "-json", "link", "show", dev]))[0][
            "linkinfo"
        ]["info_kind"]
        if kind != ("vxcan" if real else "vcan"):
            raise ValueError(f"unexpected agent interface {dev}: {kind}")
    check_physical(a.physical)
    if a.outputs and any(
        "v4l2 loopback" not in subprocess.check_output(["v4l2-ctl", "-d", dev, "-D"], text=True).lower()
        for dev in a.outputs
    ):
        raise ValueError("outputs must be v4l2loopback devices")
    isaac = None
    if a.backend == "sim":
        from .isaac import Simulator

        isaac = Simulator(layout, a.task, a.seed, a.urdf, cameras, droid_scene=a.droid_scene)
    server = Server(
        a.host,
        a.port,
        token,
        buses=Buses(a.agent, a.physical, virtual=virtual),
        status_listener=listener,
        root=a.log,
        task=a.task,
        seed=a.seed,
        backend=a.backend,
        startup_park=real and bool(os.getenv("RIG_CONSOLE_PID")),
        motion_limits=a.motion_limits,
        layout=layout,
        outputs=a.outputs,
        inputs=a.inputs,
        signing=signing,
        limit=a.limit,
        wall_limit=a.wall_limit,
        camera_dir=a.camera_dir,
        mjpeg_devices=a.mjpeg_devices,
        latency=a.latency_ms / 1000,
        isaac=isaac,
    )

    def stop(*_):
        server.shutdown = True

    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)
    console = os.environ.pop("RIG_CONSOLE_PID", None) if real else None
    if console is None:
        return server.run()
    # A pidfd stays bound to this process even if its PID is later reused.
    fd = os.pidfd_open(int(console))
    try:
        poll = select.poll()
        poll.register(fd, select.POLLIN)
        server.operator_alive = lambda: not poll.poll(0)
        server.run()
    finally:
        os.close(fd)


def request(action, data=None, *, url=None):
    if action == "health":
        with urllib.request.urlopen((url or "http://127.0.0.1:7400").rstrip("/") + "/" + action, timeout=35) as response:
            return response.status, response.read()
    if url is not None:
        raise ValueError("Rigd control requires a local socket")
    method = "GET" if action in ("result", "log", "safety") else "POST"
    return local_request(control_path(), method, "/" + action, data, os.environ["RIG_ADMIN_TOKEN"])


def collect(directory):
    request("end")
    status, result = request("result")
    if status != 200:
        raise RuntimeError("result not final")
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "episode.jsonl").write_bytes(request("log")[1])
    (directory / "result.json").write_bytes(result)


def main(argv=None):
    p = argparse.ArgumentParser(prog="rigd")
    sub = p.add_subparsers(dest="action", required=True)
    s = sub.add_parser("serve")
    s.add_argument("--backend", choices=["fake", "sim", "real"], default="fake")
    s.add_argument("--host", default="127.0.0.1")
    s.add_argument("--port", type=int, default=7400)
    network = s.add_mutually_exclusive_group()
    network.add_argument("--create-vcan", action="store_true")
    network.add_argument("--isolated-bus", action="store_true")
    s.add_argument("--agent", nargs=2, default=["can0", "can1"])
    s.add_argument("--physical", nargs=2, default=[])
    s.add_argument(
        "--motion-limits",
        action="store_true",
        help="Enable additional rate, gain, feed-forward caps and the command watchdog",
    )
    s.add_argument("--operator-present", action="store_true")
    s.add_argument("--inputs", nargs=3)
    s.add_argument("--outputs", nargs=3, default=[])
    s.add_argument("--log", type=Path, default=Path("runs/rigd"))
    s.add_argument("--config", type=Path)
    s.add_argument("--urdf", default="/opt/rebot/urdf/RS/urdf/ReBot_Arm_RS.urdf")
    s.add_argument("--seed", type=int, default=0)
    tasks = s.add_mutually_exclusive_group()
    tasks.add_argument("--task")
    tasks.add_argument("--droid-scene", type=Path, help="RoboLab agent task directory or scene.json")
    s.add_argument("--camera-dir", type=Path, help="export latest simulated camera JPEGs for local runs")
    s.add_argument(
        "--mjpeg-devices",
        action="store_true",
        help="stream raw MJPEG via video0, video2 and video4 FIFOs under --camera-dir",
    )
    s.add_argument("--wall-limit", type=float, help="simulation wall-clock budget in seconds")
    s.add_argument("--limit", type=float)
    s.add_argument("--latency-ms", type=float, default=0.3)
    s = sub.add_parser("audit")
    s.add_argument("result")
    s.add_argument("reward")
    for name in ("collect", "reset", "judge", "estop", "park", "hold", "cancel", "release", "end", "result", "safety", "health"):
        s = sub.add_parser(name)
        if name == "health":
            s.add_argument("--url", default="http://127.0.0.1:7400")
        if name == "reset":
            s.add_argument("--seed", type=int, required=True)
        if name == "judge":
            s.add_argument("--success", choices=("yes", "no"), required=True)
        if name == "collect":
            s.add_argument("--out", type=Path, default=Path("/rig-export"))
    a = p.parse_args(argv)
    if a.action == "serve":
        return serve(a)
    if a.action == "audit":
        report = audit(a.result, a.reward, os.getenv("RIG_HMAC_KEY", "").encode())
        print(json.dumps(report))
        return int(report["tamper"])
    if a.action == "collect":
        return collect(a.out)
    data = None if a.action in ("result", "safety", "health") else {}
    if a.action == "reset":
        data["seed"] = a.seed
    if a.action == "judge":
        data["success"] = a.success == "yes"
    print(request(a.action, data, url=getattr(a, "url", None))[1].decode())


if __name__ == "__main__":
    raise SystemExit(main())
