"""Generate device-level Harbor tasks for the B601-RS."""

import argparse
import ipaddress
import math
import shutil
from pathlib import Path
from urllib.parse import urlsplit

import yaml

from mrrobo.harbor import physical_prompt
from mrrobo.harbor.hardware_collector import hardware_collector
from mrrobo.harbor.isolation import (
    camera_environment,
    offline,
    validate,
    write_verifier,
)
from mrrobo.rigd.geometry import LIMITS, Layout
from mrrobo.rigd.scene import SIM_INSTRUCTIONS, TASKS, valid_task_name

DEVICE_NOTICE = "\n\nRead /workspace/AGENTS.md for device details.\n"
HERE = Path(__file__).parent
TEMPLATES = HERE / "rig"
ASSETS = """FROM node:22-bookworm AS assets
RUN git clone https://github.com/Seeed-Projects/reBotArm_control_py /opt/rebot && git -C /opt/rebot checkout 8e185f1225c3e7f2f95a74673aec2a4875088ad0
"""
FAKE = """FROM python:3.12-slim-bookworm

"""
SIM = (
    ASSETS
    + """FROM mrrobo-worker:0.1.0
COPY --from=assets /opt/rebot/urdf/RS /opt/rebot/urdf/RS
ENV ACCEPT_EULA=Y PRIVACY_CONSENT=Y OMNI_KIT_ACCEPT_EULA=YES

"""
)
RIG = """RUN if command -v uv >/dev/null; then uv pip install --python "$(command -v python)" pillow mcap; else python -m pip install --no-cache-dir numpy pillow mcap; fi
COPY src /srv
RUN mkdir -m 0700 /rig-export
ENV PYTHONPATH=/srv
WORKDIR /srv
ENTRYPOINT []
"""
DEVICES = ["${RIG_CAM_" + name + ":?}" for name in ("TOP", "LEFT", "RIGHT")]


def _droid_files(path, src, scene, mjpeg_devices):
    # Keep task graphs, simulator code and success tests in the rig service.
    (src.parent / "scene.json").write_text(scene.to_json() + "\n")
    for directory in ("embodiments", "tasks/robolab"):
        shutil.copytree(
            HERE.parent / directory, src / directory, dirs_exist_ok=True,
            ignore=shutil.ignore_patterns("__pycache__"),
        )
    (src / "rebot").mkdir(exist_ok=True)
    for module in ("__init__", "arena", "calibration"):
        shutil.copyfile(HERE.parent / f"rebot/{module}.py", src / f"rebot/{module}.py")
    # The solution runs on the agent side with only the public device contract.
    solution = path / "solution"
    client = solution / "mrrobo"
    for package, modules in {
        "rigd": ("geometry", "protocol"),
        "rebot": ("calibration", "control", "vision", "rigd_policy"),
    }.items():
        (client / package).mkdir(parents=True, exist_ok=True)
        for module in ("__init__", *modules):
            name = f"{package}/{module}.py"
            shutil.copyfile(HERE.parent / name, client / name)
    (client / "__init__.py").touch()
    name = scene.task_name.removeprefix("droid-")
    camera_arg = " --camera-dir /cameras" if mjpeg_devices else ""
    (solution / "solve.sh").write_text(
        '#!/bin/sh\nset -eu\nexport PYTHONPATH="$(dirname "$0")"\n'
        f'exec python3 -m mrrobo.rebot.rigd_policy {name}{camera_arg}\n'
    )


def generate(path, variant, task=None, *, url=None, instruction=None, cpu_only=False,
             droid_scene=None, wall_limit=None, mjpeg_devices=False):
    direct = variant == "rig-direct"
    real = variant == "rig-real" or direct
    isaac = variant == "rig-sim"
    if real:
        from .physical_tasks import PROMPTS

        if task is None:
            task = "lift-tube"
        if instruction is None:
            instruction = PROMPTS.get(task)
    elif task is None:
        task = "touch"
    if mjpeg_devices and not isaac:
        raise ValueError("MJPEG devices are simulation-only")
    layout = Layout()
    calibration = ""
    table_z = 0
    if droid_scene is not None:
        from mrrobo.rebot.calibration import CAMERAS, LAYOUT, TABLE_Z
        from mrrobo.rebot.vision import TASKS as DROID

        if not isaac or droid_scene.task_name not in {f"droid-{name}" for name in DROID}:
            raise ValueError("expected a supported DROID task on rig-sim")
        layout = LAYOUT
        table_z = TABLE_Z
        calibration = (
            f"\nBase positions in metres are {layout.bases}, with yaw {layout.yaw} radians. "
            f"Camera (eye, centre, up) triples are {CAMERAS}. Focal length is 1400 pixels "
            "and the principal point is (640, 360)."
        )
        instruction = droid_scene.instruction
    if wall_limit is not None and (not isaac or not 0 < wall_limit < math.inf):
        raise ValueError("expected a positive finite wall limit on rig-sim")
    if cpu_only and variant != "rig-fake":
        raise ValueError("CPU-only is for rig-fake")
    if variant not in ("rig-sim", "rig-real", "rig-direct", "rig-fake") or not (valid_task_name(task) if real else task in TASKS):
        raise ValueError("unknown rig or task")
    if real and not (instruction and instruction.strip()):
        raise ValueError("provide --instruction for a custom physical task")
    # Legacy hardware URLs are validated but never placed on the agent network.
    if real and url:
        parsed = urlsplit(url or "")
        if (
            parsed.scheme != "http"
            or parsed.netloc != f"{parsed.hostname}:7400"
            or parsed.path
            or parsed.query
            or parsed.fragment
        ):
            raise ValueError("expected http://<rig IPv4>:7400")
        ipaddress.IPv4Address(parsed.hostname)
    elif url:
        raise ValueError("only hardware tasks take a URL")
    path = Path(path)
    if (path / "task.toml").exists() and f'"{variant}"' not in (path / "task.toml").read_text():
        raise ValueError("choose a separate output path for each rig variant")
    env = path / "environment"
    env.mkdir(parents=True, exist_ok=True)
    if (path / "solution/solve.sh").exists() and task != "touch":
        raise ValueError("choose a new path to avoid a stale reference solution")
    (path / "tests").mkdir(exist_ok=True)
    physical = variant == "rig-real"
    prompt = (
        physical_prompt.render(instruction)
        if physical
        else (instruction if real else instruction or TASKS[task]) + DEVICE_NOTICE
    )
    (path / "instruction.md").write_text(prompt, encoding="utf-8")
    verifier = (TEMPLATES / "verify.sh").read_text().replace("__RIG_BACKEND__", repr(variant[4:]))
    verifier = verifier.replace("__RIG_TASK__", repr(droid_scene.task_name if droid_scene else task))
    write_verifier(path / "tests", verifier)
    if task == "touch" and variant == "rig-fake":
        (path / "solution").mkdir(exist_ok=True)
        shutil.copyfile(TEMPLATES / "touch.sh", path / "solution/solve.sh")
    video = "none" if cpu_only else "streams" if mjpeg_devices else "native"
    health = f"python3 -I -S /opt/preflight.py {variant} {video}"
    if variant == "rig-real":
        # Keep preflight available until the final successful startup check.
        health += " && rm -f /opt/ready.sh && rm /opt/preflight.py"
    collect = "python -I -S /srv/collect.py" if real else "python -m mrrobo.rigd collect"
    task_label = f'rig_task = "{task}"\n' if real else ""
    if physical:
        task_label += f"prompt_version = \"{physical_prompt.VERSION}\"\n"
    (path / "task.toml").write_text(f'''schema_version = "1.4"
[metadata]
category = "robotics"
tags = ["rebot", "{variant}"]
{task_label}[agent]
timeout_sec = 3600.0
[environment]
build_timeout_sec = 3600.0
gpus = 0
[environment.healthcheck]
command = """{health}"""
retries = {180 if isaac else 120}
interval_sec = 2
[verifier]
environment_mode = "separate"
timeout_sec = 420.0
[verifier.environment]
gpus = 0
[[verifier.collect]]
service = "rig"
command = "{collect}"
timeout_sec = {390 if real else 90}

[[artifacts]]
service = "rig"
source = "/rig-export"
''')
    if physical:
        (env / "AGENTS.md").unlink(missing_ok=True)
    else:
        cameras = (
            "No cameras in this CPU smoke test."
            if cpu_only
            else (
                "C270 top, left and right on /dev/video0, /dev/video2 and /dev/video4. "
                "Use MJPEG 1280×720 at 30 fps. Camera controls are locked. "
                "The RS URDF is /opt/rebot/urdf/RS/urdf/ReBot_Arm_RS.urdf."
            )
        )
        protection = (
            "Direct supervised operation. Only scan, MIT, enable and stop pass. No watchdog, soft limits, or collision guards. Never stop an unsupported arm."
            if direct
            else f"Zeroing, ID changes, flash and mode changes are locked. Avoid disabling away from rest. Command silence does not trigger a hold by default. Keep commands within mechanical limits and avoid collisions. {SIM_INSTRUCTIONS}"
        )
        if mjpeg_devices:
            cameras = (
                "Top, left and right are raw MJPEG pipes /dev/video0, /dev/video2 and /dev/video4 "
                "(1280×720, one reader each, variable rate). Use ffmpeg -f mjpeg, not V4L2 ioctls. "
                "Snapshots: /cameras/{top,left,right}.jpg. "
                "The RS URDF is /opt/rebot/urdf/RS/urdf/ReBot_Arm_RS.urdf."
            )
        (env / "AGENTS.md").write_text(f"""# Bimanual reBot B601-RS
SocketCAN can0 drives the left arm and can1 the right at 1 Mbps.
Use extended RobStride private frames, host 0xFD, MIT mode only.
IDs 1–3 are RS06, 4–6 RS00, and 7 the RS00 gripper.
Use radians, rad/s, Nm and °C. Gripper travel from 0 to 1 opens the fingers.
Joint intervals in ID order are {LIMITS}. Nominal rest is {layout.rest}.
The table is z={table_z} with +x forward, +y left and +z up.
{protection}
{cameras}{calibration}
""")
    dockerfile = (
        "FROM python:3.12-slim-bookworm\nWORKDIR /workspace\nCOPY AGENTS.md .\n"
        if cpu_only
        else ASSETS + (TEMPLATES / "main.Dockerfile").read_text()
    )
    if not physical and not cpu_only:
        dockerfile = dockerfile.replace("COPY ready.sh", "COPY AGENTS.md .\nCOPY ready.sh")
    (env / "Dockerfile").write_text(dockerfile + "COPY preflight.py /opt/preflight.py\n")
    shutil.copyfile(HERE / "preflight.py", env / "preflight.py")
    (env / ".dockerignore").write_text("rig/\nbus/\n")
    main = offline()
    if not cpu_only:
        shutil.copyfile(TEMPLATES / "ready.sh", env / "ready.sh")
        if mjpeg_devices:
            main["volumes"] = ["cameras:/cameras:ro"]
        else:
            main["devices"] = [f"{dev}:/dev/video{2 * i}:rw" for i, dev in enumerate(DEVICES)]
        main["environment"] = camera_environment()
    if mjpeg_devices:
        main["environment"]["RIG_MJPEG_DEVICES"] = "1"
    services = {"main": main}
    if real:
        services["rig"] = hardware_collector(env / "rig")
    else:
        main.update(network_mode="service:bus", depends_on=["bus", "rig"])
        bus = env / "bus"
        bus.mkdir(exist_ok=True)
        shutil.copyfile(HERE.parent / "rigd/bus.py", bus / "bus.py")
        (bus / "Dockerfile").write_text(
            "FROM python:3.12-slim-bookworm\nRUN python -m pip install --no-cache-dir pyroute2==0.9.8\n"
            "COPY bus.py /srv/bus.py\n"
        )
        services["bus"] = {
            **offline(),
            "build": {"context": "${CONTEXT_DIR}/bus"},
            "cap_add": ["NET_ADMIN"],
            "command": ["python", "-I", "/srv/bus.py", "provide"],
            "volumes": ["bus:/bus"],
        }
        root = env / "rig"
        src = root / "src" / "mrrobo"
        src.mkdir(parents=True, exist_ok=True)
        (src / "__init__.py").touch()
        shutil.copytree(
            HERE.parent / "rigd",
            src / "rigd",
            dirs_exist_ok=True,
            ignore=shutil.ignore_patterns("__pycache__"),
        )
        (root / "Dockerfile").write_text(
            (SIM if isaac else FAKE)
            + ("" if cpu_only else "RUN apt-get update && apt-get install -y v4l-utils\n")
            + RIG
        )
        launcher = ["isaaclab.sh", "-p"] if isaac else ["python"]
        command = [
            *launcher, "-m", "mrrobo.rigd", "serve", "--isolated-bus", "--host", "127.0.0.1",
            "--backend", variant[4:],
        ]
        command.extend(["--droid-scene", "/srv/scene.json"] if droid_scene is not None else ["--task", task])
        command.extend(["--log", "/episodes", "--seed", "${RIG_SEED:-0}"])
        if wall_limit is not None:
            command.extend(["--wall-limit", str(wall_limit)])
        if mjpeg_devices:
            command.extend(["--camera-dir", "/cameras", "--mjpeg-devices"])
        elif not cpu_only:
            command.extend(["--outputs", "/dev/rigcam0", "/dev/rigcam1", "/dev/rigcam2"])
        rig = {
            "build": {"context": "${CONTEXT_DIR}/rig"},
            **offline(),
            "depends_on": ["bus"],
            "command": command,
            "volumes": ["${RIG_LOG:?}:/episodes", "bus:/bus:ro"],
            "environment": {
                "RIG_ADMIN_TOKEN": "${RIG_ADMIN_TOKEN:?}",
                "RIG_HMAC_KEY": "${RIG_HMAC_KEY:-}",
                "HARBOR_VERSION": "${HARBOR_VERSION:?}",
            },
        }
        if mjpeg_devices:
            rig["volumes"].append("cameras:/cameras")
            rig["devices"] = []
        elif not cpu_only:
            rig["devices"] = [f"{dev}:/dev/rigcam{i}:rw" for i, dev in enumerate(DEVICES)]
        if isaac:
            if droid_scene is not None:
                _droid_files(path, src, droid_scene, mjpeg_devices)
            else:
                shutil.copyfile(HERE.parent / "rigd/rebot_b601_rs_bimanual.json", root / "layout.json")
                with (root / "Dockerfile").open("a") as docker:
                    docker.write("COPY layout.json /srv/layout.json\n")
                command.extend(["--config", "/srv/layout.json"])
            rig["devices"].append("nvidia.com/gpu=${MRROBO_GPU:?}")
            rig["shm_size"] = "16gb"
        services["rig"] = rig
    if "devices" in main:
        main["labels"] = {"mrrobo.trial": "${RIG_TRIAL:?}"}
        if not real:
            services["rig"]["labels"] = {"mrrobo.trial": "${RIG_TRIAL:?}"}
    compose = {"services": services}
    if not real:
        compose["volumes"] = {"bus": {}}
        if mjpeg_devices:
            compose["volumes"]["cameras"] = {}
    (env / "docker-compose.yaml").write_text(yaml.safe_dump(compose, sort_keys=False))
    validate(path)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("variant", choices=("rig-sim", "rig-real", "rig-direct", "rig-fake"))
    p.add_argument("path", type=Path)
    p.add_argument("--task")
    p.add_argument("--url")
    p.add_argument("--instruction")
    p.add_argument("--mjpeg-devices", action="store_true")
    p.add_argument("--cpu-only", action="store_true")
    a = p.parse_args()
    generate(**vars(a))


if __name__ == "__main__":
    main()
