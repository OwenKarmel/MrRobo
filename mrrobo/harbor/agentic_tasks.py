"""Harbor tasks where any agent harness drives the robot through robotd, not inspect-robots.

Each task runs as two containers:

* ``main``: the agent's container (Claude Code, Codex, Gemini CLI, Kimi CLI, ...). A small Python
  image holding only the robot client: the ``robot`` command, ``robot_client`` for Python and the
  ``robot-mcp`` MCP server, registered in ``task.toml``. It has no simulator, no mrrobo package, no
  scene file and no reference solution, so the agent cannot read privileged state.
* ``robot``: the robot server (:mod:`mrrobo.robotd`). The simulator for ``droid``-style tasks
  (the ``mrrobo-worker`` image, on ``nvidia.com/gpu=$MRROBO_GPU``), or a CPU fake for ``fake``
  tasks. Real-robot tasks have no ``robot`` service: ``main`` talks to the rig's server at
  ``--robot-url``.

The verifier (``tests/test.sh``, run in ``main`` after the agent) ends the episode if the agent did
not, asks the robot server for the outcome and writes ``reward`` (success) plus the partial-credit
terms, the robot time used and the command count. It speaks HTTP itself, not through the client
files the agent could have edited. Run::

    python -m mrrobo.harbor.agentic_tasks droid harbor/droid harbor/droid-agentic [--names banana_in_bowl ...]
    python -m mrrobo.harbor.agentic_tasks fake harbor/fake-agentic
    python -m mrrobo.harbor.agentic_tasks real harbor/ehs-real/fold_towel --instruction "Fold the towel" \
        --robot-url http://rig.local:7311
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

ROBOT_PORT = 7311
AGENT_TIMEOUT_S = 3600.0
MIN_ROBOT_SECONDS = 180.0
"""Robot motion time a simulated episode gets at least (more if the scene's own budget is larger)."""
REPO = Path(__file__).resolve().parents[2]

TASK_TOML = """\
schema_version = "1.4"

[metadata]
author_name = "mrrobo"
category = "robotics"
tags = {tags}

[verifier]
timeout_sec = {verifier_timeout}

[agent]
timeout_sec = {agent_timeout}

[environment]
build_timeout_sec = 3600.0
# The agent's container needs no GPU; the simulator's is assigned in docker-compose.yaml.
gpus = 0
memory_mb = 8192
cpus = 4

[[environment.mcp_servers]]
name = "robot"
transport = "stdio"
command = "robot-mcp"
"""

AGENT_DOCKERFILE = """\
# The agent's container: the robot client only (no simulator, no scene, no solution). The base image
# has git, curl, python3, node and npm, which agent installers (Claude Code, Codex, Gemini CLI) use;
# ripgrep and uv (Kimi CLI) come as static downloads, so building needs no apt.
FROM node:22-bookworm
RUN set -e; \\
    curl -fsSL https://github.com/BurntSushi/ripgrep/releases/download/14.1.1/ripgrep-14.1.1-x86_64-unknown-linux-musl.tar.gz \\
      | tar -xz -C /tmp && mv /tmp/ripgrep-14.1.1-x86_64-unknown-linux-musl/rg /usr/local/bin/rg && rm -rf /tmp/ripgrep-*; \\
    curl -LsSf https://astral.sh/uv/install.sh | env UV_INSTALL_DIR=/usr/local/bin UV_NO_MODIFY_PATH=1 sh; \\
    uv pip install --system --break-system-packages --no-cache numpy
COPY robot_client.py robot_mcp.py /opt/robot/
RUN printf '#!/bin/sh\\nexec python3 /opt/robot/robot_client.py "$@"\\n' > /usr/local/bin/robot \\
 && printf '#!/bin/sh\\nexec python3 /opt/robot/robot_mcp.py "$@"\\n' > /usr/local/bin/robot-mcp \\
 && chmod +x /usr/local/bin/robot /usr/local/bin/robot-mcp
ENV PYTHONPATH=/opt/robot MRROBO_ROBOT_URL={robot_url} MRROBO_LOOK_DIR=/workspace/looks
WORKDIR /workspace
"""

SIM_DOCKERFILE = """\
# The robot server: the mrrobo-worker image (Isaac Lab-Arena + mrrobo) plus this task's scene.
FROM {image}
COPY scene.json /task/environment/scene.json
COPY serve.sh /usr/local/bin/robotd-serve
ENV ACCEPT_EULA=Y PRIVACY_CONSENT=Y OMNI_KIT_ACCEPT_EULA=YES
ENTRYPOINT []
WORKDIR /task
"""

SIM_SERVE = """\
#!/usr/bin/env bash
# Arena's image runs Python through isaaclab.sh -p, which activates Isaac Sim's environment.
set -euo pipefail
PY=$(command -v isaaclab.sh >/dev/null && echo 'isaaclab.sh -p' || echo python)
exec $PY -m mrrobo.robotd serve --backend arena --task-dir /task --seed "$MRROBO_SEED" \\
  --max-steps "$MRROBO_MAX_STEPS" --view "$MRROBO_VIEW" --port {port} --log /var/log/robotd/episode.jsonl
"""

SIM_COMPOSE = """\
# Rootless Podman with GPUs through CDI: run Harbor with --override-gpus 0 and set MRROBO_GPU.
# Episode settings come from the host environment: MRROBO_SEED, MRROBO_MAX_STEPS, MRROBO_VIEW.
services:
  main:
    environment:
      MRROBO_ROBOT_URL: http://robot:{port}
    depends_on:
      - robot
  robot:
    build:
      context: ./robot
    command: ["robotd-serve"]
    environment:
      MRROBO_SEED: ${{MRROBO_SEED:-{seed}}}
      MRROBO_MAX_STEPS: ${{MRROBO_MAX_STEPS:-{max_steps}}}
      MRROBO_VIEW: ${{MRROBO_VIEW:-nominal}}
    devices:
      - nvidia.com/gpu=${{MRROBO_GPU:?set MRROBO_GPU to the index of the GPU to run on}}
    shm_size: 16gb
    volumes:
      - ${{MRROBO_ISAAC_CACHE:?set MRROBO_ISAAC_CACHE}}/kit:/isaac-sim/kit/cache
      - ${{MRROBO_ISAAC_CACHE}}/ov:/root/.cache/ov
      - ${{MRROBO_ISAAC_CACHE}}/glcache:/root/.cache/nvidia/GLCache
      - ${{MRROBO_ISAAC_CACHE}}/computecache:/root/.nv/ComputeCache
      - ${{MRROBO_ISAAC_CACHE}}/ov-data:/root/.local/share/ov/data
      - ${{MRROBO_LAYOUT_CACHE:-${{MRROBO_ISAAC_CACHE}}/layouts}}:/root/.cache/mrrobo/layouts
"""

FAKE_DOCKERFILE = """\
# The robot server on the CPU stand-in robot (mrrobo.robotd.backends.fake): robotd's own code only.
FROM python:3.12-slim-bookworm
RUN pip install --no-cache-dir numpy
COPY src /opt/robotd
ENV PYTHONPATH=/opt/robotd
"""

FAKE_COMPOSE = """\
# CPU only. Episode settings come from the host environment: MRROBO_SEED, MRROBO_MAX_STEPS.
services:
  main:
    environment:
      MRROBO_ROBOT_URL: http://robot:{port}
    depends_on:
      - robot
  robot:
    build:
      context: ./robot
    command: ["sh", "-c", "exec python -m mrrobo.robotd serve --backend fake --fake-arms {arms} --fake-orientation {orientation} --seed \\"$$MRROBO_SEED\\" --max-steps \\"$$MRROBO_MAX_STEPS\\" --port {port} --log /tmp/episode.jsonl"]
    environment:
      MRROBO_SEED: ${{MRROBO_SEED:-0}}
      MRROBO_MAX_STEPS: ${{MRROBO_MAX_STEPS:-2700}}
"""

REAL_COMPOSE = """\
# The rig's robot server runs outside Harbor (mrrobo robotd serve --backend rebot ...); the agent's
# container reaches it over the host network. Run one trial at a time (-n 1).
services:
  main:
    network_mode: host
    environment:
      MRROBO_ROBOT_URL: ${{MRROBO_ROBOT_URL:-{robot_url}}}
"""

INSTRUCTION = """\
{instruction}

You control a robot through the `robot` command. The same commands are available in Python
(`from robot_client import Robot`) and as MCP tools named `robot_*`. The first command waits
until the robot is ready.

Start with `robot info` for the arms, workspace, coordinate frame and cameras, and `robot look`,
which saves the camera images and prints their paths. Open the images to see the scene.

Commands (each prints JSON; poses are absolute, in meters and radians):

- `robot go x=.. y=.. z=.. yaw=.. [gripper=open|close] [--speed M_PER_S]`: a smooth move to that
  pose, waiting until the arm arrives. Fields left out keep their commanded value. A pose outside
  the workspace or out of reach is refused, and nothing moves. With several arms, add `--arm NAME`,
  or move them together with `robot go left.x=.. right.x=..`.
- `robot grip open|close [--arm NAME]`
- `robot wait SECONDS`
- `robot run FILE.json`: a list of commands run in order in one call, for example
  `[{{"op": "go", "z": 0.3}}, {{"op": "grip", "value": "close"}}]`
- `robot state`, and `robot done` when you have finished

You may write your own scripts and tools on top of these. Robot motion time is limited
({budget}; `robot state` shows what is left). The episode also ends on its own once the task is
complete. Run `robot done` when you have finished.
"""

TEST_SH = """\
#!/usr/bin/env bash
# Score the episode from the robot server (a separate container the agent cannot change). Talks
# HTTP directly rather than through the client files in this container.
set -uo pipefail
mkdir -p /logs/verifier
python3 - <<'PY'
import json, os, time, urllib.error, urllib.request
from pathlib import Path

url = os.environ.get("MRROBO_ROBOT_URL", "http://robot:{port}").rstrip("/")
out = Path("/logs/verifier")

def call(method, path, body=None, timeout=600):
    data = None if body is None else json.dumps(body).encode()
    req = urllib.request.Request(url + path, data=data, method=method, headers={{"Content-Type": "application/json"}})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw, kind = resp.read(), resp.headers.get("Content-Type", "")
    except urllib.error.HTTPError as exc:
        raw, kind = exc.read(), exc.headers.get("Content-Type", "")
    return json.loads(raw) if kind == "application/json" else raw.decode()

try:
    deadline = time.monotonic() + float(os.environ.get("MRROBO_VERIFY_WAIT_S", "900"))
    while True:  # the robot may still be starting if the agent never used it
        try:
            health = call("GET", "/health", timeout=10)
            if health.get("ready") or health.get("error"):
                break
        except OSError:
            pass
        if time.monotonic() > deadline:
            raise TimeoutError("the robot server never became ready")
        time.sleep(3)
    call("POST", "/cmd", {{"op": "done"}})  # ends the episode if the agent did not
    result = call("GET", "/result")
    judge_deadline = time.monotonic() + float(os.environ.get("MRROBO_JUDGE_TIMEOUT_S", "240"))
    while result.get("status") == "awaiting_judgement" and time.monotonic() < judge_deadline:
        time.sleep(5)  # hardware: the operator records success with `mrrobo robotd judge`
        result = call("GET", "/result")
    log = call("GET", "/log")
    if isinstance(log, str):
        (out / "robot_log.jsonl").write_text(log)
except Exception as exc:
    result = {{"status": "infra_error", "error": f"{{type(exc).__name__}}: {{exc}}"}}
(out / "result.json").write_text(json.dumps(result, indent=2))
outcome = result.get("outcome") or {{}}
rewards = {{"reward": float(outcome.get("success") is True)}}
for key in ("partial_score", "closer_score", "nearby", "grasp", "lift", "transport", "reach", "carry"):
    if isinstance(outcome.get(key), (bool, int, float)):
        rewards[key] = float(outcome[key])
for key in ("robot_seconds", "commands", "refused", "wall_s"):
    if isinstance(result.get(key), (int, float)):
        rewards[key] = float(result[key])
(out / "reward.json").write_text(json.dumps(rewards))
print(json.dumps({{"status": result.get("status"), "end_reason": result.get("end_reason"), **rewards}}))
PY
"""

FAKE_SOLVE = """\
#!/usr/bin/env bash
# Reference solution for the fake touch task: read the marker from the instruction, go there, close.
set -euo pipefail
python3 - <<'PY'
import re
from robot_client import Robot

robot = Robot()
info = robot.info()
x, y, z = (float(v) for v in re.findall(r"[xyz]=(-?[0-9.]+)", info["instruction"]))
arm = next(iter(info["arms"]))
robot.run([
    {"op": "go", "arm": arm, "x": x, "y": y, "z": z + 0.1, "gripper": "open"},
    {"op": "go", "arm": arm, "z": z, "speed": 0.1},
    {"op": "grip", "arm": arm, "value": "close"},
])
print(robot.state()["episode"])
PY
"""


HOST_NETWORK_NOTE = """\
# Host network: the agent's container shares the host's network, so it can reach a model server on
# the host's loopback (e.g. vLLM at 127.0.0.1); the robot publishes its port on 127.0.0.1 only. Give
# concurrent Harbor jobs different MRROBO_ROBOT_PORT values, and run each with -n 1.
"""


def _host_network(compose: str) -> str:
    """Rewrite a two-service compose file so ``main`` uses the host network (see HOST_NETWORK_NOTE)."""
    main = f"""  main:
    environment:
      MRROBO_ROBOT_URL: http://robot:{ROBOT_PORT}
"""
    assert compose.count(main) == 1
    compose = compose.replace(main, f"""  main:
    network_mode: host
    environment:
      MRROBO_ROBOT_URL: http://127.0.0.1:${{MRROBO_ROBOT_PORT:-{ROBOT_PORT}}}
""")
    build = """    build:
      context: ./robot
"""
    assert compose.count(build) == 1
    compose = compose.replace(build, build + f"""    ports:
      - "127.0.0.1:${{MRROBO_ROBOT_PORT:-{ROBOT_PORT}}}:{ROBOT_PORT}"
""")
    return HOST_NETWORK_NOTE + compose


def _write(path: Path, text: str, executable: bool = False) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)
    if executable:
        path.chmod(0o755)


def _common(dest: Path, instruction: str, budget: str, tags: list[str], robot_url: str, verifier_timeout: float = 600.0) -> None:
    if dest.exists():
        shutil.rmtree(dest)
    _write(dest / "task.toml", TASK_TOML.format(tags=json.dumps(tags), agent_timeout=AGENT_TIMEOUT_S,
                                                verifier_timeout=verifier_timeout))
    _write(dest / "instruction.md", INSTRUCTION.format(instruction=instruction.strip(), budget=budget))
    _write(dest / "tests" / "test.sh", TEST_SH.format(port=ROBOT_PORT), executable=True)
    env = dest / "environment"
    _write(env / "Dockerfile", AGENT_DOCKERFILE.format(robot_url=robot_url))
    shutil.copy(REPO / "mrrobo/robotd/client.py", env / "robot_client.py")
    shutil.copy(REPO / "mrrobo/robotd/mcp.py", env / "robot_mcp.py")


def droid_task(src: Path, dest: Path, image: str = "localhost/mrrobo-worker:latest", host_network: bool = False) -> Path:
    """A simulated DROID task (an ``harbor/droid`` task or agent task directory) for agent harnesses."""
    scene = json.loads((src / "environment" / "scene.json").read_text())
    hz = float(scene["control_hz"])
    max_steps = max(int(scene["max_env_steps"]), round(MIN_ROBOT_SECONDS * hz))
    _common(dest, scene["instruction"], f"{max_steps / hz:.0f} s of motion by default",
            ["isaac-lab-arena", "robolab", "droid", "robotd", "agentic"], f"http://robot:{ROBOT_PORT}")
    robot = dest / "environment" / "robot"
    _write(robot / "Dockerfile", SIM_DOCKERFILE.format(image=image))
    _write(robot / "serve.sh", SIM_SERVE.format(port=ROBOT_PORT), executable=True)
    shutil.copy(src / "environment" / "scene.json", robot / "scene.json")
    compose = SIM_COMPOSE.format(port=ROBOT_PORT, seed=int(scene["seed_range"][0]), max_steps=max_steps)
    _write(dest / "environment" / "docker-compose.yaml", _host_network(compose) if host_network else compose)
    return dest


def fake_task(dest: Path, arms: str = "single", orientation: str = "yaw", host_network: bool = False) -> Path:
    """The CPU stand-in's touch task, with a reference solution: checks a harness without a GPU."""
    _common(dest, "Follow the task the robot reports in `robot info` (field \"instruction\").",
            "180 s of motion by default", ["robotd", "fake", "agentic"], f"http://robot:{ROBOT_PORT}", verifier_timeout=120.0)
    robot = dest / "environment" / "robot"
    _write(robot / "Dockerfile", FAKE_DOCKERFILE)
    src = robot / "src" / "mrrobo"
    _write(src / "__init__.py", "")
    shutil.copytree(REPO / "mrrobo/robotd", src / "robotd", ignore=shutil.ignore_patterns("__pycache__"))
    compose = FAKE_COMPOSE.format(port=ROBOT_PORT, arms=arms, orientation=orientation)
    _write(dest / "environment" / "docker-compose.yaml", _host_network(compose) if host_network else compose)
    _write(dest / "solution" / "solve.sh", FAKE_SOLVE, executable=True)
    return dest


def real_task(dest: Path, instruction: str, robot_url: str) -> Path:
    """A task on a real rig whose robot server runs outside Harbor; success is judged by the operator."""
    _common(dest, instruction, "set by the rig's server", ["robotd", "real", "rebot", "agentic"], robot_url,
            verifier_timeout=900.0)
    _write(dest / "environment" / "docker-compose.yaml", REAL_COMPOSE.format(robot_url=robot_url))
    return dest


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="kind", required=True)
    p = sub.add_parser("droid")
    p.add_argument("src", type=Path, help="directory of DROID tasks (each with environment/scene.json)")
    p.add_argument("dest", type=Path)
    p.add_argument("--names", nargs="*")
    p.add_argument("--image", default="localhost/mrrobo-worker:latest")
    p.add_argument("--host-network", action="store_true", help="agent container on the host network (local model servers)")
    p = sub.add_parser("fake")
    p.add_argument("dest", type=Path)
    p.add_argument("--arms", choices=("single", "bimanual"), default="single")
    p.add_argument("--orientation", choices=("yaw", "rpy"), default="yaw")
    p.add_argument("--host-network", action="store_true", help="agent container on the host network (local model servers)")
    p = sub.add_parser("real")
    p.add_argument("dest", type=Path)
    p.add_argument("--instruction", required=True)
    p.add_argument("--robot-url", required=True)
    args = parser.parse_args(argv)
    if args.kind == "droid":
        tasks = sorted(d for d in args.src.iterdir() if (d / "environment" / "scene.json").exists())
        if args.names:
            tasks = [d for d in tasks if d.name in set(args.names)]
        for src in tasks:
            print(droid_task(src, args.dest / src.name, args.image, args.host_network))
    elif args.kind == "fake":
        print(fake_task(args.dest / ("touch" if args.arms == "single" else "touch_bimanual"), args.arms, args.orientation,
                        args.host_network))
    else:
        print(real_task(args.dest, args.instruction, args.robot_url))


if __name__ == "__main__":
    main()
