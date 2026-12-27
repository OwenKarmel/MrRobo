"""Make an Inspect Robots task with separate agent, simulator and verifier containers.

    python -m mrrobo.harbor.droid_tasks build/droid-agent-tasks build/droid-agent-harbor \
        [--names banana_in_bowl ...] [--rootless-podman]

The worker image must include this version of MrRobo and all required assets.
Only the simulator gets a GPU. With rootless Podman use CDI and MRROBO_GPU.
"""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path

import yaml

from mrrobo.embodiments.scene_spec import SceneSpec
from mrrobo.harbor.isolation import offline, validate, write_verifier

TASK_TOML = """\
schema_version = "1.4"

[metadata]
author_name = "mrrobo"
category = "robotics"
tags = ["isaac-lab-arena", "robolab", "droid", "llm-agent", "inspect-robots"]
"""

ISOLATED = """
[verifier]
environment_mode = "separate"
timeout_sec = 300.0
[verifier.environment]
gpus = 0

[[artifacts]]
service = "inspect"
source = "/inspect-export"

[agent]
timeout_sec = {timeout}

[environment]
build_timeout_sec = 3600.0
gpus = 0
memory_mb = 32768
cpus = 8

[environment.healthcheck]
command = "python3 -I -S /opt/preflight.py inspect-robots none"
interval_sec = 2
retries = 120
"""

DOCKERFILE = """\
FROM python:3.12-slim-bookworm
WORKDIR /workspace
COPY preflight.py /opt/preflight.py
# The only public interface is a chat completion per connection on this socket.
RUN printf '%s\\n' 'Connect to /policy/agent.sock (Unix stream). Send null on the first turn.' \\
    'Read one JSON line, an OpenAI chat request or null when done. Close.' \\
    'Reconnect with one JSON line containing your chat response (65536 bytes including newline).' > AGENTS.md
"""

WORKER = """\
FROM {image}
COPY scene.json /task/environment/scene.json
RUN mkdir -m 0700 /inspect-export
ENV MRROBO_TASK_DIR=/task ACCEPT_EULA=Y PRIVACY_CONSENT=Y OMNI_KIT_ACCEPT_EULA=YES
ENTRYPOINT []
WORKDIR /task
"""

SOLVE_SH = """\
#!/bin/sh
# Trusted operator sets MRROBO_ORACLE=1 on the service for reference runs.
set -eu
python3 -I -S - <<'PYTHON'
import socket
with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as conn:
    conn.connect("/policy/agent.sock")
    conn.sendall(b"null\\n")
    reply = conn.makefile("rb").readline()
    if not reply:
        raise RuntimeError("Inspect worker ended without a result")
    if reply != b"null\\n":
        raise RuntimeError("reference trials require MRROBO_ORACLE=1 on the host")
PYTHON
"""

TEST_SH = """\
#!/bin/sh
set -eu
python3 -I -S - <<'PYTHON'
import json
from pathlib import Path

result = json.loads(Path("/inspect-export/result.json").read_bytes())
outcome = result.get("outcome")
if result.get("status") not in ("scored", "policy_error") or not isinstance(outcome, dict):
    raise ValueError("incomplete Inspect episode")
if type(outcome.get("success")) is not bool:
    raise ValueError("invalid Inspect result")
rewards = {"reward": float(result.get("status") == "scored" and outcome.get("success") is True)}
for key in ("partial_score", "nearby", "grasp", "lift", "transport", "reach", "carry", "llm_calls", "malformed_calls"):
    if isinstance(outcome.get(key), (bool, int, float)):
        rewards[key] = float(outcome[key])
Path("/logs/verifier/reward.json").write_text(json.dumps(rewards, allow_nan=False))
print(json.dumps({"status": result.get("status"), **rewards}))
PYTHON
"""


def write_environment(task: Path, image: str, rootless_podman: bool = False, *,
                      header: str = TASK_TOML, timeout: float = 3600.0, rebot: bool = False) -> None:
    """The scene and task instruction have already been written by the caller."""
    env = task / "environment"
    (task / "task.toml").write_text(header + ISOLATED.format(timeout=timeout))
    (env / "Dockerfile").write_text(DOCKERFILE)
    shutil.copyfile(Path(__file__).with_name("preflight.py"), env / "preflight.py")
    (env / "Dockerfile.inspect").write_text(WORKER.format(image=image))
    worker = {
        **offline(),
        "build": {"context": "${CONTEXT_DIR}", "dockerfile": "Dockerfile.inspect"},
        "command": ["sh", "-ec", "isaaclab.sh -p -m mrrobo.harbor.inspect_channel serve && exec sleep infinity"],
        "environment": {
            "MRROBO_SEED": "${MRROBO_SEED:-}",
            "MRROBO_ORACLE": "${MRROBO_ORACLE:-0}",
            "MRROBO_EMBODIMENT": "rebot" if rebot else "franka",
        },
        "shm_size": "16gb",
        "volumes": ["policy:/policy"],
    }
    if rootless_podman:
        worker["devices"] = ["nvidia.com/gpu=${MRROBO_GPU:?}"]
    else:
        gpu = {"driver": "nvidia", "count": 1, "capabilities": ["gpu"]}
        worker["deploy"] = {"resources": {"reservations": {"devices": [gpu]}}}
    main = {**offline(), "depends_on": ["inspect"], "volumes": ["policy:/policy:ro"]}
    compose = {"services": {"main": main, "inspect": worker}, "volumes": {"policy": {}}}
    (env / "docker-compose.yaml").write_text(yaml.safe_dump(compose, sort_keys=False))
    solve = task / "solution/solve.sh"
    solve.write_text(SOLVE_SH)
    solve.chmod(0o755)
    write_verifier(task / "tests", TEST_SH)
    validate(task)


def harborize(src: Path, dst: Path, image: str, rootless_podman: bool = False, *, rebot: bool = False) -> Path:
    """Write the Harbor task for one agent-format task directory."""
    SceneSpec.load(src)
    if dst.resolve() == src.resolve() or dst.resolve() in src.resolve().parents:
        raise ValueError("choose an output directory separate from the source")
    if dst.exists():
        shutil.rmtree(dst)
    for part in ("environment", "tests", "solution"):
        (dst / part).mkdir(parents=True)
    shutil.copy2(src / "environment/scene.json", dst / "environment/scene.json")
    shutil.copy2(src / "instruction.md", dst / "instruction.md")
    write_environment(dst, image, rootless_podman, rebot=rebot)
    return dst


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("src", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--names", nargs="*")
    parser.add_argument("--image", default="mrrobo-worker:latest")
    parser.add_argument("--rootless-podman", action="store_true")
    parser.add_argument("--rebot", action="store_true", help="use a ReBot worker image with RS assets")
    args = parser.parse_args(argv)
    names = args.names or sorted(p.name for p in args.src.iterdir() if (p / "environment/scene.json").exists())
    for name in names:
        print(harborize(args.src / name, args.out / name, args.image, args.rootless_podman, rebot=args.rebot))


if __name__ == "__main__":
    main()
