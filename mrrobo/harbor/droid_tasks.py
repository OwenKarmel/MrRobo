"""Harbor tasks for the LLM agent on native RoboLab DROID scenes.

Wraps agent-format task directories (``environment/scene.json`` + ``instruction.md``, as written by
:func:`mrrobo.tasks.droid.generate_agent`) into Harbor tasks run by
``mrrobo.harbor.agent:MrroboAgent``, or by Harbor's ``oracle`` agent, which runs the reference
solution ``solution/solve.sh``: the scripted oracle (:mod:`mrrobo.harbor.oracle_episode`). The verifier scores the episode the agent ran
(``/logs/agent/mrrobo/result.json``): ``reward`` is Arena's success, and ``partial``, ``grasp``,
``lift`` and ``transport`` come from the same outcome the training reward uses. Run::

    python -m mrrobo.harbor.droid_tasks build/droid-agent-tasks build/droid-agent-harbor \
        [--names banana_in_bowl ...] [--rootless-podman]

``--rootless-podman`` adds an ``environment/docker-compose.yaml`` for a rootless Podman host whose
GPUs are exposed through CDI (Harbor's podman environment reserves no GPUs itself, so pass
``--override-gpus 0``): the container gets ``nvidia.com/gpu=$MRROBO_GPU``, the host network (the
policy proxy is on the host's loopback), a large /dev/shm, and Isaac Sim caches shared across
trials under ``$MRROBO_ISAAC_CACHE``.
"""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path

from mrrobo.embodiments.scene_spec import SceneSpec

AGENT_TIMEOUT_S = 3600.0
"""Same per-episode limit as the training workers (``workers.episode_timeout_s``)."""

TASK_TOML = """\
schema_version = "1.4"

[metadata]
author_name = "mrrobo"
category = "robotics"
tags = ["isaac-lab-arena", "robolab", "droid", "llm-agent"]

[verifier]
timeout_sec = 300.0

[agent]
timeout_sec = {agent_timeout}

[environment]
build_timeout_sec = 3600.0
gpus = 1
memory_mb = 32768
cpus = 8
"""

DOCKERFILE = """\
# Task image: the shared mrrobo-worker image (Isaac Lab-Arena + inspect-robots + mrrobo)
# plus this task's scene definition.
FROM {image}
COPY scene.json /task/environment/scene.json
ENV MRROBO_TASK_DIR=/task ACCEPT_EULA=Y PRIVACY_CONSENT=Y OMNI_KIT_ACCEPT_EULA=YES
# Arena's entrypoint re-runs the command as a freshly created user; Harbor execs as root.
ENTRYPOINT []
WORKDIR /task
"""

PODMAN_COMPOSE = """\
# Rootless Podman with GPUs through CDI; run Harbor with --override-gpus 0 and MRROBO_GPU set.
services:
  main:
    devices:
      - nvidia.com/gpu=${MRROBO_GPU:?set MRROBO_GPU to the index of the GPU to run on}
    network_mode: host
    shm_size: 16gb
    volumes:
      - ${MRROBO_ISAAC_CACHE:?set MRROBO_ISAAC_CACHE}/kit:/isaac-sim/kit/cache
      - ${MRROBO_ISAAC_CACHE}/ov:/root/.cache/ov
      - ${MRROBO_ISAAC_CACHE}/glcache:/root/.cache/nvidia/GLCache
      - ${MRROBO_ISAAC_CACHE}/computecache:/root/.nv/ComputeCache
      - ${MRROBO_ISAAC_CACHE}/ov-data:/root/.local/share/ov/data
      - ${MRROBO_LAYOUT_CACHE:-${MRROBO_ISAAC_CACHE}/layouts}:/root/.cache/mrrobo/layouts
"""

SOLVE_SH = """\
#!/usr/bin/env bash
# Reference solution: the privileged scripted oracle through the agent's move_to action space.
# Arena's image runs Python through isaaclab.sh -p, which activates Isaac Sim's environment.
set -uo pipefail
SEED="${MRROBO_SEED:-$(python -c "import json;print(json.load(open('/task/environment/scene.json'))['seed_range'][0])")}"
PY=$(command -v isaaclab.sh >/dev/null && echo 'isaaclab.sh -p' || echo python)
$PY -m mrrobo.harbor.oracle_episode --task-dir /task --seed "$SEED" --out /logs/agent/mrrobo \\
  --log-dir /logs/agent/inspect
"""

TEST_SH = """\
#!/usr/bin/env bash
# Score the episode MrroboAgent or the oracle solution ran: Arena's success plus progress terms.
set -euo pipefail
mkdir -p /logs/verifier
python - <<'PY'
import json
from pathlib import Path

path = Path("/logs/agent/mrrobo/result.json")
result = json.loads(path.read_text()) if path.exists() else {"status": "missing"}
outcome = result.get("outcome") or {}
rewards = {"reward": float(outcome.get("success") is True)}
for key in ("partial_score", "nearby", "grasp", "lift", "transport", "reach", "carry", "llm_calls", "malformed_calls"):
    if isinstance(outcome.get(key), (bool, int, float)):
        rewards[key] = float(outcome[key])
Path("/logs/verifier/reward.json").write_text(json.dumps(rewards))
print(json.dumps({"status": result.get("status"), **rewards}))
PY
"""


def harborize(src: Path, dst: Path, image: str, rootless_podman: bool = False) -> Path:
    """Write the Harbor task for one agent-format task directory."""
    SceneSpec.load(src)  # fail early on a malformed scene
    if dst.exists():
        shutil.rmtree(dst)
    for part in ("environment", "tests", "solution"):
        (dst / part).mkdir(parents=True)
    shutil.copy2(src / "environment" / "scene.json", dst / "environment" / "scene.json")
    shutil.copy2(src / "instruction.md", dst / "instruction.md")
    (dst / "task.toml").write_text(TASK_TOML.format(agent_timeout=AGENT_TIMEOUT_S))
    (dst / "environment" / "Dockerfile").write_text(DOCKERFILE.format(image=image))
    if rootless_podman:
        (dst / "environment" / "docker-compose.yaml").write_text(PODMAN_COMPOSE)
    solve = dst / "solution" / "solve.sh"
    solve.write_text(SOLVE_SH)
    solve.chmod(0o755)
    test = dst / "tests" / "test.sh"
    test.write_text(TEST_SH)
    test.chmod(0o755)
    return dst


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("src", type=Path, help="directory of agent-format task directories")
    parser.add_argument("out", type=Path)
    parser.add_argument("--names", nargs="*", help="only these tasks (default: every task under src)")
    parser.add_argument("--image", default="mrrobo-worker:latest")
    parser.add_argument("--rootless-podman", action="store_true")
    args = parser.parse_args(argv)
    names = args.names or sorted(p.name for p in args.src.iterdir() if (p / "environment" / "scene.json").exists())
    for name in names:
        print(harborize(args.src / name, args.out / name, args.image, args.rootless_podman))


if __name__ == "__main__":
    main()
