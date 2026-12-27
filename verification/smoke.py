"""Replay three CPU Harbor trials with a local engine and no real devices."""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from uuid import uuid4

import yaml

from mrrobo.harbor.agentic_tasks import generate
from mrrobo.harbor.droid_tasks import harborize
from mrrobo.harbor.isolation import require
from verification.guest import completion

ROOT = Path(__file__).resolve().parents[1]


def _observations(role):
    guest = (ROOT / "verification/guest.py").read_text()
    return f"#!/bin/sh\nset -eu\npython3 -I -S - {role} <<'GUEST'\n{guest}\nGUEST\n"


def _cpu_task(path):
    task = harborize(ROOT / "harbor/droid/banana_in_bowl", path, "python:3.12-slim-bookworm")
    env = task / "environment"
    src = env / "src"
    shutil.copytree(ROOT / "mrrobo", src / "mrrobo", ignore=shutil.ignore_patterns("__pycache__"))
    shutil.copyfile(ROOT / "tests/inspect_smoke.py", src / "inspect_smoke.py")
    # Test-only worker image. Keep the generated guest and verifier untouched.
    dockerfile = env / "Dockerfile.inspect"
    with dockerfile.open("a") as out:
        out.write(
            "RUN pip install --no-cache-dir inspect-robots==1.0.0 inspect-robots-agent==0.30.0 pillow pyyaml\n"
            "COPY src /srv\nENV PYTHONPATH=/srv\n"
        )
    compose = env / "docker-compose.yaml"
    config = yaml.safe_load(compose.read_bytes())
    worker = config["services"]["inspect"]
    del worker["deploy"]
    worker["command"] = ["sh", "-ec", "python -m inspect_smoke && exec sleep infinity"]
    compose.write_text(yaml.safe_dump(config))
    (task / "solution/solve.sh").write_text(_observations("inspect"))


class _Proxy(BaseHTTPRequestHandler):
    def do_POST(self):
        request = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        require(self.path == "/v1/chat/completions" and request["model"] == "mrrobo", "unexpected request")
        require(self.headers["Authorization"].startswith("Bearer harbor/"), "missing trial key")
        self.send_response(200)
        self.end_headers()
        self.wfile.write(json.dumps(completion()).encode())


def run(out, engine):
    out.mkdir(parents=True, exist_ok=False)
    print(f"CPU trial outputs in {out}", flush=True)
    env = dict(os.environ, HARBOR_TELEMETRY_DISABLED="1", MRROBO_ORACLE="0", RIG_LOG=str(out / "episodes"))
    for secret in ("RIG_ADMIN_TOKEN", "RIG_HMAC_KEY", "RIG_CONTROL_DIR", "RIG_COLLECT_DIR"):
        env.pop(secret, None)
    rig = out / "rig-cpu"
    generate(rig, "rig-fake", cpu_only=True)
    script = rig / "solution/solve.sh"
    script.write_text(_observations("rig") + script.read_text())
    inspect = out / "inspect-cpu"
    _cpu_task(inspect)
    jobs = out / "jobs"

    def trial(name, command, agent="oracle", *extra):
        args = [
            *command, "-e", engine, "-a", agent, "--force-build", "--cpus", "ignore",
            "--memory", "ignore", "-o", str(jobs), "--job-name", name, *extra,
        ]
        subprocess.run(args, env=env, check=True)
        job = jobs / name
        stats = json.loads((job / "result.json").read_bytes())["stats"]
        require(stats["n_completed_trials"] == 1 and stats["n_errored_trials"] == 0, f"failed trial {job}")
        [file] = job.glob("*/verifier/reward.json")
        require(json.loads(file.read_bytes())["reward"] == 1, f"unexpected reward from {file}")
        artifacts = file.parents[1] / "artifacts"
        if agent == "oracle":
            require(json.loads((artifacts / "logs/artifacts/result.json").read_bytes())["reward"] == 0,
                    "expected an independent agent bundle")
        role = "rig" if name == "rig" else "inspect"
        require((artifacts / f"{role}-export/result.json").is_file(), "missing worker result")

    trial("rig", [str(ROOT / "scripts/rigd-trial.sh"), str(rig)])
    harbor = ["harbor", "run", "-p", str(inspect), "--ek", "auto_mounting=false", "--override-gpus", "0"]
    trial("inspect", harbor)
    with ThreadingHTTPServer(("127.0.0.1", 0), _Proxy) as server:
        threading.Thread(target=server.serve_forever, daemon=True).start()
        try:
            url = f"http://127.0.0.1:{server.server_port}/v1"
            trial("relay", harbor, "mrrobo.harbor.agent:MrroboAgent", "--ae", f"MRROBO_BASE_URL={url}")
        finally:
            server.shutdown()
    print("CPU Harbor checks passed for Rigd, the Inspect socket and the host chat adapter.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--engine", choices=("docker", "podman"), default="podman")
    parser.add_argument("--out", type=Path, default=Path("build") / ("smoke-" + uuid4().hex[:8]))
    options = parser.parse_args()
    run(options.out.absolute(), options.engine)
