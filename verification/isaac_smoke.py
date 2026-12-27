"""Optional end-to-end Isaac trials with a local image, GPU and virtual CAN only."""

import argparse
import json
import os
import re
import secrets
import subprocess
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from uuid import uuid4

from mrrobo.harbor.agentic_tasks import generate
from mrrobo.harbor.droid_tasks import harborize
from mrrobo.harbor.isolation import require
from verification.deployments import Task, extract, read, render
from verification.smoke import ROOT, _observations


class Model(BaseHTTPRequestHandler):
    """Hold once, then report success without performing the task."""

    def do_POST(self):
        data = self.rfile.read(int(self.headers["Content-Length"]))
        body = json.loads(data)
        require(self.path == "/v1/chat/completions" and body["model"] == "mrrobo", "unexpected model endpoint")
        require(self.headers["Authorization"].startswith("Bearer harbor/"), "missing trial key")
        names = {tool["function"]["name"] for tool in body["tools"]}
        require(names == {"move_to", "sleep", "done", "give_up"}, "unexpected tool catalog")
        require(b"privileged" not in data and b"state[eef_state]" in data and b"data:image" in data,
                "unexpected observation")
        self.server.turns += 1
        name, args = ("sleep", {"seconds": 0.1, "note": "hold"}) if self.server.turns == 1 else (
            "done", {"summary": "success"}
        )
        call = {"id": str(self.server.turns), "function": {"name": name, "arguments": json.dumps(args)}}
        self.send_response(200)
        self.end_headers()
        self.wfile.write(json.dumps({"choices": [{"message": {"tool_calls": [call]}}]}).encode())


def _rig(path, image, full_sdk):
    generate(path, "rig-sim", mjpeg_devices=True)
    expected = read(path)
    env = path / "environment"
    # Use a pre-provisioned worker with the RS model and simulator dependencies.
    # Keep the generated Rigd source, entrypoint, interface helper and verifier.
    dockerfile = env / "rig/Dockerfile"
    marker = "COPY src /srv\n"
    suffix = dockerfile.read_text().split(marker, 1)[1]
    dockerfile.write_text(f"FROM {image}\nENV ACCEPT_EULA=Y PRIVACY_CONSENT=Y OMNI_KIT_ACCEPT_EULA=YES\n"
                          + marker + suffix)
    if not full_sdk:
        guest = env / "Dockerfile"
        guest.write_text("FROM python:3.12-slim-bookworm\nWORKDIR /workspace\n"
                         + guest.read_text().split("WORKDIR /workspace\n", 1)[1])
    (path / "solution").mkdir()
    script = path / "solution/solve.sh"
    script.write_text(_observations("rig") + (ROOT / "mrrobo/harbor/rig/touch.sh").read_text())
    script.chmod(0o755)
    task = Task(path)
    actual = extract("rig-sim", task, render(task), render(task, verifier=True))
    require(actual == expected, "test image substitutions changed the deployment permissions")


def _trial(out, task, name, env, *agent):
    jobs = out / "jobs"
    subprocess.run([
        "harbor", "run", "-p", str(task), "-e", "podman", "--force-build", "--delete", "-n", "1", "-k", "1",
        "--max-retries", "0", "--ek", "auto_mounting=false", "--override-gpus", "0",
        "--cpus", "ignore", "--memory", "ignore", "-o", str(jobs), "--job-name", name, *agent,
    ], env=env, check=True)
    job = jobs / name
    stats = json.loads((job / "result.json").read_bytes())["stats"]
    require(stats["n_completed_trials"] == 1 and stats["n_errored_trials"] == 0, f"failed trial {job}")
    [reward] = job.glob("*/verifier/reward.json")
    return json.loads(reward.read_bytes()), reward.parents[1] / "artifacts"


def run(out, image, cases, full_sdk=False):
    require(re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9._/:@-]*", image), "expected a local worker image")
    require(os.getenv("MRROBO_GPU"), "set MRROBO_GPU to the allocated CDI device")
    out.mkdir(parents=True, exist_ok=False)
    for name in cases:
        task = out / name
        env = {k: v for k, v in os.environ.items() if not k.startswith(("RIG_", "MRROBO_"))}
        env.update(HARBOR_TELEMETRY_DISABLED="1", MRROBO_GPU=os.environ["MRROBO_GPU"], MRROBO_ORACLE="0")
        if name == "rig":
            _rig(task, image, full_sdk)
            logs = out / "episodes"
            logs.mkdir(mode=0o700)
            env.update(RIG_LOG=str(logs), HARBOR_VERSION="0.30.0", RIG_ADMIN_TOKEN=secrets.token_hex(32))
            result, artifacts = _trial(out, task, name, env, "-a", "oracle")
            evidence = json.loads((artifacts / "rig-export/result.json").read_bytes())
            guest = json.loads((artifacts / "logs/artifacts/result.json").read_bytes())
            require(guest["reward"] == 0 and result["reward"] == evidence["reward"] == 1
                    and evidence["backend"] == "sim", "unexpected simulation evidence")
        else:
            harborize(ROOT / "harbor/droid/banana_in_bowl", task, image, True, rebot=name == "rebot")
            read(task)
            with ThreadingHTTPServer(("127.0.0.1", 0), Model) as server:
                server.turns = 0
                threading.Thread(target=server.serve_forever, daemon=True).start()
                try:
                    url = f"http://127.0.0.1:{server.server_port}/v1"
                    result, artifacts = _trial(out, task, name, env, "-a", "mrrobo.harbor.agent:MrroboAgent",
                                               "--ae", f"MRROBO_BASE_URL={url}")
                finally:
                    server.shutdown()
            evidence = json.loads((artifacts / "inspect-export/result.json").read_bytes())
            require(server.turns == result["llm_calls"] == 2 and result["malformed_calls"] == 0 and
                    evidence["status"] == "scored" and result["reward"] == 0, "unexpected Inspect outcome")
        print(f"Isaac check passed for {name} in {out}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", required=True, help="local offline worker image including ReBot and Isaac assets")
    parser.add_argument("--cases", nargs="+", choices=("rig", "franka", "rebot"), default=["rig", "franka", "rebot"])
    parser.add_argument("--full-sdk", action="store_true", help="build the full Rigd guest SDK instead of slim Python")
    parser.add_argument("--out", type=Path, default=Path("build") / ("isaac-" + uuid4().hex[:8]))
    options = parser.parse_args()
    run(options.out.absolute(), options.image, options.cases, options.full_sdk)
