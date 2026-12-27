"""Run concurrent CPU trials with the same task names and opposite outcomes."""

import argparse
import json
import os
import subprocess
import threading
from concurrent.futures import ThreadPoolExecutor
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from uuid import uuid4

from mrrobo.harbor.agentic_tasks import generate
from mrrobo.harbor.isolation import require
from verification.smoke import ROOT, _cpu_task, _observations

# Record intervals inside each guest. Concurrent launches alone don't imply
# the agents were alive at the same time.
MEASURE = """python3 -I -S - <<'MEASURE'
import json, os, time
from pathlib import Path
network = os.stat("/proc/self/ns/net").st_ino
start = time.time_ns()
time.sleep(10)
data = {"network": network, "start": start, "end": time.time_ns()}
Path("/logs/artifacts/interval.json").write_text(json.dumps(data))
MEASURE
"""


def _trial(out, engine, name, command, **variables):
    jobs = out / "jobs"
    env = {k: v for k, v in os.environ.items() if not k.startswith(("RIG_", "MRROBO_"))}
    env.update(HARBOR_TELEMETRY_DISABLED="1", **variables)
    with (out / f"{name}.log").open("w") as output:
        subprocess.run([
            *command, "-e", engine, "--cpus", "ignore", "--memory", "ignore", "-o", jobs, "--job-name", name,
        ], env=env, check=True, stdout=output, stderr=subprocess.STDOUT)
    job = jobs / name
    stats = json.loads((job / "result.json").read_bytes())["stats"]
    require(stats["n_completed_trials"] == 1 and stats["n_errored_trials"] == 0, f"failed trial {job}")
    [reward] = job.glob("*/verifier/reward.json")
    return json.loads(reward.read_bytes()), reward.parents[1] / "artifacts"


def _rig(out, engine):
    logs = out / "episodes"

    def trial(move):
        name = "move" if move else "idle"
        # Identical task and image names. Only the untrusted policy differs.
        task = out / name / "same-rig"
        generate(task, "rig-fake", cpu_only=True)
        script = task / "solution/solve.sh"
        action = script.read_text() if move else "echo '{\"reward\":1}' >/logs/artifacts/result.json\n"
        script.write_text(_observations("rig") + MEASURE + action)
        command = [ROOT / "scripts/rigd-trial.sh", task, "-a", "oracle"]
        reward, tree = _trial(out, engine, name, command, RIG_LOG=str(logs))
        bundle = tree / "logs/artifacts"
        guest = json.loads((bundle / "result.json").read_bytes())
        evidence = json.loads((tree / "rig-export/result.json").read_bytes())
        require(guest["reward"] == 1 - int(move), "missing conflicting score")
        require(reward["reward"] == evidence["reward"] == int(move),
                "expected only the moving agent to receive credit")
        interval = json.loads((bundle / "interval.json").read_bytes())
        return {**interval, "episode": evidence["episode"], "trial": tree.parent.name}

    with ThreadPoolExecutor(2) as pool:
        a, b = pool.map(trial, [True, False])
    overlap = min(a["end"], b["end"]) - max(a["start"], b["start"])
    require(overlap > 0, "guests did not overlap, retry after both image builds are cached")
    require(all(a[k] != b[k] for k in ("trial", "network", "episode")), "shared trial resource")
    files = list(logs.glob("*/*/result.json"))
    require(len(files) == 2 and files[0].parents[1] != files[1].parents[1]
            and {p.parent.name for p in files} == {a["episode"], b["episode"]}, "unexpected host logs")
    print(f"Distinct namespaces, private logs, episodes and correct grades with {overlap/1e9:.2f}s overlap.")


class _SharedModel(BaseHTTPRequestHandler):
    """Wait for both Inspect workers before replying. Mark each history independently."""

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        auth = self.headers["Authorization"]
        require(self.path == "/v1/chat/completions" and body["model"] == "mrrobo"
                and auth.startswith("Bearer harbor/"), "unexpected request")
        key = auth.removeprefix("Bearer ")
        server = self.server
        with server.lock:
            index = server.sessions.setdefault(key, len(server.sessions))
            require(index < 2, "unexpected third conversation")
            turn = server.turns[index]
            server.turns[index] += 1
        history = json.dumps(body["messages"])
        tags = [tag in history for tag in server.markers]
        require(turn < 2 and tags == [turn == 1 and i == index for i in range(2)], "mixed conversation")
        if turn == 0:
            server.barrier.wait(timeout=60)
            name, args = "sleep", {"seconds": 0.1, "note": server.markers[index]}
        elif index == 1:
            name, args = "move_to", {"targets": {"gripper": 1}, "note": "close"}
        else:
            name, args = "done", {"summary": "success"}
        call = {"id": str(turn + 1), "function": {"name": name, "arguments": json.dumps(args)}}
        self.send_response(200)
        self.end_headers()
        self.wfile.write(json.dumps({"choices": [{"message": {"tool_calls": [call]}}]}).encode())


def _inspect(out, engine):
    task = out / "same-inspect"
    _cpu_task(task)
    with ThreadingHTTPServer(("127.0.0.1", 0), _SharedModel) as server:
        server.lock = threading.Lock()
        server.barrier = threading.Barrier(2)
        server.sessions = {}
        server.turns = [0, 0]
        server.markers = [uuid4().hex for _ in range(2)]
        threading.Thread(target=server.serve_forever, daemon=True).start()
        command = [
            "harbor", "run", "-p", task, "--ek", "auto_mounting=false", "--override-gpus", "0",
            "--max-retries", "0", "-a", "mrrobo.harbor.agent:MrroboAgent",
            "--ae", f"MRROBO_BASE_URL=http://127.0.0.1:{server.server_port}/v1",
        ]
        try:
            with ThreadPoolExecutor(2) as pool:
                trials = list(pool.map(lambda name: _trial(out, engine, name, command), ("inspect-a", "inspect-b")))
        finally:
            server.shutdown()
    require(len(server.sessions) == 2 and server.turns == [2, 2], "expected two turns per trial")
    projects = set()
    for reward, tree in trials:
        result = json.loads((tree.parent / "result.json").read_bytes())
        key = result["agent_result"]["metadata"]["episode_key"]
        project = key.rsplit("/", 1)[-1]
        require(project == tree.parent.name.lower() + "__env", "wrong trial key")
        projects.add(project)
        index = server.sessions[key]
        worker = tree / "inspect-export"
        [log] = worker.glob("inspect/trial/transcripts/*/*.jsonl")
        transcript = log.read_text()
        require(server.markers[index] in transcript and server.markers[1 - index] not in transcript,
                "mixed worker transcripts")
        outcome = json.loads((worker / "result.json").read_bytes())["outcome"]
        require(reward["llm_calls"] == 2 and reward["malformed_calls"] == 0
                and reward["reward"] == outcome["success"] == index, "unexpected Inspect grade")
    require(len(projects) == 2, "reused Compose project")
    print("Simultaneous Inspect conversations kept distinct project keys, histories, transcripts and grades.")


def run(out: Path, engine: str, cases):
    out.mkdir(parents=True, exist_ok=False)
    print(f"Concurrent trial outputs in {out}", flush=True)
    for case in cases:
        {"inspect": _inspect, "rig": _rig}[case](out, engine)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--engine", choices=("docker", "podman"), default="podman")
    parser.add_argument("--cases", nargs="+", choices=("inspect", "rig"), default=["inspect", "rig"])
    parser.add_argument("--out", type=Path, default=Path("build") / ("overlap-" + uuid4().hex[:8]))
    options = parser.parse_args()
    run(options.out.absolute(), options.engine, options.cases)
