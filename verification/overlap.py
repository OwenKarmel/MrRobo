"""Run two CPU Rigd trials concurrently with opposite outcomes and conflicting guest grades."""

import argparse
import json
import os
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from uuid import uuid4

from mrrobo.harbor.agentic_tasks import generate
from mrrobo.harbor.isolation import require
from verification.smoke import ROOT, _observations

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


def run(out: Path, engine: str):
    out.mkdir(parents=True, exist_ok=False)
    jobs, logs = out / "jobs", out / "episodes"
    print(f"Concurrent trial outputs in {out}", flush=True)
    env = {k: v for k, v in os.environ.items() if not k.startswith(("RIG_", "MRROBO_"))}
    env.update(HARBOR_TELEMETRY_DISABLED="1", RIG_LOG=str(logs))

    def trial(move):
        name = "move" if move else "idle"
        # Identical task and image names. Only the untrusted policy differs.
        task = out / name / "same-rig"
        generate(task, "rig-fake", cpu_only=True)
        script = task / "solution/solve.sh"
        action = script.read_text() if move else "echo '{\"reward\":1}' >/logs/artifacts/result.json\n"
        script.write_text(_observations("rig") + MEASURE + action)
        with (out / f"{name}.log").open("w") as output:
            subprocess.run([
                ROOT / "scripts/rigd-trial.sh", task, "-e", engine, "-a", "oracle",
                "--cpus", "ignore", "--memory", "ignore", "-o", jobs, "--job-name", name,
            ], env=env, check=True, stdout=output, stderr=subprocess.STDOUT)
        job = jobs / name
        stats = json.loads((job / "result.json").read_bytes())["stats"]
        require(stats["n_completed_trials"] == 1 and stats["n_errored_trials"] == 0, f"failed trial {job}")
        [reward] = job.glob("*/verifier/reward.json")
        tree = reward.parents[1] / "artifacts"
        bundle = tree / "logs/artifacts"
        guest = json.loads((bundle / "result.json").read_bytes())
        evidence = json.loads((tree / "rig-export/result.json").read_bytes())
        require(guest["reward"] == 1 - int(move), "missing conflicting score")
        require(json.loads(reward.read_bytes())["reward"] == evidence["reward"] == int(move),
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


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--engine", choices=("docker", "podman"), default="podman")
    parser.add_argument("--out", type=Path, default=Path("build") / ("overlap-" + uuid4().hex[:8]))
    options = parser.parse_args()
    run(options.out.absolute(), options.engine)
