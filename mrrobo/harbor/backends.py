"""Operator-side backend selection and launch configuration."""

import json
import os
import shutil
import sys
import tomllib
from pathlib import Path

from .rig_launch import options

ROOT = Path(__file__).resolve().parents[2]
INSPECT_ROOT = ROOT / "harbor/droid"
LABELS = {
    "rig-real": "Rigd · Physical hardware",
    "rig-sim": "Rigd · Isaac simulation",
    "inspect-robots": "Inspect Robots · Isaac simulation",
    "inspect-real": "Inspect Robots · Physical ReBot",
}
PHYSICAL = {"inspect-real", "rig-real"}
INSPECT = {"inspect-real", "inspect-robots"}
ADAPTER = "mrrobo.harbor.agent:MrroboAgent"


def mode_of(task):
    tags = tomllib.loads((task / "task.toml").read_text())["metadata"]["tags"]
    modes = set(tags).intersection(LABELS) - {"inspect-real"}
    if len(modes) != 1:
        raise ValueError("Expected a guarded rig or Inspect Robots task")
    return modes.pop()


def simulations(root):
    from .agentic_tasks import TASKS, generate

    for name in TASKS:
        folder = root / "sim" / name
        if not folder.exists():
            generate(folder, "rig-sim", name, mjpeg_devices=True)


def launch_args(mode, args):
    if mode == "inspect-real":
        return []
    if mode != "inspect-robots":
        return args
    # The worker's model comes from its policy proxy. Never pass Terminus
    # credentials, model settings or oracle privileges into this backend.
    return ["-a", ADAPTER, "-e", "podman", "--cpus", "ignore", "--memory", "ignore"]


def bench_layout():
    from mrrobo.rigd.__main__ import config

    path = os.getenv("RIG_CALIBRATION")
    return config(Path(path) if path else None, True, bench_defaults=not path)[0]


def missing(mode, args):
    if mode == "inspect-real":
        return "" if shutil.which("docker") else "Physical Inspect requires Docker Compose"
    engine, _ = options(launch_args(mode, args))
    needs = []
    if shutil.which(engine) is None:
        needs.append(engine)
    if mode == "rig-real":
        if os.geteuid() != 0 and (
            engine != "docker" or not Path("/usr/bin/sudo").is_file()
        ):
            needs.append("rootful launcher or Docker with sudo")
        return "Rigd requires " + ", ".join(needs) + " · docs/rigd.md" if needs else ""
    if not os.getenv("MRROBO_GPU"):
        needs.append("MRROBO_GPU")
    return "Requires " + " and ".join(needs) + " · see README" if needs else ""


def result(job):
    try:
        (path,) = job.glob("*/result.json")
        data = json.loads(path.read_bytes())
        scores = data["verifier_result"]["rewards"]
        return (
            "  ".join(f"{key} {value}" for key, value in scores.items()) or "No score"
        )
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        return "No verifier score"


if __name__ == "__main__":
    from .rig_launch import main

    mode, path, *args = sys.argv[1:]
    if mode == "inspect-real":
        from .inspect_real import launch

        if (
            len(args) != 4
            or args[0] != "--jobs-dir"
            or args[2:] != ["--job-name", "trial"]
        ):
            raise ValueError("Inspect hardware requires a console job directory")
        launch(Path(path), Path(args[1]))
        sys.exit(0)
    main(str(ROOT / "scripts/rigd-real.sh"), path, *args, expected=mode)
