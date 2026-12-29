"""Reproducible index from task sources to kernel-checked Lean declarations."""

import hashlib
import json
import platform
import shutil
import subprocess
from importlib.metadata import version
from pathlib import Path


def digest(root: Path, entries: list[str]) -> str:
    """Hash relative filenames and contents, excluding local interpreter caches."""
    files = {}
    for entry in entries:
        source = root / entry
        for file in source.rglob("*") if source.is_dir() else [source]:
            if file.is_dir() or "__pycache__" in file.parts or file.suffix == ".pyc":
                continue
            files[file.relative_to(root).as_posix()] = hashlib.sha256(file.read_bytes()).hexdigest()
    data = json.dumps(files, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(data.encode()).hexdigest()


def task_entry(task: Path, name: str, index: int) -> dict:
    return {
        "name": name,
        "task_sha256": digest(task, ["task.toml", "instruction.md", "environment", "tests"]),
        "deployment": f"trial{index}",
        "safety": f"safe{index}",
        "exact_authority": f"exact{index}",
    }


def manifest(root: Path, proof: str, tasks: list[dict]) -> str:
    packages = ("harbor", "inspect-robots", "inspect-robots-agent", "inspect-robots-isaacsim",
                "z3-solver", "numpy", "PyYAML", "httpx")
    compose = ["docker-compose"] if shutil.which("docker-compose") else ["docker", "compose"]
    tools = {package: version(package) for package in packages}
    tools["python"] = platform.python_version()
    tools["lean"] = subprocess.check_output(["lean", "--version"], text=True).strip()
    tools["compose"] = subprocess.check_output([*compose, "version", "--short"], text=True).strip()
    sources = [
        "mrrobo", "verification", "pyproject.toml", "lean-toolchain",
        "scripts/rigd-trial.sh", "scripts/rigd-real.sh", "scripts/rigd-tools/docker", "docker/mrrobo-worker.Dockerfile",
        "docker/inspect-physical.yaml", "docker/inspect-physical.Dockerfile",
        "docker/mrrobo-offline.Dockerfile", ".dockerignore", "docs/confinement.md",
        "docs/inspect-confinement.md", "docs/rigd-can.md", "docs/rigd.md",
    ]
    data = {
        "scope": "MrRobo deployment model, conditional on docs/confinement.md",
        "tools": tools,
        "source_sha256": digest(root, sources),
        "lean_sha256": hashlib.sha256(proof.encode()).hexdigest(),
        "task_count": len(tasks),
        "negative_controls": proof.count("example : accepts "),
        "tasks": tasks,
    }
    return json.dumps(data, indent=2, sort_keys=True) + "\n"
