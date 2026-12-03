"""Task wrappers for Arena's native RoboLab DROID catalog."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from tempfile import mkdtemp

import yaml

from mrrobo.embodiments.embodiment import arena_root
from mrrobo.tasks.generate import _render

CATALOG = Path("isaaclab_arena_environments/robolab/tasks")
CONTROLLER = "droid_abs_joint_pos"
POLICY = "isaaclab_arena_openpi.policy.pi0_remote_policy.Pi0RemotePolicy"


def native_tasks(root: Path) -> list[tuple[Path, str]]:
    tasks = []
    for source in sorted((root / CATALOG).glob("*.yaml")):
        path = source.relative_to(root)
        task = yaml.safe_load(source.read_text())
        embodiment = task.get("embodiment")
        if embodiment is None:
            includes = task.get("external_yaml", [])
            if isinstance(includes, str):
                includes = [includes]
            for name in includes:
                included = yaml.safe_load((source.parent / name).read_text())
                if included.get("embodiment"):
                    embodiment = included["embodiment"]
                    break
        if embodiment and embodiment["registry_name"] == CONTROLLER:
            tasks.append((path, task["task"]["description"]))
    if not tasks:
        raise ValueError(f"No {CONTROLLER} tasks found under {root / CATALOG}")
    return tasks


def generate_native(root: Path, out: Path, image: str) -> list[Path]:
    dirs = []
    for source, description in native_tasks(root):
        task = out / source.stem
        for part in ("environment", "solution", "tests"):
            (task / part).mkdir(parents=True, exist_ok=True)
        scene = task / "environment" / "scene.json"
        scene.write_text(json.dumps({"backend": "arena_droid", "arena_env": source.as_posix(),
                                     "instruction": description}, indent=2) + "\n")
        (task / "instruction.md").write_text(description + "\n")
        (task / "task.toml").write_text(_render("droid-task.toml", {}))
        (task / "environment" / "Dockerfile").write_text(_render("Dockerfile", {"image": image}))
        for name, part in (("solve", "solution"), ("test", "tests")):
            path = task / part / f"{name}.sh"
            path.write_text(_render(f"droid-{name}.sh", {}))
            path.chmod(0o755)
        dirs.append(task)
    return dirs


def rollout(task: Path, out: Path, seed: int, host: str, port: int, *,
            root: Path | None = None, python: str = sys.executable, video: bool = False) -> dict:
    root = (root or arena_root()).resolve()
    scene = json.loads((task / "environment" / "scene.json").read_text())
    if scene.get("backend") != "arena_droid":
        raise ValueError(f"Expected a native DROID task at {task}")
    source = Path(scene["arena_env"])
    spec = (root / source).resolve()
    if spec.parent != (root / CATALOG).resolve() or not spec.is_file():
        raise ValueError(f"Invalid RoboLab task path: {source}")
    out.mkdir(parents=True, exist_ok=True)
    attempt = Path(mkdtemp(prefix=f"seed-{seed}-", dir=out)).resolve()
    command = [
        python, str(root / "isaaclab_arena/evaluation/policy_runner.py"),
        "--device", "cuda:0", "--num_envs", "1", "--num_episodes", "1",
        "--seed", str(seed), "--enable_cameras", "--policy_type", POLICY,
        "--policy_variant", "pi05", "--remote_host", host, "--remote_port", str(port),
        "--openpi_embodiment_adapter", "droid", "--env_spec", str(spec), "--output_base_dir", str(attempt),
    ]
    if video:
        command.append("--record_camera_video")
    with (attempt / "run.log").open("w") as log:
        subprocess.run(command, cwd=root, stdout=log, stderr=subprocess.STDOUT, check=True, timeout=900)
    results = list(attempt.glob("*/episode_results_rank0.jsonl"))
    if len(results) != 1:
        raise RuntimeError(f"Expected one Arena results file in {attempt}")
    rows = [json.loads(line) for line in results[0].read_text().splitlines() if line.strip()]
    if len(rows) != 1 or rows[0].get("seed") != seed or type(rows[0].get("success")) is not bool:
        raise RuntimeError(f"Expected one scored Arena episode on seed {seed} in {results[0]}")
    return {**rows[0], "task": source.stem, "report": str(results[0].parent / "index.html")}


def verify_catalog(tasks: list[Path], out: Path, seeds: tuple[int, ...], host: str, port: int, *,
                   root: Path, python: str) -> list[dict]:
    out.mkdir(parents=True, exist_ok=True)
    out = Path(mkdtemp(prefix="run-", dir=out))
    print(f"Writing verification results to {out / 'results.jsonl'}", flush=True)
    results = []
    for task in tasks:
        for seed in seeds:
            try:
                row = rollout(task, out / task.name, seed, host, port, root=root, python=python)
            except (subprocess.SubprocessError, OSError, RuntimeError, ValueError) as exc:
                row = {"task": task.name, "seed": seed, "success": False, "error": str(exc)}
            results.append(row)
            with (out / "results.jsonl").open("a") as log:
                log.write(json.dumps(row) + "\n")
            print(f"{task.name} seed={seed} {'PASS' if row['success'] else row.get('error', 'FAIL')}", flush=True)
    return results
