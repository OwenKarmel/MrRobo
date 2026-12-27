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


AGENT_CONTROLLER = "droid_abs_ik"
"""The same DROID robot (Franka + Robotiq 2F-85, stand, cameras) with Arena's absolute Cartesian IK
arm, so the LLM agent's ``move_to`` targets drive it directly."""
CONTROL_HZ = 15.0
"""RoboLab DROID control rate (sim dt 1/120, decimation 8)."""


OWN_TASKS = Path("mrrobo/tasks/robolab")
"""RoboLab tasks Arena has not ported, written here in the native catalog's format."""
HELD_OUT = (
    "canned_food_in_bin", "mouse_on_keyboard", "smartphone_in_bin", "throw_away_apple", "toy_in_bin",  # Arena's
    "cartons_in_bin", "food_packing_2_boxes", "onion_on_plate", "orange_in_wooden_bowl",  # ours
    "yellow_block_on_red_block",
)
"""Evaluation tasks (``harbor/droid-heldout``, split ``eval``): no goal object is one of a training task's."""


def own_tasks() -> list[tuple[Path, str]]:
    """``(source, description)`` of MrRobo's own RoboLab tasks, like :func:`native_tasks`."""
    here = Path(__file__).resolve().parent / OWN_TASKS.name
    return [(OWN_TASKS / p.name, yaml.safe_load(p.read_text())["task"]["description"])
            for p in sorted(here.glob("*.yaml"))]


def agent_spec(root: Path, source: Path, description: str, split: str = "train"):
    """An inspect-robots :class:`SceneSpec` for a RoboLab task (Arena's or ours), driven by the LLM agent.

    Arena's own placement only (no extra jitter), Arena's success term, the task's own time budget
    (sum of its subtasks' ``episode_length_s``), 15 tool calls per object (at most 45), and DROID's
    external and wrist cameras."""
    from mrrobo.embodiments.scene_spec import Camera, Goal, SceneSpec

    base = Path(__file__).resolve().parents[2] if source.parent == OWN_TASKS else root
    task = yaml.safe_load((base / source).read_text())["task"]
    params = [sub["params"] for sub in task["subtasks"]]
    seconds = sum(float(p["episode_length_s"]) for p in params)
    return SceneSpec(
        task_name=f"droid-{source.stem}",
        instruction=description[:1].upper() + description[1:],
        arena_env=f"spec:{source.as_posix()}",
        arena_args=(),
        goals=tuple(Goal(p["pick_up_object"], p["destination_location"]) for p in params),
        success="arena",
        embodiment=AGENT_CONTROLLER,
        cameras=(Camera("external", "external_camera"), Camera("wrist", "wrist_camera")),
        max_tool_calls=min(15 * len(params), 45),
        max_env_steps=int(round(seconds * CONTROL_HZ)),
        control_hz=CONTROL_HZ,
        workspace_low=(0.20, -0.60, 0.00, -3.1416, 0.0),
        workspace_high=(0.85, 0.60, 0.60, 3.1416, 1.0),
        object_xy_jitter=0.0,
        object_yaw_jitter=0.0,
        split=split,
        level=1,
        metadata={"family": "robolab_droid", "composition": task["composition"], "source": source.as_posix()},
    )


def generate_agent(root: Path, out: Path, names: list[str] | None = None, split: str = "train") -> list[Path]:
    """Agent-format task directories (``environment/scene.json``) for the native catalog, or for ``names``
    from the native catalog and MrRobo's own tasks."""
    dirs = []
    for source, description in native_tasks(root) + (own_tasks() if names is not None else []):
        if names is not None and source.stem not in names:
            continue
        spec = agent_spec(root, source, description, split)
        task = out / source.stem
        (task / "environment").mkdir(parents=True, exist_ok=True)
        (task / "environment" / "scene.json").write_text(spec.to_json() + "\n")
        (task / "instruction.md").write_text(spec.instruction + "\n")
        dirs.append(task)
    missing = set(names or ()) - {d.name for d in dirs}
    if missing:
        raise ValueError(f"not in the DROID catalog: {sorted(missing)}")
    return dirs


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
