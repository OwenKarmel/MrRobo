import json

from mrrobo.cli import main
from mrrobo.tasks import droid


def test_default_catalog_uses_native_droid(tmp_path):
    arena = tmp_path / "arena"
    tasks = arena / droid.CATALOG
    tasks.mkdir(parents=True)
    scene = tasks.parent / "droid.yaml"
    scene.write_text("embodiment: {id: droid, registry_name: droid_abs_joint_pos}\n")
    (tasks / "banana_in_bowl.yaml").write_text(
        "external_yaml: ../droid.yaml\ntask: {description: Put the banana in the bowl.}\n"
    )
    (tasks / "other.yaml").write_text(
        "embodiment: {id: robot, registry_name: franka_ik}\ntask: {description: Lift the cube.}\n"
    )

    out = tmp_path / "tasks"
    main(["gen-tasks", "--arena-root", str(arena), "--out", str(out)])
    task = out / "banana_in_bowl"
    assert {p.name for p in out.iterdir()} == {task.name}
    assert json.loads((task / "environment/scene.json").read_text()) == {
        "backend": "arena_droid",
        "arena_env": (droid.CATALOG / "banana_in_bowl.yaml").as_posix(),
        "instruction": "Put the banana in the bowl.",
    }
    assert "mrrobo droid-rollout" in (task / "solution/solve.sh").read_text()
    assert "result.json" in (task / "tests/test.sh").read_text()


def test_rollout_consumes_arena_result(tmp_path, monkeypatch):
    arena = tmp_path / "arena"
    source = droid.CATALOG / "banana_in_bowl.yaml"
    (arena / source).parent.mkdir(parents=True)
    (arena / source).touch()
    task = tmp_path / "task"
    (task / "environment").mkdir(parents=True)
    (task / "environment" / "scene.json").write_text(
        json.dumps({"backend": "arena_droid", "arena_env": source.as_posix()})
    )

    def run(command, **kwargs):
        assert kwargs["cwd"] == arena
        assert command[command.index("--env_spec") + 1] == str(arena / source)
        assert command[command.index("--policy_type") + 1] == droid.POLICY
        assert "--embodiment" not in command
        out = tmp_path / "out"
        attempt = next(out.iterdir())
        report = attempt / "arena"
        report.mkdir()
        (report / "episode_results_rank0.jsonl").write_text('{"seed": 42, "success": true}\n')

    monkeypatch.setattr(droid.subprocess, "run", run)
    row = droid.rollout(task, tmp_path / "out", 42, "127.0.0.1", 8000, root=arena)
    assert row["success"] and row["task"] == "banana_in_bowl"
