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


def test_gripper_orientation_points_down_with_requested_finger_axis():
    import numpy as np

    from mrrobo.embodiments.geometry import gripper_matrix, nearest_equivalent

    rot = gripper_matrix(0.4)
    assert np.allclose(rot.T @ rot, np.eye(3)) and np.isclose(np.linalg.det(rot), 1.0)
    assert np.allclose(rot[:, 0], [0, 0, -1])
    assert np.allclose(rot[:, 1], [np.cos(0.4), np.sin(0.4), 0])
    leaned = gripper_matrix(0.4, 0.5, np.array([1.0, 0.0]))
    assert np.allclose(leaned.T @ leaned, np.eye(3)) and leaned[0, 0] > 0 and leaned[2, 0] < 0
    assert np.isclose(nearest_equivalent(3.0, 0.0), 3.0 - np.pi)


def test_wide_object_grasps():
    import numpy as np

    from mrrobo.embodiments.grasp import plan_cap_grasp, plan_edge_grasp, plan_grasp

    rng = np.random.default_rng(0)
    # A bagel (ring, 9.2 cm across) is too wide across its middle but its ring fits the hand.
    u, v = rng.uniform(0, 2 * np.pi, (2, 4000))
    ring = np.c_[(0.031 + 0.015 * np.cos(v)) * np.cos(u), (0.031 + 0.015 * np.cos(v)) * np.sin(u),
                 0.015 + 0.015 * np.sin(v)]
    assert not plan_grasp(ring, 0.085).fits(0.085)
    edge = plan_edge_grasp(ring, np.array([-1.0, 0.0]), 0.085)
    assert edge is not None and edge.width < 0.05 and edge.center[0] < -0.02  # near side, on the ring
    # A solid box is no rim.
    box = np.c_[rng.uniform(0, 0.12, 4000), rng.uniform(0, 0.086, 4000), rng.uniform(0, 0.04, 4000)]
    assert plan_edge_grasp(box, np.zeros(2), 0.085) is None
    assert plan_cap_grasp(box, 0.085) is None
    # A ball slightly wider than the hand is held above its equator.
    ball = rng.normal(size=(4000, 3))
    ball = 0.045 * ball / np.linalg.norm(ball, axis=1, keepdims=True) + [0, 0, 0.045]
    cap = plan_cap_grasp(ball, 0.085, tip_below_tcp=0.02)
    assert cap is not None and cap.width < 0.08 and 0.045 < cap.center[2] - 0.02 < 0.08
    # A clamp whose middle is too wide is cut through its narrower neck instead.
    jaw = np.c_[rng.uniform(-0.02, 0.02, 3000), rng.uniform(-0.045, 0.045, 3000), rng.uniform(0, 0.03, 3000)]
    neck = np.c_[rng.uniform(0.02, 0.12, 1000), rng.uniform(-0.015, 0.015, 1000), rng.uniform(0, 0.03, 1000)]
    grasp = plan_grasp(np.r_[jaw, neck], 0.085)
    assert grasp.fits(0.085)


def test_agent_spec_drives_droid_with_the_task_budget(tmp_path):
    from mrrobo.embodiments.scene_spec import SceneSpec
    from mrrobo.tasks.droid import CATALOG, generate_agent

    root = tmp_path / "arena"
    (root / CATALOG).mkdir(parents=True)
    (root / CATALOG / "robolab_defaults.yml").write_text(  # .yml: not itself a catalog task
        "embodiment:\n  id: droid\n  registry_name: droid_abs_joint_pos\n")
    (root / CATALOG / "two_fruit.yaml").write_text(
        "external_yaml: [robolab_defaults.yml]\n"
        "task:\n  composition: parallel\n  description: put the fruit in the bowl\n  subtasks:\n"
        "  - kind: PickAndPlaceTask\n    params: {pick_up_object: apple, destination_location: bowl, episode_length_s: 30.0}\n"
        "  - kind: PickAndPlaceTask\n    params: {pick_up_object: lime, destination_location: bowl, episode_length_s: 20.0}\n")
    [task] = generate_agent(root, tmp_path / "out")
    spec = SceneSpec.load(task)
    assert spec.embodiment == "droid_abs_ik" and spec.arena_env == f"spec:{CATALOG.as_posix()}/two_fruit.yaml"
    assert [(g.object, g.destination) for g in spec.goals] == [("apple", "bowl"), ("lime", "bowl")]
    assert spec.max_env_steps == 750 and spec.control_hz == 15.0 and spec.max_tool_calls == 30
    assert spec.object_xy_jitter == 0 and spec.instruction == "Put the fruit in the bowl"
