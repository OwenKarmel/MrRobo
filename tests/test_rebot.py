"""CPU-only checks for the two ReBot policy boundaries."""

import json
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import yaml

from mrrobo.embodiments.scene_spec import Goal, SceneSpec
from mrrobo.harbor.agentic_tasks import generate
from mrrobo.rebot.__main__ import catalog
from mrrobo.rebot.calibration import (
    LAYOUT,
    TABLE_BACK,
    TABLE_FRONT,
    TABLE_WIDTH,
    TABLE_Z,
)
from mrrobo.rebot.control import OPEN, SHUT, commands, gravity, inverse, pose
from mrrobo.rebot.inspect import InspectReBot, ReBotOracle
from mrrobo.rebot.rigd_policy import MotorBus, route, run
from mrrobo.rebot.vision import TASKS, Table, Transfer, plan, table_xy
from mrrobo.rigd.geometry import LIMITS, Layout
from mrrobo.rigd.protocol import Control
from mrrobo.rigd.runtime import Episode
from mrrobo.tasks.droid import CATALOG, HELD_OUT, own_tasks

BLOCKS = "yellow_block_on_red_block"


def blocks():
    im = np.full((720, 1280, 3), 154, np.uint8)
    im[329:380, 449:500] = [238, 215, 4]
    im[270:321, 680:731] = [212, 5, 5]
    return im


def scene():
    return SceneSpec(
        task_name="droid-" + BLOCKS,
        arena_env="spec:example.yaml",
        instruction="Stack the blocks",
        arena_args=(),
        goals=(Goal("yellow_block", "red_block"),),
        control_hz=15.0,
        metadata={"family": "robolab_droid"},
    )


def test_catalog(tmp_path):
    native = tmp_path / CATALOG
    native.mkdir(parents=True)
    train = {
        p.name
        for p in (Path(__file__).parents[1] / "harbor/droid").iterdir()
        if p.is_dir()
    }
    assert len(train) == 19 and len(HELD_OUT) == 10 and not train.intersection(HELD_OUT)
    assert set(TASKS) == train.union(HELD_OUT)
    local = {path.stem for path, _ in own_tasks()}
    assert len(local) == 5 and local.issubset(HELD_OUT)
    for name in TASKS.keys() - local:
        (native / f"{name}.yaml").write_text("""embodiment:
  registry_name: droid_abs_joint_pos
task:
  composition: sequential
  description: Move object
  subtasks:
  - params:
      pick_up_object: block
      destination_location: plate
      episode_length_s: 20
""")
    paths = catalog(tmp_path, tmp_path / "tasks")
    assert len(paths) == 29
    assert {p.name for p in paths if SceneSpec.load(p).split == "eval"} == set(HELD_OUT)
    with pytest.raises(ValueError, match="runtime"):
        catalog(tmp_path, tmp_path / "tasks", [BLOCKS], rig=True, runtimes={})
    catalog(tmp_path, tmp_path / "tasks", [BLOCKS], rig=True, runtimes={BLOCKS: 32.5})
    task = tmp_path / "tasks/rig-sim/eval" / BLOCKS
    env = task / "environment"
    rig = yaml.safe_load((env / "docker-compose.yaml").read_text())["services"]["rig"]
    command = " ".join(rig["command"])
    assert "--droid-scene /srv/scene.json" in command and "--config" not in command
    assert "--wall-limit 97.5" in command
    assert SceneSpec.load(env / "rig/src/scene.json").task_name == "droid-" + BLOCKS
    guide = (env / "AGENTS.md").read_text()
    assert f"table is z={TABLE_Z}" in guide and str(LAYOUT.bases) in guide
    solution = task / "solution"
    assert not list(solution.rglob("scene.json"))
    assert {p.stem for p in solution.rglob("*.py")} == {
        "__init__",
        "protocol",
        "geometry",
        "rigd_policy",
        "vision",
        "calibration",
        "control",
    }
    subprocess.run(
        [sys.executable, "-m", "mrrobo.rebot.rigd_policy", "--help"],
        cwd=solution,
        env={**os.environ, "PYTHONPATH": str(solution)},
        check=True,
        capture_output=True,
    )
    with pytest.raises(ValueError, match="rig-sim"):
        generate(tmp_path / "real", "rig-real", droid_scene=scene())


@pytest.mark.parametrize("bus,side", [(0, 1), (1, -1)])
def test_joint_roundtrip_and_effort(bus, side):
    start = np.array(LAYOUT.rest)
    for heading in (-2.0, 0.0, 1.8):
        for closed in (0.0, 1.0):
            point = np.array([0.48, 0.22 * side, 0.10, heading, closed])
            q = inverse(bus, point, start)
            assert q[6] == (SHUT if closed else OPEN)
            assert all(lo < v < hi for v, (lo, hi) in zip(q, LIMITS))
            xyz = pose(bus, q)
            np.testing.assert_allclose(xyz[:3], point[:3], atol=0.001)
            assert abs(np.sin(xyz[3] - heading)) < 0.001
            frames = list(commands(q, start))
            assert [f.dest for f in frames] == list(range(1, 8))
            for frame, old in zip(frames, start):
                cmd = Control.decode(frame)
                assert abs(cmd.position - old) < 0.107 and abs(cmd.torque) <= 9.01
    with pytest.raises(ValueError):
        inverse(bus, (2.0, 0.0, 0.1, 0.0, 0.0), start)
    assert Layout().low[2] == 0.07
    assert LAYOUT.violation(start, start) is None


def test_rgb_policy():
    image = blocks()
    (job,) = plan(BLOCKS, image)
    assert job.name == "yellow_block"
    np.testing.assert_allclose(job.pick[:2], table_xy(474, 354, 0.045))
    assert job.pick[1] > 0 and job.place[1] < 0
    assert route([job]) == [(0, job)]
    with pytest.raises(ValueError, match="neither arm"):
        route([Transfer("bad", (1.8, 0.0, 0.05), job.place, 0.0, 0.20)])
    with pytest.raises(ValueError, match="silhouette"):
        run(BLOCKS, np.zeros_like(image), None)
    with pytest.raises(ValueError, match="1280"):
        plan(BLOCKS, image[::2])


def test_reject_real_bus(monkeypatch):
    monkeypatch.setattr(
        subprocess,
        "check_output",
        lambda *_: json.dumps([{"linkinfo": {"info_kind": "can"}}]),
    )
    with pytest.raises(ValueError, match="vcan"):
        MotorBus("can0")


def test_camera_skips_black_startup_frames(monkeypatch, tmp_path):
    import cv2

    from mrrobo.rebot.rigd_policy import overhead

    rgb = blocks()
    frames = iter([np.zeros_like(rgb), rgb[:, :, ::-1]])
    monkeypatch.setattr(cv2, "imread", lambda path: next(frames))
    np.testing.assert_array_equal(overhead(tmp_path), rgb)


@pytest.mark.parametrize("side", [1, -1])
def test_inspect_oracle(side):
    spec = scene()
    embodiment = InspectReBot(spec, privileged=True)
    oracle = ReBotOracle(spec)
    assert oracle.info.action_space.shape == embodiment.info.action_space.shape == (10,)
    assert [c.name for c in embodiment.spec.cameras] == ["top", "left", "right"]
    poses = np.concatenate([pose(b, LAYOUT.rest) for b in (0, 1)])
    obs = SimpleNamespace(extra={}, state={"eef_state": poses})
    with pytest.raises(ValueError, match="privileged"):
        oracle.act(obs)
    obs.extra["privileged"] = {
        "objects": {"yellow_block": {"pos": np.array([0.44, 0.21 * side, 0.02])}},
        "destinations": {"red_block": np.array([0.53, 0.19 * side, 0.045])},
        "table_z": 0.0,
    }
    chunk = oracle.act(obs)
    assert chunk.control_hz == 15 and chunk.actions
    b = 0 if side > 0 else 1
    for action in chunk.actions:
        q = action.data.reshape(2, 5)
        np.testing.assert_array_equal(q[1 - b], poses.reshape(2, 5)[1 - b])
    assert oracle.bus == b and oracle.calls == 1
    oracle.calls = spec.max_tool_calls - 1
    assert oracle.act(obs).terminal
    oracle.reset(None)
    assert oracle.calls == 0 and oracle.targets is None
    obs.extra["privileged"]["completion"] = [True]
    oracle.act(obs)
    assert oracle.act(obs).terminal


def test_camera_export_and_timeout(tmp_path):
    camera_dir = tmp_path / "frames"
    ep = Episode(None, tmp_path / "log", camera_dir=camera_dir, wall_limit=0.05)
    try:
        ep.advance(0.01)
        ep.advance(0.05)
        assert ep.ended
        for name in ("top", "left", "right"):
            assert (camera_dir / f"{name}.jpg").read_bytes().startswith(b"\xff\xd8")
    finally:
        ep.end()


def test_vertical_waypoints_and_arm_handoff():
    from mrrobo.rebot.rigd_policy import waypoints

    pick = (0.4, -0.18, 0.035)
    q = inverse(1, (*pick[:2], 0.26, 0.0, 0.0), LAYOUT.rest)
    descent = waypoints(1, q, pick, 0.0, False)
    assert len(descent) > 2
    for q in descent:
        np.testing.assert_allclose(pose(1, q)[:2], pick[:2], atol=0.001)
    transfers = route(
        [
            Transfer("banana", (0.41, 0.24, 0.03), (0.51, 0.05, 0.11), 0.0, 0.23),
            Transfer("cube", pick, (0.51, 0.05, 0.11), 0.0, 0.23),
        ]
    )
    assert [b for b, _ in transfers] == [0, 1]


def test_adjoining_mouse_and_phone():
    im = np.full((720, 1280, 3), [184, 126, 76], dtype=np.uint8)
    im[230:296, 420:560] = 52
    im[212:311, 560:622] = 63
    xy, heading = Table(im).locate("mouse")
    np.testing.assert_allclose(xy, table_xy(591, 261, 0.04), atol=0.004)
    assert abs(np.cos(heading)) < 0.01


def test_blocked_carton_reobserved_before_grasp(monkeypatch):
    from unittest.mock import Mock

    from mrrobo.rebot import rigd_policy

    task = "larger_object_raisin_box_in_bin"

    def frame(rim):
        im = np.full((720, 1280, 3), [184, 126, 76], dtype=np.uint8)
        im[203:616, rim : rim + 270] = 120
        im[460:578, 553:633] = [206, 30, 12]
        return im

    blocked, clear = frame(650), frame(713)
    (first,) = plan(task, blocked)
    (second,) = plan(task, clear)
    assert Table(blocked).blocked_side(first)[1] < -0.99
    assert Table(clear).blocked_side(second) is None
    camera = Mock(return_value=clear)
    monkeypatch.setattr(rigd_policy, "overhead", camera)
    driver = Mock()
    run(task, blocked, driver)
    camera.assert_called_once()
    assert driver.execute.call_args.args[0] == second
    np.testing.assert_allclose(driver.ramp.call_args.args[1], LAYOUT.rest)


def test_rotated_bin_long_axis():
    import cv2

    im = np.full((720, 1280, 3), [184, 126, 76], dtype=np.uint8)
    corners = cv2.boxPoints(((475, 328), (340, 210), -45))
    cv2.fillConvexPoly(im, corners.astype(np.int32), (4, 36, 158))
    centre, axis = Table(im).bin_pose("bin")
    np.testing.assert_allclose(centre, table_xy(475, 328, 0.12), atol=0.002)
    np.testing.assert_allclose(axis, np.array([1, -1]) / np.sqrt(2), atol=0.01)


def test_level_fingers_at_long_reach():
    job = Transfer("pumpkin", (0.68, -0.035, 0.05), (0.5, 0.31, 0.16), 0, 0.25)
    ((b, adjusted),) = route([job])
    direction = np.array([np.cos(adjusted.heading), np.sin(adjusted.heading)])
    arm = np.subtract(job.pick[:2], LAYOUT.bases[b][:2])
    assert abs(direction @ arm) < 1e-6


def test_slow_simulation_still_emits_frames_for_readiness():
    from mrrobo.rigd.isaac import Simulator

    requests = []
    sim = Simulator.__new__(Simulator)
    sim.pipe = SimpleNamespace(send=requests.append)
    sim.busy, sim.time, sim.next_render, sim.droid_scene = False, 0.21, 0.0, None
    cameras = SimpleNamespace(jobs=SimpleNamespace(full=lambda: False))
    sim.advance(SimpleNamespace(motors={}), cameras, now=1.0)
    assert requests[0][-1] is True


def test_inflight_batch_preserves_acknowledged_enable():
    from mrrobo.rigd.isaac import Simulator
    from mrrobo.rigd.protocol import ENABLE, Feedback, request
    from mrrobo.rigd.safety import Guard

    guard = Guard(lambda *a, **kw: None, LAYOUT)
    states = [Feedback(m.state.position) for m in guard.motors.values()]
    guard.filter(0, request(ENABLE, 1), 0.01)
    sim = Simulator.__new__(Simulator)
    sim.pipe = SimpleNamespace(
        poll=lambda _: True, recv=lambda: (0.01, False, states, [], None)
    )
    sim.receive(guard, None, 0.02)
    assert guard.motors[0, 1].state.mode == 2
    assert guard.motors[0, 2].state.mode == 0


def test_carton_reposition_only_with_a_blocking_wall():
    policy = ReBotOracle(scene())
    policy._current = pose(0, LAYOUT.rest)
    corners = np.array(
        [
            [0.35 + x, 0.04 + y, z]
            for x in (-0.06, 0.06)
            for y in (-0.04, 0.04)
            for z in (0.003, 0.045)
        ]
    )
    priv = {"points": {"carton": corners}, "obstacles": []}
    policy._obs = SimpleNamespace(extra={"privileged": priv})
    assert not list(policy._free_carton("carton", "bin"))
    priv["obstacles"] = [
        ("bin", np.array([0.26, -0.24, 0]), np.array([0.53, -0.012, 0.11]))
    ]
    moves = list(policy._free_carton("carton", "bin"))
    assert moves[2].target[1] < moves[1].target[1]
    assert moves[2].target[2] > 0.045 + 0.02
    assert not list(policy._free_carton("carton", "other_bin"))
    priv["obstacles"].append(
        ("block", np.array([0.35, -0.34, 0]), np.array([0.4, -0.29, 0.1]))
    )
    assert not list(policy._free_carton("carton", "bin"))
    assert moves[3].target[2] > 0.11


def test_table_support_and_clearance():
    left, right = np.array(LAYOUT.bases)
    np.testing.assert_allclose(left - right, (0, 0.60, 0))
    assert LAYOUT.yaw == (0.0, 0.0)
    for x, y, z in LAYOUT.bases:
        assert x - TABLE_FRONT == pytest.approx(0.14)
        assert z == TABLE_Z == 0.003
        assert TABLE_FRONT < x - 0.07 < x + 0.07 < TABLE_BACK
        assert abs(y) + 0.10 < TABLE_WIDTH / 2
    wrist = (0.4, 0.3, 0.16)
    assert not LAYOUT.table_collision(5, wrist, (0.4, 0.3, TABLE_Z), 0.06)
    assert LAYOUT.table_collision(5, wrist, (0.4, 0.3, TABLE_Z - 0.001), 0.06)
    assert LAYOUT.table_collision(4, wrist, (0.4, 0.3, TABLE_Z + 0.024), 0.025)


def test_overhead_excludes_both_mounts():
    table = Table(blocks())
    mask = np.zeros((720, 1280), bool)
    for u in (360, 640, 920):
        mask[650:675, u - 15 : u + 15] = True
    (visible,) = table.blobs(mask)
    assert visible[:, 0, 0].mean() == pytest.approx(640, abs=1)


def test_reach_adjustment_preserves_bin_and_payload_bounds():
    job = Transfer("juice", (0.374, -0.318, 0.143), (0.578, 0.213, 0.208), 0.0, 0.348)
    ((b, adjusted),) = route([job])
    assert b == 1
    shift = np.subtract(adjusted.place, job.place)
    assert shift[2] == 0 and 0 < np.linalg.norm(shift) <= 0.06
    assert shift[:2] @ np.subtract(LAYOUT.bases[b][:2], job.place[:2]) > 0
    q = inverse(b, (*job.pick, 0.0, 1.0), LAYOUT.rest)
    delta = np.subtract(gravity(q, payload=0.45), gravity(q))
    assert delta[1] < 0
    np.testing.assert_array_equal(delta[[0, 4, 5, 6]], 0)
    for frame in commands(q, q, payload=0.45):
        assert abs(Control.decode(frame).torque) <= 9.01


def test_far_object_draw_requires_clear_flat_stroke():
    policy = ReBotOracle(scene())
    points = np.array([[0.70, -0.02, TABLE_Z], [0.86, 0.02, 0.032]])
    priv = {"points": {"item": points}, "obstacles": []}
    policy._obs = SimpleNamespace(extra={"privileged": priv})
    b, start, finish, yaw = policy._pull_path("item")
    assert start[0] > 0.78 > finish[0]
    assert (start - finish) @ [np.cos(yaw), np.sin(yaw)] == pytest.approx(0.0)
    for xy in (start, finish):
        inverse(b, (*xy, 0.025, yaw, 1.0), LAYOUT.rest)
    priv["obstacles"] = [
        ("box", np.array([0.62, -0.3, TABLE_Z]), np.array([0.65, 0.3, 0.1]))
    ]
    assert policy._pull_path("item") is None
    priv["obstacles"] = []
    points[1, 2] = 0.1
    assert policy._pull_path("item") is None
    points[:, 0] -= 0.30
    points[1, 2] = 0.032
    assert policy._pull_path("item") is None


def test_orange_centroid_avoids_wooden_rim():
    image = blocks()
    y, x = np.indices(image.shape[:2])
    fruit = (x - 368) ** 2 + (y - 406) ** 2 < 35**2
    image[fruit] = (229, 153, 43)
    image[100:240, 700:1010] = (212, 140, 61)
    # A highlight should not change the centre of the grasp.
    image[396:400, 370:383] = 230
    xy, _ = Table(image).locate("orange")
    assert xy == pytest.approx(table_xy(368, 406, 0.065), abs=0.001)


def test_bottle_grasp_turns_away_from_rim(monkeypatch):
    image = blocks()
    image[297:323, 779:801] = (211, 30, 23)
    monkeypatch.setattr(Table, "circles", lambda *_: [(790, 310, 17)])
    xy, yaw = Table(image).locate("bbq")
    assert yaw == 0.0
    image[235:268, 775:805] = (168, 26, 19)
    new_xy, new_yaw = Table(image).locate("bbq")
    assert new_xy == xy
    assert new_yaw == pytest.approx(np.pi / 2)


def test_banana_and_cube_use_separate_parts_of_bowl(monkeypatch):
    targets = {"banana": ((0.34, 0.08), -0.44), "cube": ((0.40, -0.16), 0.07)}
    centre = np.array([0.68, -0.26])
    monkeypatch.setattr(Table, "locate", lambda _, name, i: targets[name])
    monkeypatch.setattr(Table, "destination", lambda _, name: centre)
    jobs = plan("banana_then_rubiks_cube", blocks())
    drops = np.array([j.place[:2] for j in jobs])
    np.testing.assert_allclose(drops.mean(0), centre)
    assert np.linalg.norm(drops[1] - drops[0]) > 0.06
    assert len(route(jobs)) == 2


def test_tall_box_approach_follows_tilted_wrist():
    policy = ReBotOracle(scene())
    policy.bus = 1
    policy._current = pose(1, LAYOUT.rest)
    point = np.array([0.67, -0.22, 0.18])
    hover = policy._wp([*point[:2], 0.27], yaw=0.0)
    (above,) = policy._approach(hover, 0, None, "grasp", point)
    delta = above.target[:2] - point[:2]
    assert delta[0] < 0 and delta[1] < 0
    assert above.target[2] == hover.target[2]
    assert next(policy._approach(hover, 0, None, "place", point)) is hover
    assert next(policy._approach(hover, 0, None, "grasp", point * 0.5)) is hover


def test_condiment_order_and_drop_spacing(monkeypatch):
    image = blocks()
    image[280:300, 225:245] = image[360:380, 895:915] = (210, 41, 27)
    caps = [(235, 290, 20), (905, 370, 20)]
    monkeypatch.setattr(Table, "circles", lambda *_: caps)
    table = Table(image)
    before = [table.locate("bbq", i) for i in (0, 1)]
    caps.reverse()
    assert before == [table.locate("bbq", i) for i in (0, 1)]
    assert before[0][0][1] < 0 < before[1][0][1]

    centre = (0.46, -0.11)
    monkeypatch.setattr(Table, "bin_pose", lambda *_: (centre, np.array([1.0, 0.0])))
    monkeypatch.setattr(Table, "locate", lambda _, name, i: before[i])
    jobs = plan("condiments_in_bin", image)
    drops = np.array([j.place[:2] for j in jobs])
    distances = np.linalg.norm(drops[:, None] - drops[None, :], axis=2)
    assert np.min(distances[np.triu_indices(4, 1)]) > 0.09
    assert np.all(np.abs(drops - centre) < [0.15, 0.09])
    assert jobs[1].pick[2] < jobs[1].place[2] < jobs[1].pick[2] + 0.06


@pytest.mark.parametrize("kd", [1.0, 3.0])
def test_gripper_damping_does_not_reverse_velocity_in_one_step(kd):
    from mrrobo.rebot.arena import ARMATURE, DT, FINGER_MASS, TRAVEL, finger_force

    # The safety hold uses kp=20, kd=1. At 240 Hz the old explicit
    # damper reversed a sliding pad's velocity and increased its energy.
    cmd = Control(0.8, kp=20, kd=kd)
    for direction in (-1, 1):
        velocity = direction * 8.0
        acceleration = finger_force(cmd, cmd.position, velocity) / (FINGER_MASS + ARMATURE)
        assert 0 <= (velocity + DT * acceleration / TRAVEL) / velocity < 1


def test_gripper_hold_settles_with_bounded_torque():
    from mrrobo.rebot.arena import ARMATURE, DT, FINGER_MASS, TRAVEL, finger_force
    from mrrobo.rigd.protocol import MODELS

    cmd = Control(0.8, kp=20, kd=1)
    q, v = 0.65, -10.54  # second trial at the start of the hold
    for _ in range(160):
        force = finger_force(cmd, q, v)
        assert abs(force * 2 * TRAVEL) <= MODELS[7].torque
        v += DT * force / ((FINGER_MASS + ARMATURE) * TRAVEL)
        q += DT * v
        assert 0 <= q <= 1
    assert q == pytest.approx(0.8, abs=1e-4)
    assert abs(v) < 0.001


def test_mjpeg_harbor_devices(tmp_path):
    generate(tmp_path, "rig-sim", droid_scene=scene(), mjpeg_devices=True)
    env = tmp_path / "environment"
    cfg = yaml.safe_load((env / "docker-compose.yaml").read_text())
    main, rig = (cfg["services"][name] for name in ("main", "rig"))
    assert "devices" not in main and main["volumes"] == ["cameras:/cameras:ro"]
    assert main["environment"]["RIG_MJPEG_DEVICES"] == "1"
    assert "cameras:/cameras" in rig["volumes"]
    assert "--camera-dir /cameras --mjpeg-devices" in " ".join(rig["command"])
    assert "RIG_CAM_TOP" not in str(cfg)
    assert "--camera-dir /cameras" in (tmp_path / "solution/solve.sh").read_text()
    assert "MJPEG pipes" in (env / "AGENTS.md").read_text()
    with pytest.raises(ValueError, match="simulation-only"):
        generate(tmp_path, "rig-real", mjpeg_devices=True)
