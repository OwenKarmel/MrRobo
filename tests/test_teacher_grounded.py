"""The teacher's grounded notes and deliberate misses on CPU: the camera projection, the argument
order of the calls, and the miss-then-correct approach with its wrist-image note."""

from __future__ import annotations

import types
from pathlib import Path

import numpy as np
import pytest

from mrrobo.embodiments.geometry import quat_to_matrix
from mrrobo.embodiments.projection import CameraModel, image_direction

K = np.array([[100.0, 0.0, 128.0], [0.0, 100.0, 128.0], [0.0, 0.0, 1.0]])
SCENE = Path(__file__).resolve().parent.parent / "harbor" / "droid" / "banana_in_bowl"


def _down_camera(x=0.5, y=0.0, z=1.0) -> CameraModel:
    """A camera above the table looking straight down; image right = robot -y, image down = robot -x."""
    rot = np.array([[0.0, -1.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 0.0, -1.0]]).T  # columns: right, down, forward
    return CameraModel(K, np.array([x, y, z]), rot, 256, 256)


def test_projection_pinhole_and_pixel_convention():
    cam = CameraModel.from_pose(K, [0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 1.0], 256, 256)  # looks along +z
    uv, depth = cam.project(np.array([[0.1, 0.2, 1.0], [0.0, 0.0, 2.0]]))
    np.testing.assert_allclose(uv, [[138.0, 148.0], [128.0, 128.0]])  # x right, y down from top-left
    np.testing.assert_allclose(depth, [1.0, 2.0])
    assert cam.pixel([0.0, 0.0, -1.0]) is None  # behind the camera
    assert cam.pixel([2.0, 0.0, 1.0]) is None  # outside the image
    assert cam.pixel([-1.28, -1.28, 1.0]) == (0, 0)


def test_projection_rotation_and_json_round_trip():
    cam = _down_camera()
    assert cam.pixel([0.5, -0.1, 0.0]) == (138, 128)  # robot -y is image right
    assert cam.pixel([0.4, 0.0, 0.0]) == (128, 138)  # robot -x (towards the base) is image down
    again = CameraModel.from_json(cam.to_json())
    assert again.pixel([0.55, 0.05, 0.2]) == cam.pixel([0.55, 0.05, 0.2])
    # a quaternion pose gives the same matrix as quat_to_matrix
    q = np.array([0.2, -0.3, 0.1, 0.9]) / np.linalg.norm([0.2, -0.3, 0.1, 0.9])
    posed = CameraModel.from_pose(K, [0.1, 0.2, 0.3], q, 256, 256)
    p = np.array([0.4, -0.2, 1.5])
    expected = quat_to_matrix(q).T @ (p - [0.1, 0.2, 0.3])
    np.testing.assert_allclose(posed.to_camera(p), expected)


def test_image_direction_words():
    cam = _down_camera()
    ref = np.array([0.5, 0.0, 0.0])
    assert image_direction(cam, [0.5, 0.03, 0.0], ref)[0] == "left of"  # robot +y: image left
    assert image_direction(cam, [0.5, -0.03, 0.0], ref)[0] == "right of"
    assert image_direction(cam, [0.53, 0.0, 0.0], ref)[0] == "above"  # away from the base: image up
    assert image_direction(cam, [0.47, 0.0, 0.0], ref)[0] == "below"
    assert image_direction(cam, [0.53, 0.03, 0.0], ref)[0] == "above and left of"
    assert image_direction(cam, ref, ref) is None


def test_correction_note_reads_the_miss_off_the_wrist_image():
    from mrrobo.train.teacher import correction_note

    goal = types.SimpleNamespace(object="banana", destination="bowl")
    wrist = _down_camera(0.5, 0.0, 0.4)
    note = correction_note("grasp", goal, wrist, np.array([0.5, 0.03, 0.02]), np.array([0.5, 0.0]),
                           np.array([0.5, 0.03]))
    assert note == "In the wrist image the banana is left of the fingers by about 3 cm; adjust y +0.03."
    note = correction_note("place", goal, wrist, np.array([0.48, 0.0, 0.05]), np.array([0.5, 0.0]),
                           np.array([0.48, 0.0]))
    assert note == "In the wrist image the bowl is below the spot under the banana by about 2 cm; adjust x -0.02."
    assert "adjust x -0.02" in correction_note("place", goal, None, np.zeros(3), np.array([0.5, 0.0]),
                                               np.array([0.48, 0.0]))


def test_miss_offset_is_seeded_and_in_range():
    from mrrobo.train.teacher import miss_offset

    a = miss_offset(7, 0, "grasp", 0, 0.02, 0.05)
    assert np.array_equal(a, miss_offset(7, 0, "grasp", 0, 0.02, 0.05))
    assert not np.array_equal(a, miss_offset(8, 0, "grasp", 0, 0.02, 0.05))
    assert not np.array_equal(a, miss_offset(7, 0, "place", 0, 0.02, 0.05))
    assert not np.array_equal(a, miss_offset(7, 0, "grasp", 0, 0.02, 0.05, task="droid-banana_in_bowl"))
    norms = [np.linalg.norm(miss_offset(s, 0, "grasp", 0, 0.02, 0.05)) for s in range(200)]
    assert 0.02 <= min(norms) and max(norms) <= 0.05


def test_teacher_options_from_config():
    from mrrobo.config import DemosConfig
    from mrrobo.train.teacher import TeacherOptions

    assert DemosConfig().teacher_options() == {}  # the original demonstrations: no options sent
    cfg = DemosConfig(grounded_notes=True, note_first=True, approach_error=(0.02, 0.05), correct_place=True)
    opts = TeacherOptions.from_json({**cfg.teacher_options(), "seed": 3})
    assert opts == TeacherOptions(grounded_notes=True, note_first=True, approach_error=(0.02, 0.05),
                                  correct_place=True, seed=3)


class _Script:
    """Stands in for the oracle: a fixed list of waypoints, then done."""

    def __init__(self, wps):
        self.wps, self.goal, self.last_wp = list(wps), types.SimpleNamespace(object="banana", destination="bowl"), None

    def act(self, obs):
        from inspect_robots import Action, ActionChunk, Termination

        if not self.wps:
            return ActionChunk(actions=(), terminal=Termination("done", "oracle script complete"))
        self.last_wp = self.wps.pop(0)
        return ActionChunk(actions=(Action(data=np.asarray(self.last_wp.target, float)),))


def _teacher(options, wps, cameras):
    from mrrobo.train.teacher import OracleTeacher

    teacher = OracleTeacher.__new__(OracleTeacher)
    teacher.queue, teacher.commanded, teacher.options = [], None, options
    teacher.emitted, teacher.said_convention, teacher.budget = 0, False, 15
    teacher.oracle = _Script(wps)
    teacher.observation = types.SimpleNamespace(state={"eef_state": np.array([0.4, 0.0, 0.3, 0.0, 0.0])},
                                                extra={"privileged": {"cameras": cameras}})
    return teacher


def test_call_arguments_put_the_note_first_only_when_asked():
    from mrrobo.embodiments.oracle import Waypoint
    from mrrobo.train.teacher import TeacherOptions

    wps = [Waypoint(np.array([0.5, 0.1, 0.2, 0.3, 0.0]), label="above the grasp"),
           Waypoint(np.array([0.5, 0.1, 0.2, 0.3, 0.0]), hold_s=2.0, label="wait for the tracker")]
    for first, order in ((True, ["note", "targets"]), (False, ["targets", "note"])):
        teacher = _teacher(TeacherOptions(note_first=first), list(wps), {})
        move, sleep = teacher.next_call(), teacher.next_call()
        assert list(move["arguments"]) == order
        assert list(sleep["arguments"]) == [order[0].replace("targets", "seconds"), order[1].replace("targets", "seconds")]


def test_grounded_approach_then_wrist_correction():
    from mrrobo.embodiments.oracle import Waypoint
    from mrrobo.train.teacher import TeacherOptions

    point = np.array([0.5, 0.1, 0.02])
    info = {"kind": "grasp", "point": point}
    coarse = Waypoint(np.array([0.53, 0.08, 0.15, 0.3, 0.0]), label="above the grasp", info={**info, "step": "approach"})
    settle = Waypoint(coarse.target.copy(), hold_s=1.0, label="above the grasp", info={**info, "step": "settle"})
    fine = Waypoint(np.array([0.5, 0.1, 0.15, 0.3, 0.0]), label="above the grasp", info={**info, "step": "correct"})
    scene = _down_camera(0.5, 0.0, 1.0)
    teacher = _teacher(TeacherOptions(grounded_notes=True, note_first=True), [coarse, settle, fine],
                       {"external": scene.to_json(), "wrist": _down_camera(0.53, 0.08, 0.4)})
    first = teacher.next_call()
    u, v = scene.pixel(point)
    assert first["arguments"]["note"] == (
        "Pixels are (x right, y down) from the top-left corner of the 256-px images. "
        f"The banana is at about ({u}, {v}) in the external image, so the hand goes to x≈0.53, y≈0.08; "
        "move above it and turn the fingers across it.")
    assert first["arguments"]["targets"]["x"] == 0.53
    pause = teacher.next_call()
    assert pause["name"] == "sleep" and pause["arguments"] == {
        "note": "The hand is still moving; let it settle over the banana before reading the wrist image.",
        "seconds": 1.0}
    # the hand reached the coarse point: the banana is 3 cm further from the base and 2 cm to the left
    teacher.observation.state["eef_state"] = np.array([0.53, 0.08, 0.15, 0.3, 0.0])
    second = teacher.next_call()
    assert second["name"] == "move_to" and second["arguments"]["targets"] == {"x": 0.5, "y": 0.1}
    assert second["arguments"]["note"] == ("In the wrist image the banana is below and left of the fingers by "
                                           "about 4 cm; adjust x -0.03, y +0.02.")


def test_tracked_oracle_misses_then_corrects_within_budget():
    from mrrobo.embodiments.oracle import Waypoint
    from mrrobo.embodiments.scene_spec import SceneSpec
    from mrrobo.train.teacher import OracleTeacher, TeacherOptions

    pytest.importorskip("inspect_robots")
    spec = SceneSpec.load(SCENE)
    teacher = OracleTeacher(spec, TeacherOptions(approach_error=(0.02, 0.05), seed=5))
    oracle = teacher.oracle
    oracle._current = np.array([0.4, 0.0, 0.3, 0.0, 0.0])
    oracle._obs = types.SimpleNamespace(extra={"privileged": {"table_z": 0.0, "obstacles": [], "completion": [False]}})
    goal = spec.goals[0]
    wp = Waypoint(np.array([0.5, 0.1, 0.15, 0.3, 0.0]), hold_s=0.4, label="above the grasp")
    point = np.array([0.5, 0.1, 0.02])
    coarse, settle, fine = oracle._approach(wp, 0, goal, "grasp", point)
    assert np.array_equal(settle.target, coarse.target) and settle.hold_s == 1.0 and settle.info["step"] == "settle"
    miss = coarse.target[:2] - wp.target[:2]
    assert 0.02 <= np.linalg.norm(miss) <= 0.05 and np.allclose(miss, coarse.info["miss"])
    assert np.array_equal(fine.target, wp.target) and fine.info["step"] == "correct"
    assert coarse.info["step"] == "approach" and coarse.label == fine.label == "above the grasp"
    # the place approach is left alone without correct_place; a retry misses differently
    [place] = oracle._approach(wp, 0, goal, "place", point)
    assert np.array_equal(place.target, wp.target)
    again, _, _ = oracle._approach(wp, 0, goal, "grasp", point)
    assert not np.array_equal(again.target, coarse.target)
    # without the settling pause: miss, correct
    teacher.options = TeacherOptions(approach_error=(0.02, 0.05), seed=5, settle_s=0.0)
    assert [w.info["step"] for w in oracle._approach(wp, 0, goal, "grasp", point)] == ["approach", "correct"]
    # no budget left: a single, exact approach
    teacher.emitted = 10
    [only] = oracle._approach(wp, 0, goal, "grasp", point)
    assert np.array_equal(only.target, wp.target)
    # off by default
    plain = OracleTeacher(spec).oracle
    plain._current, plain._obs = oracle._current, oracle._obs
    [p] = plain._approach(wp, 0, goal, "grasp", point)
    assert np.array_equal(p.target, wp.target) and p.info["step"] == "approach" and p.hold_s == wp.hold_s


def test_chat_template_renders_the_note_before_the_targets():
    transformers = pytest.importorskip("transformers")
    from mrrobo.proxy.render import QwenRenderer

    try:
        processor = transformers.AutoProcessor.from_pretrained("Qwen/Qwen3.5-4B",
                                                               revision="851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a")
    except Exception as exc:  # offline
        pytest.skip(f"processor unavailable: {exc}")
    renderer = QwenRenderer(processor)
    text = renderer.decode(renderer.assistant_call_ids(
        "move_to", {"note": "The banana is at about (141, 97).", "targets": {"x": 0.52, "y": -0.13}}))
    assert text.index("<parameter=note>") < text.index("(141, 97)") < text.index("<parameter=targets>") < text.index("0.52")


def test_relative_note_uses_the_wrist_image_only_when_the_target_shows_there():
    import types

    from mrrobo.embodiments.projection import CameraModel
    from mrrobo.train.teacher import relative_note

    K = np.array([[100.0, 0, 128], [0, 100, 128], [0, 0, 1]])
    down = np.array([[1.0, 0, 0], [0, -1, 0], [0, 0, -1]])  # looking down: image right = +x, image up = +y
    wrist = CameraModel(K, np.array([0.4, 0.0, 0.4]), down, 256, 256)
    scene = CameraModel(K, np.array([0.5, 0.0, 1.0]), down, 256, 256)
    goal = types.SimpleNamespace(object="banana", destination="bowl")
    hand = np.array([0.4, 0.0, 0.3, 0.0, 0.0])
    cams = {"external": scene, "wrist": wrist}
    note = relative_note("grasp", goal, cams, np.array([0.5, 0.0, 0.0]), hand, np.array([0.5, 0.0, 0.1, 0.0, 0.0]))
    assert note == "In the wrist image the banana is right of the spot under the gripper, about 10 cm away; move x +0.10."
    # far down the wrist image, behind the gripper: read it off the scene image
    note = relative_note("grasp", goal, cams, np.array([0.4, -0.3, 0.0]), hand, np.array([0.4, -0.3, 0.1, 1.0, 0.0]))
    assert note.startswith("In the external image the banana is below") and "move y -0.30 and turn" in note


def test_random_views_keep_the_held_out_sector_free():
    from mrrobo.embodiments.cameras import HELD_OUT_AZIMUTH, VIEW_CENTER, random_view

    def azimuths(held_out):
        eyes = [random_view(np.random.default_rng(i), held_out)[0] - VIEW_CENTER for i in range(300)]
        return np.rad2deg([np.arctan2(e[1], e[0]) for e in eyes])

    lo, hi = HELD_OUT_AZIMUTH
    assert not np.any((azimuths(False) > lo) & (azimuths(False) < hi))
    assert np.all((azimuths(True) >= lo) & (azimuths(True) <= hi))
