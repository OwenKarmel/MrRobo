"""Per-frame poses and body-local geometry must give identical grader inputs."""

from collections import Counter
from types import SimpleNamespace

import numpy as np
import pytest

from mrrobo.embodiments import geometry as geo
from mrrobo.embodiments.embodiment import ArenaEmbodiment, _Surface
from mrrobo.embodiments.grasp import footprint
from mrrobo.embodiments.scene_spec import Goal


def test_live_object_and_destination_poses():
    sim = ArenaEmbodiment.__new__(ArenaEmbodiment)
    sim.spec = SimpleNamespace(goals=[Goal("full", "bin"), Goal("empty", "bin"), Goal("loose")])
    samples = np.random.default_rng(49).normal(size=(13001, 3))
    lo, hi = samples.min(axis=0), samples.max(axis=0)
    sim._surfaces = {"full": _Surface(samples, lo, hi), "empty": None, "loose": None, "bin": None}
    sim._gripper_closed = True
    sim._tcp_pose_r = lambda: (np.zeros(3), np.array([0., 0., 0., 1.]))
    sim._finger_opening = lambda: 0.035
    reads = Counter()
    quat = np.array([.25, -.25, -.25, .5])
    quat /= np.linalg.norm(quat)

    def pose(name):
        reads[name] += 1
        return position.copy(), quat.copy(), 0.8

    sim._entity_pose_r = pose
    for frame in (1, 2):
        position = frame * np.array([-.25, .01, .4])
        state = sim._world_state()
        assert reads == dict.fromkeys(("full", "empty", "loose", "bin"), frame)
        assert set(state.object_boxes) == set(state.object_points) == {"full"}
        np.testing.assert_array_equal(state.objects["empty"], position)
        np.testing.assert_array_equal(state.destinations["bin"], position)
        np.testing.assert_array_equal(state.objects["full"], geo.Box(position, quat, lo, hi).center())
        np.testing.assert_array_equal(state.object_points["full"], position + samples @ geo.quat_to_matrix(quat).T)
        assert state.object_speeds["loose"] == 0.8
        state.object_boxes["full"].lo[:] = 99
        np.testing.assert_array_equal(sim._surfaces["full"].lo, samples.min(axis=0))


def test_distinct_prim_for_same_destination():
    sim = ArenaEmbodiment.__new__(ArenaEmbodiment)
    sim.spec = SimpleNamespace(goals=[Goal("a", "cabinet", "/upper"), Goal("b", "cabinet", "/lower")])
    sim._surfaces = {"a": None, "b": None}
    sim._gripper_closed = False
    sim._tcp_pose_r = lambda: (np.zeros(3), np.zeros(4))
    sim._finger_opening = lambda: 0.04
    sim._entity_pose_r = lambda name: (*sim._tcp_pose_r(), 0.)
    seen = []

    def destination(goal):
        seen.append(goal.destination_prim)
        return np.full(3, len(seen))

    sim._destination_pos_r = destination
    np.testing.assert_array_equal(sim._world_state().destinations["cabinet"], np.full(3, 2))
    assert seen == ["/upper", "/lower"]


@pytest.mark.parametrize("dtype", (np.float32, np.float64))
def test_footprint_on_strided_geometry(dtype):
    points = np.random.default_rng(3).normal(size=(30001, 5)).astype(dtype)[:, :3]
    lo, hi = points.astype(np.float64).min(axis=0), points.astype(np.float64).max(axis=0)
    xy, top = footprint(points)
    np.testing.assert_array_equal(xy, 0.5 * (lo[:2] + hi[:2]))
    assert top == hi[2]
