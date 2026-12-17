from pathlib import Path

import numpy as np

from mrrobo.embodiments.embodiment import ArenaEmbodiment
from mrrobo.embodiments.group import Lane
from mrrobo.embodiments.scene_spec import SceneSpec


def test_lane_tracks_the_live_pose_and_replacement_mesh():
    spec = SceneSpec.load(Path("harbor/droid/banana_in_bowl"))
    lane = Lane(spec, 0, None)
    goal = spec.goals[0]
    rng = np.random.default_rng(42)
    name = goal.destination
    lane._local_points[name] = rng.normal(size=(7042, 3))
    for i in range(50):
        q = rng.normal(size=4)
        p = rng.normal(size=3)
        lane.entities[name] = p, q / np.linalg.norm(q), 0.0
        if i == 25:
            lane._local_points[name] = rng.normal(size=(8303, 3))
        for _ in range(2):
            ref = ArenaEmbodiment._box_r(lane, name)
            actual = lane._box_r(name)
            np.testing.assert_array_equal(ref.center(), actual.center())
            np.testing.assert_array_equal(ref.lo, actual.lo)
            np.testing.assert_array_equal(ref.hi, actual.hi)
            np.testing.assert_array_equal(ArenaEmbodiment._destination_pos_r(lane, goal), lane._destination_pos_r(goal))
        cached = lane._destination_pos_r(goal)
        assert lane._destination_pos_r(goal) is cached
        p[0] = np.nextafter(p[0], np.inf)
        changed = lane._destination_pos_r(goal)
        assert changed is not cached
        np.testing.assert_array_equal(ArenaEmbodiment._destination_pos_r(lane, goal), changed)
    lane._local_points[name] = None
    assert lane._box_r(name) is None
    np.testing.assert_array_equal(lane._destination_pos_r(goal), p)
