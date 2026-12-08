"""Graded credit for getting closer: scored at the last close and release, log distance, never by sweeping."""
from types import SimpleNamespace as NS

import numpy as np
import pytest

from mrrobo.embodiments.progress import CLOSE_STEPS, ProgressTracker, closeness
from mrrobo.reward import EpisodeOutcome, episode_reward

GOAL = NS(object="a", destination="bin")
SPEC = NS(goals=(GOAL,), lift_height=0.06, dest_radius=0.07)


def state(tcp, closed, obj=(0.5, 0.0, 0.02)):
    return NS(tcp=np.array(tcp, float), gripper_closed=closed, objects={"a": np.array(obj, float)}, object_points={},
              destinations={"bin": np.array([0.5, 0.4, 0.1])})


def subtasks(**flags):
    return NS(flags={**dict.fromkeys(("nearby", "grasp", "lift", "transport"), False), **flags}, placed=[False])


def test_closeness_halving_is_worth_the_same():
    assert closeness(0.32, 0.4, 0.02) == 0 and closeness(0.32, 0.01, 0.02) == 1
    assert [closeness(0.32, d, 0.02) for d in (0.16, 0.08, 0.04)] == pytest.approx([0.25, 0.5, 0.75])


def test_reach_is_read_at_the_last_close_not_the_nearest_pass():
    p = ProgressTracker(SPEC)
    p.start(state([0.5, -0.32, 0.02], False))
    assert p.update(state([0.5, 0.0, 0.02], False), subtasks())["reach"] == 0  # passing over with an open hand
    for _ in range(CLOSE_STEPS + 3):
        out = p.update(state([0.5, -0.08, 0.02], True), subtasks())
    assert out["reach"] == pytest.approx(0.5)
    assert p.update(state([0.5, 0.0, 0.02], True), subtasks())["reach"] == pytest.approx(0.5)  # dragging the closed hand
    p.update(state([0.5, 0.0, 0.02], False), subtasks())
    assert p.update(state([0.5, -0.16, 0.02], True), subtasks())["reach"] == pytest.approx(0.25)  # a worse last close
    assert p.update(state([0.5, -0.16, 0.02], True), subtasks(nearby=True))["reach"] == 1


def test_carry_needs_a_lift_and_a_release():
    p = ProgressTracker(SPEC)
    p.start(state([0.5, 0.0, 0.02], False))
    p.update(state([0.5, 0.2, 0.02], True, (0.5, 0.2, 0.02)), subtasks())
    assert p.update(state([0.5, 0.2, 0.02], False, (0.5, 0.2, 0.02)), subtasks())["carry"] == 0  # pushed along the table
    p.update(state([0.5, 0.2, 0.12], True, (0.5, 0.2, 0.12)), subtasks())
    out = p.update(state([0.5, 0.2, 0.12], False, (0.5, 0.2, 0.12)), subtasks())
    assert out["carry"] == pytest.approx(np.log(2) / np.log(0.4 / 0.07), abs=1e-3)


def test_closer_reward_adds_up():
    kw = dict(scene_id="s", seed=0, success=False, grasp=False, lift=False, transport=False, llm_calls=9,
              malformed_calls=2, status="scored")
    assert episode_reward(EpisodeOutcome(**kw, reach=0.5), "closer", 0.02) == pytest.approx(0.05 - 0.04)
    full = EpisodeOutcome(**{**kw, "grasp": True, "lift": True, "transport": True, "malformed_calls": 0},
                          nearby=True, reach=1.0, carry=1.0)
    assert episode_reward(full, "closer") == pytest.approx(0.5) and full.partial_score == pytest.approx(0.4)
    assert EpisodeOutcome.from_json(full.to_json()) == full
