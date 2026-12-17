import json
from dataclasses import dataclass
from types import SimpleNamespace

import pytest

from mrrobo.embodiments.embodiment import (
    LAYOUT_BLOCK,
    cached_layouts,
    layout_cache_name,
    layout_cache_path,
)
from mrrobo.embodiments.group_layout import (
    _record_pose,
    _valid_pose,
    construction_pose,
    validated_layout,
)


@dataclass(frozen=True)
class Asset:
    name: str


def test_construction_draw_is_distinct_from_layout_block_and_scoped_to_width(tmp_path, monkeypatch):
    monkeypatch.setenv("MRROBO_LAYOUT_CACHE", str(tmp_path))
    spec = SimpleNamespace(arena_env="arena", arena_args=(), embodiment="arm", task_name="droid")
    cup = Asset("cup")
    assets = ["cup", "table"]
    choice = SimpleNamespace(positions={cup: (1, 2, 3)}, orientations={cup: 1.5}, success=True)
    assert construction_pose(spec, assets, 8) is None
    _record_pose(spec, assets, 8, choice, reference=True)
    draw = construction_pose(spec, sorted(assets, reverse=True), 8)
    assert draw == {"positions": {"cup": [1, 2, 3]}, "orientations": {"cup": 1.5}, "valid": True}
    assert validated_layout(spec, assets, 8 * LAYOUT_BLOCK) is None
    assert construction_pose(spec, assets, 1) is None
    assert construction_pose(spec, ["cup"], 8) is None
    # An unrelated worker may already have solved its own pool. The original
    # file remains immutable and comparisons fail if their draws differ.
    choice.positions[cup] = (4, 5, 6)
    _record_pose(spec, assets, 8, choice, reference=False)
    with pytest.raises(ValueError, match="Another construction draw"):
        _record_pose(spec, assets, 8, choice, reference=True)
    assert construction_pose(spec, assets, 8) == draw
    choice.success = False
    _record_pose(spec, assets, 1, choice, reference=False)
    assert construction_pose(spec, assets, 1) is None
    with pytest.raises(ValueError, match="invalid placement"):
        _record_pose(spec, assets, 1, choice, reference=True)


@pytest.mark.parametrize(
    "pos", [{}, {"cup": [0, 1]}, {"cup": [0, 1, float("nan")]}, {"cup": [1, "2", 3]}, {"can": [1, 2, 3]}]
)
def test_reject_corrupt_construction(pos):
    assert not _valid_pose({"positions": pos, "orientations": {}, "valid": True}, ["cup"])


def test_construction_uses_only_complete_valid_seed_blocks(tmp_path, monkeypatch):
    monkeypatch.setenv("MRROBO_LAYOUT_CACHE", str(tmp_path))
    spec = SimpleNamespace(arena_env="arena", arena_args=(), embodiment="arm", task_name="droid")
    names = ["cup", "box"]
    key = layout_cache_name(spec, names, 4)
    assert key == layout_cache_name(spec, reversed(names), 4)
    assert validated_layout(spec, names, 103) is None
    assert not list(tmp_path.iterdir())
    rows = [{"valid": True, "index": i} for i in range(LAYOUT_BLOCK)]
    assert cached_layouts(key, lambda: rows) == rows
    assert validated_layout(spec, names, 103) == rows[3]
    assert validated_layout(spec, names, 125) is None
    assert validated_layout(spec, names + ["table"], 103) is None
    path = layout_cache_path(key)
    path.write_text(json.dumps(rows[:-1]))
    assert validated_layout(spec, names, 103) is None
    rows[-1]["valid"] = False
    path.write_text(json.dumps(rows))
    assert validated_layout(spec, names, 103) is None


def test_schedule_layout_blocks_respect_resume_spares_and_shards():
    from benchmarks.prepare_layouts import required

    rows = [
        {"task": "old", "step": 20, "seed": 123},
        {"task": "b", "step": 21, "seed": 124},
        {"task": "b", "step": 21, "seed": 125},
        {"task": "a", "step": 21, "seed": 126},
        {"task": "b", "step": 22, "seed": 127},
        {"task": "c", "step": 23, "seed": 130},
        {"task": "backup", "step": 41, "seed": 132, "spare": True},
    ]
    assert required(rows, 20, 22, False) == {"a": [5], "b": [4, 5]}
    assert required(rows, 20, 22, True) == {"a": [5], "b": [4, 5], "backup": [5]}
    assert required(rows, 20, 22, False, 0, 2) == {"a": [5]}
    assert required(rows, 20, 22, False, 1, 2) == {"b": [4, 5]}
