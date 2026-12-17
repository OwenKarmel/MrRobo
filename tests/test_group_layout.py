import json
from types import SimpleNamespace

from mrrobo.embodiments.embodiment import (
    LAYOUT_BLOCK,
    cached_layouts,
    layout_cache_name,
    layout_cache_path,
)
from mrrobo.embodiments.group_layout import validated_layout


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
