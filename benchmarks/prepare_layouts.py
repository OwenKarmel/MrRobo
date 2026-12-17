"""Generate stock Arena layout blocks for the actual train schedule, once per task.

Run from the repository root in the worker environment. All workers need the
same MRROBO_LAYOUT_CACHE. This performs placement and IK validation only.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import time
import traceback
from pathlib import Path

from mrrobo.config import load_config
from mrrobo.embodiments.embodiment import (
    LAYOUT_BLOCK,
    ArenaEmbodiment,
    layout_cache_name,
    layout_cache_path,
)
from mrrobo.embodiments.group_layout import validated_layout
from mrrobo.embodiments.scene_spec import SceneSpec


def required(rows, start, stop, spares, shard=0, shards=1):
    """Match the 1-based plan and the trainer's 0-based resume counter."""
    if not (0 <= shard < shards and 0 <= start < stop):
        raise ValueError("Invalid shard or step range")
    blocks = {}
    for row in rows:
        if row.get("spare"):
            if not spares:
                continue
        elif not start < row["step"] <= stop:
            continue
        if row["seed"] < 0 or Path(row["task"]).name != row["task"] or row["task"] in ("", ".."):
            raise ValueError("Invalid schedule row")
        blocks.setdefault(row["task"], set()).add(row["seed"] // LAYOUT_BLOCK)
    return {name: sorted(blocks[name]) for name in sorted(blocks)[shard::shards]}


def prepare(sim, spec, blocks):
    sim.set_scene(spec)
    env = sim._ensure_env()
    from isaaclab_arena.relations.runtime.placement_events import get_placement_pool

    pool = get_placement_pool(env)
    if pool is None or pool.num_envs != 1:
        raise RuntimeError(f"Expected a scalar stock placement pool for {spec.task_name}")
    names = [a.name for a in pool.objects]
    for block in blocks:
        seed = block * LAYOUT_BLOCK
        path = layout_cache_path(layout_cache_name(spec, names, block))
        existed = path.is_file()
        sim._seed_layout(env, seed)
        if validated_layout(spec, names, seed) is None:
            raise RuntimeError(f"Incomplete or fallback placements in {path}")
        print(
            "LAYOUT",
            json.dumps({"path": str(path), "hit": existed, "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}),
            flush=True,
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    parser.add_argument("--shards", type=int, default=1)
    parser.add_argument("--shard", type=int, default=0)
    parser.add_argument("--include-spares", action="store_true")
    parser.add_argument("--list", action="store_true", help="print the selected blocks without starting Isaac")
    args = parser.parse_args()
    cfg = load_config(args.config)
    if not cfg.train.schedule:
        parser.error("Generate the train.schedule with mrrobo droid plan first")
    rows = json.loads(Path(cfg.train.schedule).read_text())["rows"]
    blocks = required(rows, cfg.train.start_step, cfg.train.steps, args.include_spares, args.shard, args.shards)
    print(json.dumps(blocks), flush=True)
    if args.list or not blocks:
        return
    start = time.monotonic()
    sim = ArenaEmbodiment(Path(cfg.tasks_dir) / next(iter(blocks)))
    try:
        for name, indices in blocks.items():
            prepare(sim, SceneSpec.load(Path(cfg.tasks_dir) / name), indices)
        print("Prepared", sum(map(len, blocks.values())), "blocks in", time.monotonic() - start, "s", flush=True)
    except BaseException:
        traceback.print_exc()
        raise
    finally:
        sim.close()


if __name__ == "__main__":
    main()
