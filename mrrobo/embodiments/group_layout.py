"""Reuse an existing, validated DROID layout for the temporary construction pose."""

from __future__ import annotations

import json
from contextlib import contextmanager
from dataclasses import dataclass

from mrrobo.embodiments.embodiment import (
    LAYOUT_BLOCK,
    layout_cache_name,
    layout_cache_path,
)


def validated_layout(spec, names, seed):
    """Read an atomically published block. Never consume a fallback or a partial block."""
    block, index = divmod(seed, LAYOUT_BLOCK)
    path = layout_cache_path(layout_cache_name(spec, names, block))
    if not path.is_file():
        return None
    rows = json.loads(path.read_text())
    if len(rows) != LAYOUT_BLOCK or not all(row.get("valid") is True for row in rows):
        return None
    return rows[index]


@dataclass
class Construction:
    block: int | None = None


@contextmanager
def cached_construction(spec, seed):
    """The pinned Arena builder otherwise solves a second, discarded set of placements.

    Kit constructs the scene synchronously on its owner thread. Scope the factory
    override to that call. Real resets still use the scalar worker's seed-to-layout
    mapping and the normal Arena reset event. A cache miss uses the original solver.
    """
    from isaaclab_arena.environments import relation_solver_interface as interface
    from isaaclab_arena.relations.placement_result import PlacementResult
    from isaaclab_arena.relations.pooled_object_placer import EnvLayoutPool
    from isaaclab_arena.relations.validation.types import PlacementValidationResults

    build = Construction()
    original = interface.PooledObjectPlacer

    class ConstructionPool(original):
        initial = True

        def _solve_and_store(self, num_layouts):
            if not self.initial:
                return super()._solve_and_store(num_layouts)
            self.initial = False
            assets = {a.name: a for a in self.objects}
            row = validated_layout(spec, assets, seed)
            if row is None:
                return super()._solve_and_store(num_layouts)
            result = PlacementResult(
                validation_results=PlacementValidationResults({"cached": row["valid"]}),
                final_loss=0.0,
                attempts=1,
                positions={assets[n]: tuple(xyz) for n, xyz in row["positions"].items()},
                orientations={assets[n]: yaw for n, yaw in row["orientations"].items()},
            )
            self._env_pools = [EnvLayoutPool([result, result]) for _ in range(self.num_envs)]
            build.block = seed // LAYOUT_BLOCK

    interface.PooledObjectPlacer = ConstructionPool
    try:
        yield build
    finally:
        interface.PooledObjectPlacer = original
