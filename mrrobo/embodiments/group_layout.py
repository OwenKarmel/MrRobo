"""Preserve Arena's construction draw separately from the seeded reset block."""

from __future__ import annotations

import json
import math
from contextlib import contextmanager
from dataclasses import dataclass

from mrrobo.embodiments.embodiment import (
    LAYOUT_BLOCK,
    cached_layouts,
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


def _construction_key(spec, names, width):
    # This is a single construction draw, independent of the rollout seed.
    # Include the clone count because Arena solves a pool for the whole scene.
    return "construction-v1/" + layout_cache_name(spec, names, width)


def _valid_pose(row, names):
    def finite(value):
        return type(value) in (int, float) and math.isfinite(value)

    if not isinstance(row, dict) or row.get("valid") is not True:
        return False
    pos, rot = row.get("positions"), row.get("orientations")
    if not isinstance(pos, dict) or not isinstance(rot, dict) or not pos:
        return False
    if not (pos.keys() | rot.keys()) <= set(names):
        return False
    return all(
        isinstance(xyz, (tuple, list)) and len(xyz) == 3 and all(finite(v) for v in xyz)
        for xyz in pos.values()
    ) and all(finite(v) for v in rot.values())


def construction_pose(spec, names, width):
    path = layout_cache_path(_construction_key(spec, names, width))
    if not path.is_file():
        return None
    rows = json.loads(path.read_text())
    if not isinstance(rows, list) or len(rows) != 1 or not _valid_pose(rows[0], names):
        raise ValueError(f"Invalid construction pose at {path}")
    return rows[0]


def _record_pose(spec, names, width, result, *, reference):
    row = {
        "positions": {a.name: [float(v) for v in xyz] for a, xyz in result.positions.items()},
        "orientations": {a.name: float(yaw) for a, yaw in result.orientations.items()},
        "valid": bool(result.success),
    }
    if not _valid_pose(row, names):
        if reference:
            raise ValueError(f"Cannot record an invalid placement for {spec.task_name}")
        return
    key = _construction_key(spec, names, width)
    stored = cached_layouts(key, lambda: [row])
    if reference and stored != [row]:
        raise ValueError(f"Another construction draw exists at {layout_cache_path(key)}. Use a fresh cache.")


@dataclass
class Construction:
    block: int | None = None


def _prepare_bounds(objects, orientations):
    """Keep Arena's first collision-bounds transform even when reusing a validated placement.

    Rotated boxes can make the first call to Lab's TorchScript quaternion
    product run on the CPU. Skipping it changes how TorchScript fuses later
    GPU controller math, which can change a grasp after a long trajectory.
    Use the same geometry code without sampling a second layout or touching
    the process-wide JIT settings.
    """
    from isaaclab_arena.relations.geometry.bounding_box_helpers import (
        build_per_env_bounding_boxes,
        rotate_candidate_bboxes,
    )

    bounds = build_per_env_bounding_boxes(objects, 1).get_bounding_boxes_for_env_id(0)
    rotate_candidate_bboxes(objects, bounds, [orientations])


@contextmanager
def cached_construction(spec, seed=None, *, require_fresh=False):
    """Capture a stock construction draw or reuse it with a complete seeded block.

    Kit constructs the scene synchronously on its owner thread. Scope the factory
    override to that call. Although reset overwrites every pose, the original
    construction can affect the first contact manifold. Never substitute one
    of the seeded poses for that draw. Passing no seed records an unmodified
    stock reference. On a miss Arena runs its normal solver at its normal width.
    """
    from isaaclab_arena.environments import relation_solver_interface as interface
    from isaaclab_arena.relations.placement_result import PlacementResult
    from isaaclab_arena.relations.pooled_object_placer import EnvLayoutPool
    from isaaclab_arena.relations.validation.types import PlacementValidationResults

    build = Construction()
    original = interface.PooledObjectPlacer

    class ConstructionPool(original):
        initial = True
        recording = False

        def sample_with_replacement(self, count):
            draws = super().sample_with_replacement(count)
            if self.recording and count == 1:
                self.recording = False
                names = [a.name for a in self.objects]
                _record_pose(spec, names, self.num_envs, draws[0], reference=require_fresh)
            return draws

        def _solve_and_store(self, num_layouts):
            if not self.initial:
                return super()._solve_and_store(num_layouts)
            self.initial = False
            assets = {a.name: a for a in self.objects}
            row = construction_pose(spec, assets, self.num_envs) if seed is not None else None
            if row is None or validated_layout(spec, assets, seed) is None:
                self.recording = row is None
                return super()._solve_and_store(num_layouts)
            orientations = {assets[n]: yaw for n, yaw in row["orientations"].items()}
            _prepare_bounds(self.objects, orientations)
            result = PlacementResult(
                validation_results=PlacementValidationResults({"cached": row["valid"]}),
                final_loss=0.0,
                attempts=1,
                positions={assets[n]: tuple(xyz) for n, xyz in row["positions"].items()},
                orientations=orientations,
            )
            self._env_pools = [EnvLayoutPool([result, result]) for _ in range(self.num_envs)]
            build.block = seed // LAYOUT_BLOCK

    interface.PooledObjectPlacer = ConstructionPool
    try:
        yield build
    finally:
        interface.PooledObjectPlacer = original
