"""Re-run the subtask grader offline on per-step state logs (``MRROBO_STATE_LOG``).

    python -m mrrobo.eval.relabel <state log dir or files...> [--json out.json]

The embodiment writes one log per episode: a header with each goal object's local surface points,
then the hand pose, finger opening, gripper command and object poses at every control step. This
rebuilds each :class:`~mrrobo.embodiments.predicates.WorldState`, runs a fresh
:class:`~mrrobo.embodiments.predicates.SubtaskTracker` over the episode, and reports the latched
flags next to the ones the live grader logged, plus, for steps where the gripper was closed near the
goal object, how close the strict grasp test came (object points between the pads, and how far the
nearest points sat from each pad), so thresholds can be checked against real episodes.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np

from mrrobo.embodiments import geometry as geo
from mrrobo.embodiments.predicates import (
    PAD_HALF_LENGTH,
    PAD_HALF_WIDTH,
    PAD_REACH,
    SubtaskTracker,
    WorldState,
    is_nearby,
)
from mrrobo.embodiments.scene_spec import Goal, SceneSpec

FLAGS = ("nearby", "grasp", "lift", "transport")


def _states(header: dict[str, Any], rows: list[dict[str, Any]]):
    local = {k: None if v is None else np.asarray(v) for k, v in header["local_points"].items()}
    for row in rows:
        objects, boxes, points = {}, {}, {}
        for name, (pos, quat) in row["objects"].items():
            pos, quat = np.asarray(pos), np.asarray(quat)
            if local.get(name) is not None:
                box = geo.Box(pos, quat, local[name].min(axis=0), local[name].max(axis=0))
                boxes[name], objects[name] = box, box.center()
                points[name] = pos + local[name] @ geo.quat_to_matrix(quat).T
            else:
                objects[name] = pos
        yield row, WorldState(
            tcp=np.asarray(row["tcp"]), gripper_closed=row["closed"], finger_opening=row["opening"],
            objects=objects, object_speeds=row.get("speeds", {}),
            destinations={k: np.asarray(v) for k, v in row.get("dests", {}).items()},
            object_boxes=boxes, tcp_quat=np.asarray(row["tcp_quat"]), object_points=points)


def _pad_report(state: WorldState, obj: str) -> dict[str, float] | None:
    """How the strict test saw one closed-near step: object points between the pads and the gap
    from each pad to the nearest of them (0 when the object reaches the pad)."""
    points = state.object_points.get(obj)
    if points is None:
        return None
    local = (points - state.tcp) @ geo.quat_to_matrix(state.tcp_quat)
    half = 0.5 * state.finger_opening
    band = local[(np.abs(local[:, 0]) <= PAD_HALF_WIDTH) & (np.abs(local[:, 2]) <= PAD_HALF_LENGTH)]
    inside = band[np.abs(band[:, 1]) <= half + PAD_REACH]
    if len(inside) == 0:
        return {"between": 0, "opening": round(state.finger_opening, 4), "gap_neg": None, "gap_pos": None}
    return {"between": int(len(inside)), "opening": round(state.finger_opening, 4),
            "gap_neg": round(max(0.0, float(inside[:, 1].min()) + half), 4),
            "gap_pos": round(max(0.0, half - float(inside[:, 1].max())), 4)}


def relabel(path: Path) -> dict[str, Any]:
    lines = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    header, rows = lines[0], lines[1:]
    assert header.get("kind") == "header", path
    goals = tuple(Goal(o, d) for o, d in header["goals"])
    spec = SceneSpec(task_name=header["task"], instruction="", arena_env="", arena_args=(), goals=goals,
                     lift_height=header["lift_height"], dest_radius=header["dest_radius"])
    tracker = SubtaskTracker(spec)
    flags: dict[str, bool] = {}
    closest: dict[str, Any] | None = None
    previous = None
    for i, (row, state) in enumerate(_states(header, rows)):
        if i == 0:
            tracker.start(state)
            previous = state.finger_opening
            continue
        obj = spec.goals[min(tracker.goal_index, len(spec.goals) - 1)].object
        if is_nearby(state, obj, previous):
            report = _pad_report(state, obj)
            if report is not None:
                # Rank by the larger pad gap (smaller is closer to a grasp); no points between the pads ranks last.
                score = -max(report["gap_neg"], report["gap_pos"]) if report["between"] else -1.0
                if closest is None or score > closest["_score"]:
                    closest = {**report, "t": row["t"], "_score": score}
        previous = state.finger_opening
        flags = tracker.update(state)
    logged = rows[-1]["flags"] if rows else {}
    if closest is not None:
        closest.pop("_score", None)
    return {"file": path.name, "task": header["task"], "seed": header["seed"], "steps": len(rows),
            "relabeled": {k: bool(flags.get(k)) for k in FLAGS},
            "logged": {k: bool(logged.get(k)) for k in FLAGS if k in logged}, "closest_strict": closest}


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("paths", nargs="+")
    parser.add_argument("--json")
    args = parser.parse_args(argv)
    files = sorted(f for p in map(Path, args.paths) for f in (p.glob("*.jsonl") if p.is_dir() else [p]))
    results = [relabel(f) for f in files]
    for r in results:
        rl = "".join(k[0].upper() if r["relabeled"][k] else "." for k in FLAGS)
        print(f"{r['task']:34} s{r['seed']:<6} {rl}  closest strict: {r['closest_strict']}")
    totals = {k: sum(r["relabeled"][k] for r in results) for k in FLAGS}
    print(f"{len(results)} episodes: " + ", ".join(f"{k} {v}" for k, v in totals.items()))
    if args.json:
        Path(args.json).write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
