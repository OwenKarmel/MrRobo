"""Compare stock and grouped traces, ending each comparison before the first auto-reset."""

import argparse
import json
from pathlib import Path

import numpy as np

PHYSICS_FIELDS = ("joint_", "pos_", "vel_", "ang_", "quat_", "force_")


def load(path):
    with np.load(path, allow_pickle=False) as trace:
        return dict(trace)


def first_end(end):
    return np.where(end.any(axis=0), (end != 0).argmax(axis=0), len(end))


def trace_fields(run):
    """Validate every recorded stream, including the tails of unfinished episodes."""
    n = len(run["actions"])
    end = run["end"]
    if (
        end.ndim != 2
        or not end.shape[1]
        or len(end) != n + 1
        or end[0].any()
        or not np.isin(end, (-1, 0, 1)).all()
        or not np.isfinite(run["actions"]).all()
    ):
        raise ValueError("Invalid action or termination trace")
    frames = run["frame_steps"]
    if frames.ndim != 1 or not len(frames) or frames[0] != 0 or np.any(np.diff(frames) <= 0) or frames[-1] > n:
        raise ValueError("Invalid camera timestamps")
    fields = {
        k
        for k in run
        if k.startswith((*PHYSICS_FIELDS, "subtasks_", "progress_", "rgb_", "substep_"))
    }
    if not {"joint_pos", "joint_vel"} <= fields or not any(k.startswith("pos_") for k in fields):
        raise ValueError("Missing robot or object state")
    physics = {k for k in fields if k.startswith(PHYSICS_FIELDS)}
    substeps = {k.removeprefix("substep_") for k in fields if k.startswith("substep_")}
    if substeps and substeps != physics:
        raise ValueError("Missing or unexpected substep fields")
    for k in fields:
        stream = run[k]
        length = len(frames) if k.startswith("rgb_") else n if k.startswith(("subtasks_", "progress_", "substep_")) else n + 1
        if stream.shape[:2] != (length, end.shape[1]):
            raise ValueError(f"Incomplete trace {k}")
        if k.startswith("substep_") and stream.shape[2:] != (8, *run[k.removeprefix("substep_")].shape[2:]):
            raise ValueError(f"Expected eight 120 Hz samples per action for {k}")
        if k.startswith("rgb_") and (stream.ndim != 5 or stream.shape[-1] != 3 or stream.dtype != np.uint8):
            raise ValueError(f"Invalid camera trace {k}")
    return fields


def compare(reference, candidate, *, force_atol=0.0, force_rtol=0.0, record_flat=False):
    if any(v < 0 or not np.isfinite(v) for v in (force_atol, force_rtol)):
        raise ValueError("Force tolerances must be finite and nonnegative")
    ref, test = reference, candidate
    if trace_fields(ref) != trace_fields(test):
        raise ValueError("Recorded state or sensor fields differ")
    for key in ("view", "calls", "status", "success"):
        if key in ref and key in test and not np.array_equal(ref[key], test[key]):
            raise ValueError(f"Episode {key} differs")
    n = min(len(ref["actions"]), len(test["actions"]))
    if not n or not np.array_equal(ref["actions"][:n], test["actions"][:n]):
        raise ValueError("Action sequences differ")
    if any(int(ref[k]) != int(test[k]) for k in ("seed", "trial_seed")):
        raise ValueError("Seeds differ")
    if len(ref["actions"]) != len(test["actions"]):
        shorter = ref if len(ref["actions"]) < len(test["actions"]) else test
        if np.any(first_end(shorter["end"]) == len(shorter["end"])):
            raise ValueError("Incomplete replay")
    width = test["end"].shape[1]
    if ref["end"].shape[1] not in (1, width):
        raise ValueError("Different vector widths")
    if not any(k.startswith("force_") for k in ref):
        raise ValueError("No contact trace")
    if not any(k.startswith("rgb_") for k in ref):
        raise ValueError("No camera trace")
    rows = []
    for i in range(width):
        j = 0 if ref["end"].shape[1] == 1 else i
        a, b = first_end(ref["end"])[j], first_end(test["end"])[i]
        stop = min(a, b)
        if stop < 2:
            raise ValueError("Missing pre-terminal states")
        outcome = lambda run, lane, t: int(run["end"][t, lane]) if t < len(run["end"]) else 0
        row = {
            "lane": i,
            "steps": int(stop - 1),
            "reference_end": outcome(ref, j, a),
            "end": outcome(test, i, b),
            "step_delta": int(b - a),
            "max_pos_m": 0.0,
            "max_joint_rad": 0.0,
            "max_vel_m_s": 0.0,
            "max_joint_vel_rad_s": 0.0,
            "max_angle_rad": 0.0,
            "max_force_n": 0.0,
            "force_outliers": 0,
            "contact_disagreements": 0,
            "progress_error": 0.0,
            "flag_disagreements": 0,
            "max_rgb_mae": 0.0,
            "cameras": {},
        }
        if any(k.startswith("ang_") for k in ref):
            row["max_angular_vel_rad_s"] = 0.0
        if "substep_joint_pos" in ref:
            row["substeps"] = 8 * int(min(stop, n))
            # The 15 Hz stream also includes the last substep of each action.
            # Keep the strict check on both streams, but count each sensor
            # reading only once when estimating the noise of a repeated solve.
            row["force_120hz"] = {
                "samples": 0, "nonzero": 0, "different": 0, "outliers": 0,
                "contacts_changed": 0, "sum_squared_n2": 0.0, "peak_n": 0.0,
                "peak_after_rtol_n": 0.0,
            }
        for k in ref:
            if k.startswith("rgb_"):
                mask = ref["frame_steps"] < stop
                times = ref["frame_steps"][mask]
                if not np.array_equal(times, test["frame_steps"][test["frame_steps"] < stop]):
                    raise ValueError("Camera timestamps differ")
                x, y = ref[k][mask, j], test[k][: len(times), i]
                if x.shape != y.shape or x.dtype != y.dtype:
                    raise ValueError(f"Invalid images {k}")
                flat_ref = times[x.std((1, 2, 3)) < 1].tolist()
                flat_test = times[y.std((1, 2, 3)) < 1].tolist()
                if flat_ref or flat_test:
                    if not record_flat:
                        raise ValueError(f"Invalid images {k} at steps {flat_ref=} {flat_test=}")
                    # A wrist camera can be occluded even in the original
                    # scene. Keep the timestamps from both runs and finish
                    # the physics diagnostics before failing the CLI.
                    row.setdefault("flat_frames", {})[k] = {"reference": flat_ref, "candidate": flat_test}
                if len(y) > 1 and np.all(y == y[0]) and not np.all(x == x[0]):
                    raise ValueError(f"Frozen camera {k}")
                mae = np.abs(x.astype(np.float32) - y).mean((1, 2, 3), dtype=np.float64)
                row["max_rgb_mae"] = max(row["max_rgb_mae"], float(mae.max()))
                row["cameras"][k] = {"frames": len(mae), "mean_mae": float(mae.mean())}
                continue
            if not k.startswith((*PHYSICS_FIELDS, "subtasks_", "progress_", "substep_")):
                continue
            # Lab replaces poses in the terminal sample with an auto-reset.
            # The grader still consumes flags/progress from that final action.
            limit = min(stop, n) if k.startswith(("subtasks_", "progress_", "substep_")) else stop
            x, y = ref[k][:limit, j], test[k][:limit, i]
            if x.shape != y.shape or not np.all(np.isfinite(x)) or not np.all(np.isfinite(y)):
                raise ValueError(f"Invalid trace {k}")
            is_substep = k.startswith("substep_")
            k = k.removeprefix("substep_")
            if k.startswith("subtasks_"):
                row["flag_disagreements"] += int(np.sum(x != y))
                continue
            if k.startswith("quat_"):
                if np.any(np.linalg.norm(x, axis=-1) == 0) or np.any(np.linalg.norm(y, axis=-1) == 0):
                    raise ValueError("Invalid quaternion")
                if np.array_equal(x, y):
                    continue
                x, y = (
                    q / np.linalg.norm(q, axis=-1, keepdims=True) for q in (x.astype(np.float64), y.astype(np.float64))
                )
                distance = np.minimum(np.linalg.norm(x - y, axis=-1), np.linalg.norm(x + y, axis=-1))
                error = 4 * np.arcsin(np.minimum(distance / 2, 1.0))
                field = "max_angle_rad"
            elif k.startswith("progress_"):
                error, field = np.abs(x - y), "progress_error"
            elif k.startswith("joint_"):
                error, field = np.abs(x - y), "max_joint_rad" if k == "joint_pos" else "max_joint_vel_rad_s"
            else:
                error = np.linalg.norm(x - y, axis=-1)
                field = {
                    "pos": "max_pos_m",
                    "force": "max_force_n",
                    "vel": "max_vel_m_s",
                    "ang": "max_angular_vel_rad_s",
                }[k.split("_")[0]]
                if field == "max_force_n":
                    # Atomic force accumulation varies across stock runs. Report
                    # the raw maximum as well as per-sample tolerance failures.
                    x, y = x.astype(np.float64), y.astype(np.float64)
                    error = np.linalg.norm(x - y, axis=-1)
                    magnitude = np.linalg.norm(x, axis=-1)
                    outliers = int(np.sum(error > force_atol + force_rtol * magnitude))
                    changes = int(np.sum((magnitude > 0.01) != (np.linalg.norm(y, axis=-1) > 0.01)))
                    row["force_outliers"] += outliers
                    row["contact_disagreements"] += changes
                    if is_substep:
                        stats = row["force_120hz"]
                        stats["samples"] += error.size
                        stats["nonzero"] += int(np.count_nonzero(magnitude))
                        stats["different"] += int(np.count_nonzero(error))
                        stats["outliers"] += outliers
                        stats["contacts_changed"] += changes
                        stats["sum_squared_n2"] += float(np.sum(error**2))
                        stats["peak_n"] = max(stats["peak_n"], float(error.max()))
                        stats["peak_after_rtol_n"] = max(
                            stats["peak_after_rtol_n"], float((error - force_rtol * magnitude).max())
                        )
            row[field] = max(row[field], float(error.max()))
        rows.append(row)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path)
    parser.add_argument("candidate", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--exact", action="store_true", help="fail on any state, force, outcome or grader difference")
    parser.add_argument(
        "--force-atol",
        type=float,
        default=0.0,
        help="absolute tolerance (N) for summation noise measured in stock repeats",
    )
    parser.add_argument(
        "--force-rtol",
        type=float,
        default=0.0,
        help="relative tolerance multiplied by the stock force magnitude and added to --force-atol",
    )
    args = parser.parse_args()
    rows = []
    paths = sorted(args.reference.glob("*.npz"))
    if not paths:
        parser.error("empty reference")
    for path in paths:
        ref = load(path)
        candidate = load(args.candidate / path.name)
        for row in compare(ref, candidate, force_atol=args.force_atol, force_rtol=args.force_rtol, record_flat=True):
            rows.append(dict(trace=path.stem, **row))
    args.out.write_text("".join(json.dumps(row, allow_nan=False) + "\n" for row in rows))
    errors = ["step_delta", "force_outliers"] + [
        k for k in rows[0] if k.startswith("max_") or k.endswith(("error", "disagreements"))
    ]
    mismatches = sum(r["reference_end"] != r["end"] for r in rows)
    print("lanes", len(rows), "different outcomes", mismatches)
    if all("substeps" in row for row in rows):
        print("120 Hz lane substeps", sum(row["substeps"] for row in rows))
        sensors = [row["force_120hz"] for row in rows]
        samples = sum(s["samples"] for s in sensors)
        if samples:
            print("120 Hz contact vectors", samples, "outliers", sum(s["outliers"] for s in sensors),
                  "RMS error (N)", np.sqrt(sum(s["sum_squared_n2"] for s in sensors) / samples),
                  "peak (N)", max(s["peak_n"] for s in sensors))
    failed = bool(mismatches)
    for key in errors:
        values = np.abs([r[key] for r in rows])
        print(key, "median/p95/max", np.percentile(values, [50, 95, 100]))
        if key not in ("max_rgb_mae", "max_force_n") and np.any(values):
            failed = True
    for name in sorted({name for row in rows for name in row["cameras"]}):
        frames = [row["cameras"][name] for row in rows if name in row["cameras"]]
        n = sum(f["frames"] for f in frames)
        print(name, n, "frames, mean absolute pixel difference", sum(f["mean_mae"] * f["frames"] for f in frames) / n)
    invalid = [r for r in rows if r.get("flat_frames")]
    if invalid:
        print("Low-variance images in", len(invalid), "lanes. See flat_frames in", args.out)
    if invalid or (args.exact and failed):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
