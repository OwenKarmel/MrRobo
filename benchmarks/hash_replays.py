"""Independently fingerprint active 120 Hz motion, commands and grading events.

Each input directory contains distinct traces from the same replay suite. Hash
fields in a stable order with lane IDs, shapes, dtypes and the exact bytes of each
value. This test includes signed zeros and quaternion signs. Compare force
sensors, contact decisions and renderer output separately with compare_replays.
"""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

KINDS = ("motion", "actions", "events")
MOTION = ("joint_", "pos_", "vel_", "ang_", "quat_")


def _add(target, *fields):
    for value in fields:
        if isinstance(value, np.ndarray):
            array = np.ascontiguousarray(value)
            header = json.dumps([str(array.dtype), array.shape]).encode()
            target.update(len(header).to_bytes(4, "big"))
            target.update(header)
            target.update(memoryview(array).cast("B"))
        else:
            data = json.dumps(value).encode()
            target.update(len(data).to_bytes(4, "big"))
            target.update(data)


def _trace(path):
    hashes = {k: hashlib.sha256() for k in KINDS}
    elements = 0
    with np.load(path, allow_pickle=False) as run:
        end = run["end"]
        actions = run["actions"]
        n = len(actions)
        if (
            not n or end.ndim != 2 or end.shape[0] != n + 1 or end.shape[1] == 0
            or end[0].any() or not np.isin(end, (-1, 0, 1)).all() or not np.isfinite(actions).all()
        ):
            raise ValueError(f"Invalid action or termination trace in {path}")
        # end[t] describes action t-1, with movement sampled before auto-reset.
        # An unfinished episode includes every action through the last tick.
        active = np.where(end.any(axis=0), np.argmax(end != 0, axis=0), n)
        _add(hashes["actions"], path.name, actions, run["seed"], run["trial_seed"])
        for lane, limit in enumerate(active):
            _add(hashes["events"], path.name, lane, end[: limit + 1, lane])

        fields = sorted(k for k in run.files if k.startswith(MOTION))
        if not {"joint_pos", "joint_vel"} <= set(fields) or not any(k.startswith("pos_") for k in fields):
            raise ValueError(f"Missing robot or object state in {path}")
        expected = {f"substep_{k}" for k in fields}
        present = {k for k in run.files if k.startswith("substep_") and k[8:].startswith(MOTION)}
        if expected != present:
            raise ValueError(f"Require complete motion data recorded with --substeps in {path}")
        for key in sorted(expected):
            value = run[key]
            if value.shape[:3] != (n, end.shape[1], 8) or not np.isfinite(value).all():
                raise ValueError(f"Invalid {key} in {path}")
            for lane, limit in enumerate(active):
                chunk = value[:limit, lane]
                elements += chunk.size
                _add(hashes["motion"], path.name, key, lane, chunk)
        for key in sorted(k for k in run.files if k.startswith(("subtasks_", "progress_"))):
            value = run[key]
            if value.shape[:2] != (n, end.shape[1]) or not np.isfinite(value).all():
                raise ValueError(f"Invalid {key} in {path}")
            for lane, limit in enumerate(active):
                _add(hashes["events"], path.name, key, lane, value[:limit, lane])
    return {k: h.hexdigest() for k, h in hashes.items()}, int(active.sum() * 8), len(active), elements


def digest(directories):
    paths = {}
    for directory in directories:
        files = sorted(directory.glob("*.npz"))
        if not files:
            raise ValueError(f"No traces in {directory}")
        for path in files:
            if path.name in paths:
                raise ValueError(f"Duplicate trace {path.name}")
            paths[path.name] = path
    aggregate = {k: hashlib.sha256() for k in KINDS}
    tasks = {}
    ticks = lanes = elements = 0
    for name, path in sorted(paths.items()):
        task, count, width, size = _trace(path)
        for key, value in task.items():
            _add(aggregate[key], name, value)
        tasks[name] = task
        ticks += count
        lanes += width
        elements += size
    return {
        "ticks": ticks, "lanes": lanes, "elements": elements,
        **{k: h.hexdigest() for k, h in aggregate.items()}, "tasks": tasks,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directories", type=Path, nargs="+")
    print(json.dumps(digest(parser.parse_args().directories), indent=2, allow_nan=False))
