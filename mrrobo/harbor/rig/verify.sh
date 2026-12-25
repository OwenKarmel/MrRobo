#!/bin/sh
set -eu
python3 -I -S - <<'PY'
import json, math, pathlib
backend = __RIG_BACKEND__
task = __RIG_TASK__
root = pathlib.Path("/rig-export")
result = json.loads((root / "result.json").read_bytes())
if result.get("backend") != backend or result.get("task") != task:
    raise ValueError("wrong rig or task")
if not isinstance(result.get("episode"), str) or not result["episode"]:
    raise ValueError("missing episode")
seconds = result["seconds"]
if type(seconds) not in (int, float) or not math.isfinite(seconds) or seconds < 0:
    raise ValueError("invalid duration")
if backend in ("fake", "sim"):
    with (root / "episode.jsonl").open() as log:
        first = json.loads(next(log))
        last = first
        for line in log:
            last = json.loads(line)
    if first["kind"] != "start" or last["kind"] != "end" or last["seconds"] != seconds:
        raise ValueError("incomplete rig artifacts")
    if type(first["seed"]) is not int or type(result["seed"]) is not int or any(
        first[key] != result[key] for key in ("episode", "backend", "seed", "task")
    ):
        raise ValueError("inconsistent rig artifacts")
reward = result["reward"]
if type(reward) is not int or reward not in (0, 1):
    raise ValueError("invalid result")
pathlib.Path("/logs/verifier/reward.json").write_text(json.dumps({"reward": reward}))
PY
