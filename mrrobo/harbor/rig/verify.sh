#!/bin/sh
set -eu
python3 -I -S - <<'PY'
import json, pathlib, time, urllib.request
rig = __RIG_URL__
if rig:
    with urllib.request.urlopen(urllib.request.Request(rig + "/end", data=b"{}"), timeout=40):
        pass
    for _ in range(300):
        with urllib.request.urlopen(rig + "/result", timeout=10) as response:
            if response.status == 200:
                result = json.load(response)
                break
        time.sleep(1)
    else:
        raise TimeoutError("no operator judgment")
else:
    root = pathlib.Path("/rig-export")
    result = json.loads((root / "result.json").read_bytes())
    with (root / "episode.jsonl").open() as log:
        first = json.loads(next(log))
        last = first
        for line in log:
            last = json.loads(line)
    if first["kind"] != "start" or first["episode"] != result["episode"] or last["kind"] != "end":
        raise ValueError("inconsistent rig artifacts")
reward = result["reward"]
if type(reward) is not int or reward not in (0, 1):
    raise ValueError("invalid result")
pathlib.Path("/logs/verifier/reward.json").write_text(json.dumps({"reward": reward}))
PY
