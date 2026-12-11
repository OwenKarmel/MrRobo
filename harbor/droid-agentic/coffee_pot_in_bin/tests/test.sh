#!/usr/bin/env bash
# Score the episode from the robot server (a separate container the agent cannot change). Talks
# HTTP directly rather than through the client files in this container.
set -uo pipefail
mkdir -p /logs/verifier
python3 - <<'PY'
import json, os, time, urllib.error, urllib.request
from pathlib import Path

url = os.environ.get("MRROBO_ROBOT_URL", "http://robot:7311").rstrip("/")
out = Path("/logs/verifier")

def call(method, path, body=None, timeout=600):
    data = None if body is None else json.dumps(body).encode()
    req = urllib.request.Request(url + path, data=data, method=method, headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw, kind = resp.read(), resp.headers.get("Content-Type", "")
    except urllib.error.HTTPError as exc:
        raw, kind = exc.read(), exc.headers.get("Content-Type", "")
    return json.loads(raw) if kind == "application/json" else raw.decode()

try:
    deadline = time.monotonic() + float(os.environ.get("MRROBO_VERIFY_WAIT_S", "900"))
    while True:  # the robot may still be starting if the agent never used it
        try:
            health = call("GET", "/health", timeout=10)
            if health.get("ready") or health.get("error"):
                break
        except OSError:
            pass
        if time.monotonic() > deadline:
            raise TimeoutError("the robot server never became ready")
        time.sleep(3)
    call("POST", "/cmd", {"op": "done"})  # ends the episode if the agent did not
    result = call("GET", "/result")
    judge_deadline = time.monotonic() + float(os.environ.get("MRROBO_JUDGE_TIMEOUT_S", "240"))
    while result.get("status") == "awaiting_judgement" and time.monotonic() < judge_deadline:
        time.sleep(5)  # hardware: the operator records success with `mrrobo robotd judge`
        result = call("GET", "/result")
    log = call("GET", "/log")
    if isinstance(log, str):
        (out / "robot_log.jsonl").write_text(log)
except Exception as exc:
    result = {"status": "infra_error", "error": f"{type(exc).__name__}: {exc}"}
(out / "result.json").write_text(json.dumps(result, indent=2))
outcome = result.get("outcome") or {}
rewards = {"reward": float(outcome.get("success") is True)}
for key in ("partial_score", "closer_score", "nearby", "grasp", "lift", "transport", "reach", "carry"):
    if isinstance(outcome.get(key), (bool, int, float)):
        rewards[key] = float(outcome[key])
for key in ("robot_seconds", "commands", "refused", "wall_s"):
    if isinstance(result.get(key), (int, float)):
        rewards[key] = float(result[key])
(out / "reward.json").write_text(json.dumps(rewards))
print(json.dumps({"status": result.get("status"), "end_reason": result.get("end_reason"), **rewards}))
PY
