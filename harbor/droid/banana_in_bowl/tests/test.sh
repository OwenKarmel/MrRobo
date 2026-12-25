#!/bin/sh
set -eu
python3 -I -S - <<'PYTHON'
import json
from pathlib import Path

result = json.loads(Path("/inspect-export/result.json").read_bytes())
outcome = result.get("outcome")
if result.get("status") not in ("scored", "policy_error") or not isinstance(outcome, dict):
    raise ValueError("incomplete Inspect episode")
if type(outcome.get("success")) is not bool:
    raise ValueError("invalid Inspect result")
rewards = {"reward": float(result.get("status") == "scored" and outcome.get("success") is True)}
for key in ("partial_score", "nearby", "grasp", "lift", "transport", "reach", "carry", "llm_calls", "malformed_calls"):
    if isinstance(outcome.get(key), (bool, int, float)):
        rewards[key] = float(outcome[key])
Path("/logs/verifier/reward.json").write_text(json.dumps(rewards, allow_nan=False))
print(json.dumps({"status": result.get("status"), **rewards}))
PYTHON
