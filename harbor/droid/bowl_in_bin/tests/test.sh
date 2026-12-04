#!/usr/bin/env bash
# Score the episode the agent (MrroboAgent, or the oracle solution) ran: Arena's success, plus the training reward's progress terms.
set -euo pipefail
mkdir -p /logs/verifier
python - <<'PY'
import json
from pathlib import Path

path = Path("/logs/agent/mrrobo/result.json")
result = json.loads(path.read_text()) if path.exists() else {"status": "missing"}
outcome = result.get("outcome") or {}
rewards = {"reward": float(outcome.get("success") is True)}
for key in ("partial_score", "nearby", "grasp", "lift", "transport", "llm_calls", "malformed_calls"):
    if isinstance(outcome.get(key), (bool, int, float)):
        rewards[key] = float(outcome[key])
Path("/logs/verifier/reward.json").write_text(json.dumps(rewards))
print(json.dumps({"status": result.get("status"), **rewards}))
PY
