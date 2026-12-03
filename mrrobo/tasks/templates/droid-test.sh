#!/usr/bin/env bash
set -euo pipefail
mkdir -p /logs/verifier
python - <<'PY'
import json
from pathlib import Path

result = Path("/logs/agent/droid/result.json")
reward = float(result.exists() and json.loads(result.read_text()).get("success") is True)
Path("/logs/verifier/reward.json").write_text(json.dumps({"reward": reward}))
PY
