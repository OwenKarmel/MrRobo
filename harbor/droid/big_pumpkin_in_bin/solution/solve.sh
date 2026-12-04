#!/usr/bin/env bash
# Reference solution: the privileged scripted oracle through the agent's move_to action space.
# Arena's image runs Python through isaaclab.sh -p, which activates Isaac Sim's environment.
set -uo pipefail
SEED="${MRROBO_SEED:-$(python -c "import json;print(json.load(open('/task/environment/scene.json'))['seed_range'][0])")}"
PY=$(command -v isaaclab.sh >/dev/null && echo 'isaaclab.sh -p' || echo python)
$PY -m mrrobo.harbor.oracle_episode --task-dir /task --seed "$SEED" --out /logs/agent/mrrobo \
  --log-dir /logs/agent/inspect
