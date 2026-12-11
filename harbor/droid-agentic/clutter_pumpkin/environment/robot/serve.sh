#!/usr/bin/env bash
# Arena's image runs Python through isaaclab.sh -p, which activates Isaac Sim's environment.
set -euo pipefail
PY=$(command -v isaaclab.sh >/dev/null && echo 'isaaclab.sh -p' || echo python)
exec $PY -m mrrobo.robotd serve --backend arena --task-dir /task --seed "$MRROBO_SEED" \
  --max-steps "$MRROBO_MAX_STEPS" --view "$MRROBO_VIEW" --port 7311 --log /var/log/robotd/episode.jsonl
