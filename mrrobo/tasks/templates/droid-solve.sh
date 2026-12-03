#!/usr/bin/env bash
set -euo pipefail
mrrobo droid-rollout /task --seed "$${MRROBO_SEED:-42}" \
    --host "$${MRROBO_OPENPI_HOST:-host.docker.internal}" --port "$${MRROBO_OPENPI_PORT:-8000}" \
    --out /logs/agent/droid
