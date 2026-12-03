#!/usr/bin/env bash
# Scripted IK oracle: plans waypoints from the simulator's object poses and plays them through
# the same absolute end-effector action the LLM agent uses.
set -euo pipefail
SEED="$${MRROBO_SEED:-$harbor_seed}"
mkdir -p /logs/agent/inspect
inspect-robots run --task mrrobo -T task_dir=/task -T seeds="$$SEED" \
  --policy mrrobo_oracle -P scene=/task \
  --embodiment mrrobo_franka -E scene=/task -E privileged=true \
  --seed "$$SEED" --log-dir /logs/agent/inspect
