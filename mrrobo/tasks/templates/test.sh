#!/usr/bin/env bash
# Scores the inspect-robots EvalLog with mrrobo.reward, the same code training uses.
set -euo pipefail
mkdir -p /logs/verifier
python -m mrrobo.harbor.verify --logs /logs/agent/inspect --out /logs/verifier/reward.json
