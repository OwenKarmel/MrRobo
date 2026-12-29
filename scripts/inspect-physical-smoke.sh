#!/bin/bash
# No robot, camera, provider or operator socket access.
set -euo pipefail
cd "$(dirname "$0")/.."
export PATH="$PWD/.venv/bin:$PATH"
if [[ $EUID != 0 ]]; then
    sudo -v
    export PATH="$PWD/scripts/rigd-tools:$PATH"
fi
export MRROBO_PHYSICAL_SMOKE=1
exec python -m pytest -q -s tests/test_physical_stack.py
