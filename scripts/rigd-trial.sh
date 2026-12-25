#!/bin/bash
# One Harbor invocation per trial. The launcher owns camera leases through teardown.
set -euo pipefail
: "${1:?usage: rigd-trial.sh TASK [harbor run options]}"
exec python -m mrrobo.harbor.rig_launch "$(dirname "$0")/rigd-real.sh" "$@"
