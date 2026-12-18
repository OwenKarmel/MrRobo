#!/bin/bash
# One Harbor invocation per trial. Parallel invocations acquire disjoint triples.
set -euo pipefail
task=${1:?usage: rigd-trial.sh TASK [harbor run options]}
shift
export HARBOR_VERSION
HARBOR_VERSION=$(harbor --version)
export RIG_LOG=${RIG_LOG:-"$PWD/runs/rigd"}
mkdir -p "$RIG_LOG"
export RIG_TRIAL
RIG_TRIAL=$(cat /proc/sys/kernel/random/uuid)
if grep -q rig-direct "$task/task.toml"; then
    export RIG_CAM_TOP=${RIG_TOP:?} RIG_CAM_LEFT=${RIG_LEFT:?} RIG_CAM_RIGHT=${RIG_RIGHT:?}
    exec "$(dirname "$0")/rigd-real.sh" "$task" "$@"
fi
if grep -q RIG_CAM_TOP "$task/environment/docker-compose.yaml"; then
    # Lock by device number without opening loopback devices as extra readers.
    locks=${XDG_RUNTIME_DIR:-/run/lock}/rigd
    mkdir -p "$locks"
    lockfile() { stat -Lc "$locks/%t-%T" "$1"; }
    allocated=false
    for triple in ${RIG_CAMERA_POOL:?supply space-separated /dev/videoX,/dev/videoY,/dev/videoZ triples}; do
        IFS=, read -r top left right <<<"$triple"
        if [[ -c $top && -c $left && -c $right ]] &&
           exec 7>"$(lockfile "$top")" 8>"$(lockfile "$left")" 9>"$(lockfile "$right")" &&
           flock -n 7 && flock -n 8 && flock -n 9; then
            export RIG_CAM_TOP=$top RIG_CAM_LEFT=$left RIG_CAM_RIGHT=$right
            allocated=true
            break
        fi
        exec 7<&- 8<&- 9<&-
    done
    "$allocated" || { echo "No free camera triple" >&2; exit 1; }
fi
if grep -q rig-real "$task/task.toml"; then
    exec "$(dirname "$0")/rigd-real.sh" "$task" "$@"
fi
export RIG_ADMIN_TOKEN=${RIG_ADMIN_TOKEN:-$(openssl rand -hex 32)}
exec harbor run -p "$task" "$@" -n 1 -k 1
