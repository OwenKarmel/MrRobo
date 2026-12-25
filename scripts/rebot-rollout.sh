#!/bin/bash
# Local development with a trusted controller. A fresh network namespace
# isolates virtual CAN, but the controller still has host filesystem access.
# Use generated Harbor tasks for an untrusted controller.
set -euo pipefail
if [[ ${1:-} == --pasta ]]; then
    # Kit names shared memory after its PID. Concurrent pasta namespaces can
    # have identical PIDs, so give each worker a private /dev/shm as well.
    shift
    exec pasta --config-net -t none -u none -- unshare --mount --propagation private \
        bash -ec 'mount -t tmpfs -o mode=1777 tmpfs /dev/shm; exec "$@"' bash "$0" "$@"
fi
if [[ $# != 3 ]]; then
    echo "Usage: $0 [--pasta] INSPECT_TASK_DIR SEED NEW_OUTPUT_DIR" >&2
    exit 2
fi
scene=${1%/}
task=${scene##*/}
out=$3
test -f "$scene/environment/scene.json"
mkdir -p "$(dirname "$out")"
mkdir "$out"
token=$(python -c 'import secrets; print(secrets.token_hex(32))')
args=(--mjpeg-devices)
if [[ -n ${RIG_VIDEO_OUTPUTS:-} ]]; then
    IFS=, read -ra outputs <<<"$RIG_VIDEO_OUTPUTS"
    if [[ ${#outputs[@]} != 3 ]]; then
        echo "RIG_VIDEO_OUTPUTS requires three comma-separated loopback paths" >&2
        exit 2
    fi
    args+=(--outputs "${outputs[@]}")
fi
if [[ -n ${REBOT_URDF:-} ]]; then args+=(--urdf "$REBOT_URDF"); fi
if [[ -n ${REBOT_WALL_LIMIT:-} ]]; then args+=(--wall-limit "$REBOT_WALL_LIMIT"); fi
RIG_CONTROL_DIR=$(mktemp -d)
export RIG_CONTROL_DIR
RIG_ADMIN_TOKEN=$token python -m mrrobo.rigd serve --backend sim --create-vcan \
    --droid-scene "$scene" --seed "$2" --camera-dir "$out/cameras" --log "$out/log" \
    "${args[@]}" >"$out/server.log" 2>&1 &
pid=$!
trap 'kill "$pid" 2>/dev/null || true; wait "$pid" || true; rmdir "$RIG_CONTROL_DIR" || true' EXIT
until curl --max-time 3 -fs http://127.0.0.1:7400/health >/dev/null; do
    if ! kill -0 "$pid" 2>/dev/null || (( SECONDS > 330 )); then
        tail -n 30 "$out/server.log" >&2
        exit 1
    fi
    sleep .25
done
status=0
env -u RIG_CONTROL_DIR -u RIG_ADMIN_TOKEN -u RIG_HMAC_KEY -u RIG_SEED -u REBOT_USD -u REBOT_URDF \
    -u ARENA_ROOT -u MRROBO_LAYOUT_CACHE python -u -m mrrobo.rebot.rigd_policy \
    "$task" --camera-dir "$out/cameras" | tee "$out/policy.log" || status=$?
RIG_ADMIN_TOKEN=$token python -m mrrobo.rigd collect --out "$out"
cat "$out/result.json"
echo
exit "$status"
