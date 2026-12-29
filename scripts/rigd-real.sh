#!/bin/bash
# Rootful single-trial bridge. Only vxcan peers enter main's namespace.
set -euo pipefail
task=$1
shift
variant=$(python -m mrrobo.harbor.isolation "$task")
[[ $variant == rig-direct || $variant == rig-real ]] || exit 1
engine=${RIG_ENGINE:-docker}
[[ ${RIG_OPERATOR_PRESENT:-} == yes ]] || { echo "Requires an attending operator" >&2; exit 1; }
admin=()
if [[ $EUID != 0 ]]; then
    [[ $variant == rig-real && $engine == docker && -n ${RIG_CONSOLE_PID:-} ]] || exit 1
    admin=(/usr/bin/sudo -n --)
    "${admin[@]}" /usr/bin/ip link show >/dev/null
fi
# Diagnostics may already own the lock file in the sticky lock directory.
# Open existing files without O_CREAT or truncation.
if [[ -f /run/lock/rigd-real.lock ]]; then
    exec 6</run/lock/rigd-real.lock
else
    exec 6>/run/lock/rigd-real.lock
fi
flock -n 6 || exit 1
: "${RIG_TRIAL:?}" "${RIG_LOG:?}" "${RIG_ADMIN_TOKEN:?}" "${RIG_TOP:?}" "${RIG_LEFT:?}" "${RIG_RIGHT:?}"
direct=false
if [[ $variant == rig-direct ]]; then
    direct=true
    [[ ${RIG_DIRECT_APPROVED:-} == "verified-allowlist-and-physical-estop" ]] || exit 1
    cangw -L >/dev/null
fi
layout_args=()
if [[ -n ${RIG_CALIBRATION:-} ]]; then
    python -c 'from pathlib import Path; from mrrobo.rigd.__main__ import config; import sys; config(Path(sys.argv[1]),True)' "$RIG_CALIBRATION"
    layout_args=(--config "$RIG_CALIBRATION")
elif "$direct" || [[ ${RIG_BENCH_PRESET:-} != confirmed ]]; then
    echo "No attended bench preset or approved layout" >&2
    exit 1
fi
# Only the separate collector service sees this per-trial directory.
RIG_COLLECT_DIR=$(mktemp -d /tmp/rigd-collect.XXXXXXXX)
export RIG_COLLECT_DIR
# Match the owner of the private directory and mode-0600 collection socket.
export MRROBO_WORKER_UID="$EUID" MRROBO_WORKER_GID="$(id -g)"
links=()
cleanup() {
    if [[ -n ${watcher:-} ]]; then kill "$watcher" 2>/dev/null || true; fi
    if "$direct"; then
        # Removing only our vxcan interfaces also destroys their gateway rules.
        for link in "${links[@]}"; do "${admin[@]}" /usr/bin/ip link del "$link" 2>/dev/null || true; done
        links=()
        if [[ -n ${dump:-} ]]; then kill "$dump" 2>/dev/null || true; fi
    fi
    if [[ -n ${rig:-} ]]; then
        kill -TERM "$rig" 2>/dev/null || true
        wait "$rig" || true
    fi
    for link in "${links[@]}"; do "${admin[@]}" /usr/bin/ip link del "$link" 2>/dev/null || true; done
    if [[ -n ${trial:-} ]]; then kill "$trial" 2>/dev/null || true; fi
    if ! "$direct" && [[ -n ${RIG_CONTROL_DIR:-} && -f ${RIG_CONTROL_DIR:-}/disabled ]]; then
        # Harbor may have missed the controller exit. Only reclaim this
        # launch's labeled main and the collector with its unique bind mount.
        for filter in "label=mrrobo.trial=$RIG_TRIAL" "volume=$RIG_COLLECT_DIR"; do
            while read -r cid; do
                [[ $cid =~ ^[0-9a-f]{64}$ ]] || continue
                "$engine" rm -f "$cid" || true
            done < <("$engine" ps -aq --no-trunc --filter "$filter")
        done
    fi
    rm -f "$RIG_COLLECT_DIR/agent-ended"
    rmdir "$RIG_COLLECT_DIR" || true
}
trap cleanup EXIT
for i in 0 1; do
    "${admin[@]}" /usr/bin/ip link add "rigvx$i" type vxcan peer name "rigpeer$i"
    links+=("rigvx$i")
    "${admin[@]}" /usr/bin/ip link set "rigvx$i" up
done
if "$direct"; then
    out="$RIG_LOG/$RIG_TRIAL"
    mkdir "$out"
    for camera in "$RIG_TOP" "$RIG_LEFT" "$RIG_RIGHT"; do
        [[ $camera == /dev/v4l/by-path/* ]]
        v4l2-ctl -d "$camera" -c auto_exposure=1,exposure_time_absolute=150,white_balance_automatic=0,white_balance_temperature=4500
    done
    candump -L rigvx0 rigvx1 > "$out/episode.candump" &
    dump=$!
    python -m mrrobo.rigd.direct_judge "$out" &
else
python -m mrrobo.rigd serve --backend real --task "${RIG_TASK:?}" --operator-present "${layout_args[@]}" \
    --agent rigvx0 rigvx1 --physical "${RIG_CAN_LEFT:-rebot_l}" "${RIG_CAN_RIGHT:-rebot_r}" --log "$RIG_LOG" --host 127.0.0.1 \
    --inputs "$RIG_TOP" "$RIG_LEFT" "$RIG_RIGHT" --outputs "$RIG_CAM_TOP" "$RIG_CAM_LEFT" "$RIG_CAM_RIGHT" &
fi
rig=$!
for _ in {1..100}; do
    kill -0 "$rig"
    if curl -fs "http://127.0.0.1:7400/health" >/dev/null; then break; fi
    sleep .2
done
curl -fs "http://127.0.0.1:7400/health" >/dev/null
env -u RIG_BENCH_PRESET -u RIG_OPERATOR_PRESENT -u RIG_CONSOLE_PID -u RIG_CONTROL_DIR -u RIG_ADMIN_TOKEN -u RIG_HMAC_KEY harbor run -p "$task" "$@" -e "$engine" -n 1 -k 1 &
trial=$!
until id=$("$engine" ps -q --filter "label=mrrobo.trial=$RIG_TRIAL") && [[ -n $id ]]; do
    kill -0 "$rig"; kill -0 "$trial"; sleep .2
done
pid=$("$engine" inspect -f '{{.State.Pid}}' "$id")
[[ $pid =~ ^[1-9][0-9]*$ ]]
for i in 0 1; do
    if "$direct"; then
        phy=rebot_l
        if [[ $i == 1 ]]; then phy=rebot_r; fi
        ip -details link show "$phy" | grep -qw '1000000'
        cangw -A -s "$phy" -d "rigvx$i"
        for type in 80 81 83 84; do
            cangw -A -s "rigvx$i" -d "$phy" -f "${type}000000:DF000000"
        done
    fi
    "${admin[@]}" /usr/bin/ip link set "rigpeer$i" netns "$pid"
    "${admin[@]}" /usr/bin/nsenter -t "$pid" -n /usr/bin/ip link set "rigpeer$i" name "can$i"
    "${admin[@]}" /usr/bin/nsenter -t "$pid" -n /usr/bin/ip link set "can$i" up
done
if ! "$direct"; then
    full_id=$("$engine" inspect -f '{{.Id}}' "$id")
    python -m mrrobo.harbor.rig_watch "$engine" "$full_id" "$RIG_TRIAL" &
    watcher=$!
fi
wait -n -p exited "$trial" "$rig"
[[ "$exited" == "$trial" ]] || { echo "Lost rigd, attend the rig immediately" >&2; exit 1; }
trial=
