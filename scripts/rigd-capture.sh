#!/bin/bash
# Passive capture. The operator runs one SDK session in a separate terminal.
set -euo pipefail
dest=${1:?new trace directory}
mkdir "$dest"
for camera in "${RIG_TOP:?}" "${RIG_LEFT:?}" "${RIG_RIGHT:?}"; do
    v4l2-ctl -d "$camera" --all --list-formats-ext >>"$dest/cameras.txt"
done
ip -details link show rebot_l >"$dest/links.txt"
ip -details link show rebot_r >>"$dest/links.txt"
exec candump -L rebot_l rebot_r >"$dest/trace.candump"
