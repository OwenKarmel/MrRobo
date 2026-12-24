#!/bin/sh
set -eu
mkdir -p /dev/v4l/by-id /dev/v4l/by-path
for index in 0 2 4; do
    if [ "${RIG_MJPEG_DEVICES:-}" = 1 ]; then
        if [ ! -L "/dev/video$index" ]; then
            ln -s "/cameras/video$index" "/dev/video$index"
        fi
    fi
    eval "id=\${RIG_ID_$index:-C270-$index}"
    eval "path=\${RIG_PATH_$index:-usb-C270-$index}"
    ln -sf "/dev/video$index" "/dev/v4l/by-id/$id"
    ln -sf "/dev/video$index" "/dev/v4l/by-path/$path"
done
until ip link show dev can0 >/dev/null 2>&1 && ip link show dev can1 >/dev/null 2>&1; do sleep .1; done
exec "$@"
