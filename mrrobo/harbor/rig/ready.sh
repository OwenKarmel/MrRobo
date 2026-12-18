#!/bin/sh
set -eu
mkdir -p /dev/v4l/by-id /dev/v4l/by-path
for index in 0 2 4; do
    eval "id=\${RIG_ID_$index:-C270-$index}"
    eval "path=\${RIG_PATH_$index:-usb-C270-$index}"
    ln -sf "/dev/video$index" "/dev/v4l/by-id/$id"
    ln -sf "/dev/video$index" "/dev/v4l/by-path/$path"
done
until test -e /sys/class/net/can0 && test -e /sys/class/net/can1; do sleep .1; done
exec "$@"
