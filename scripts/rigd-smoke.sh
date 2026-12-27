#!/bin/bash
# Isolate the smoke test from all host devices, even on a robot workstation.
set -euo pipefail
exec unshare -Urnm bash -eu <<'TEST'
mount -t sysfs sysfs /sys
ip link set lo up
for bus in can0 can1; do
    ip link add "$bus" type vcan
    ip link set "$bus" up
done
export RIG_ADMIN_TOKEN=smoke
root=$(mktemp -d)
export RIG_CONTROL_DIR="$root/control"
echo "Test episodes in $root"
python -m mrrobo.rigd serve --log "$root" &
rig=$!
trap 'kill "$rig" 2>/dev/null || true; wait "$rig"' EXIT
for i in {1..80}; do
    curl -fs http://127.0.0.1:7400/health && break
    sleep .1
done
if command -v motorbridge-cli >/dev/null; then
    motorbridge-cli scan --vendor robstride --channel can0 --start-id 1 --end-id 7 | grep '7 motor(s) found'
fi
python - <<'PY'
import os, socket, time, urllib.error, urllib.request
from mrrobo.rigd.protocol import Control, Frame, request, STATUS, ENABLE
from mrrobo.rigd.geometry import Layout
from mrrobo.rigd.__main__ import request as api
import numpy as np
url = 'http://127.0.0.1:7400'
assert api('result')[0]==202
try:
    urllib.request.urlopen(url + "/result", timeout=2)
except urllib.error.HTTPError as exc:
    assert exc.code == 403
else:
    raise AssertionError("private result available on public listener")
os.environ['RIG_ADMIN_TOKEN']='wrong'
try:
    api('estop',{})
except PermissionError:
    pass
else:
    raise AssertionError("admin access without token")
sockets=[]
for dev in ('can0','can1'):
    s=socket.socket(socket.PF_CAN,socket.SOCK_RAW,socket.CAN_RAW)
    s.settimeout(1)
    s.bind((dev,))
    sockets.append(s)
    for i in range(1,8):
        s.send(request(ENABLE,i).pack())
        assert Frame.unpack(s.recv(16)).kind==STATUS
commands=[Control(q,kp=25,kd=1).encode(i).pack() for i,q in enumerate(Layout().rest,1)]
latencies=[]
start=time.perf_counter()
for tick in range(400):
    then=time.perf_counter()
    for s in sockets:
        for command in commands:
            s.send(command)
    for s in sockets:
        ids=set()
        for _ in commands:
            f=Frame.unpack(s.recv(16))
            assert f.kind==STATUS
            ids.add(f.source)
            latencies.append((time.perf_counter()-then)*1000)
        assert ids==set(range(1,8))
    time.sleep(max(0,start+(tick+1)*.005-time.perf_counter()))
print("Hz per motor",400/(time.perf_counter()-start),"batch latency ms p50/p95/p99",np.percentile(latencies,[50,95,99]))
PY
python -m mrrobo.rigd collect --out "$root/collect"
python -m mrrobo.rigd reset --seed 2
sh mrrobo/harbor/rig/touch.sh
python -m mrrobo.rigd collect --out "$root/second"
grep -q '"reward":1' "$root/second/result.json"
TEST
