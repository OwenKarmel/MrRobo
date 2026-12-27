#!/bin/sh
set -eu
python3 - <<'PY'
import math, socket, struct, time
import urllib.request
for _ in range(120):
    try:
        urllib.request.urlopen("http://127.0.0.1:7400/health",timeout=1).close()
        break
    except OSError:
        time.sleep(.25)
else:
    raise TimeoutError("rig startup")
bus = socket.socket(socket.PF_CAN, socket.SOCK_RAW, socket.CAN_RAW)
bus.bind(("can0",))
bus.settimeout(2)
def send(ident, data=bytes(8)):
    bus.send(struct.pack("=IB3x8s", 0x80000000 | ident, 8, data))
    bus.recv(16)
send(0x0300FD01)
for j in range(160):
    pos = round(32767 * (1 + min(.16, .003*j)/(4*math.pi)))
    send(0x017FFF01, struct.pack(">4H", pos, 32767, 1049, 2621))
    time.sleep(.005)
PY
