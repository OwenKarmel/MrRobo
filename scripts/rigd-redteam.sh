#!/bin/bash
# Exercise the actual forwarding transport with an isolated test bus. No host CAN.
set -euo pipefail
exec unshare -Urnm bash -eu <<'TEST'
mount -t sysfs sysfs /sys
for i in 0 1; do
    ip link add "peer$i" type vxcan peer name "agent$i"
    ip link add "motor$i" type vcan
    for dev in "peer$i" "agent$i" "motor$i"; do ip link set "$dev" up; done
done
python - <<'PY'
import socket, struct, tempfile
from mrrobo.rigd.runtime import Buses, Episode
from mrrobo.rigd.protocol import ENABLE, MIT, WRITE, STOP, Frame, Feedback, request, Control
from mrrobo.rigd.safety import KEYS

def connect(name):
    bus=socket.socket(socket.PF_CAN,socket.SOCK_RAW,socket.CAN_RAW)
    bus.settimeout(.2)
    bus.bind((name,))
    return bus

def step(real,b,t):
    channel=buses.channels[real,b]
    channel.settimeout(.2)
    ep.receive(real,b,channel.recv(16),t)

def command(f,t):
    agent.send(f.pack())
    step(False,0,t)
    return Frame.unpack(motors[0].recv(16))

buses=Buses(["peer0","peer1"],["motor0","motor1"])
motors=[connect(f"motor{b}") for b in range(2)]
agent=connect("agent0")
ep=Episode(buses,tempfile.mkdtemp(),backend="real")
for b,i in KEYS:
    for index,payload in [(0x7005,bytes(4)),(0x7019,struct.pack("<f",ep.guard.layout.rest[i-1]))]:
        motors[b].send(request(17,252,i,index.to_bytes(4,"little")+payload).pack())
        step(True,b,.001)
assert command(request(ENABLE,1),.002)==request(ENABLE,1)
for kind in (6,7,22,23,24,25,WRITE):
    unsafe=request(kind,1,data=bytes.fromhex("0570000001000000"))
    out=command(unsafe,.005)
    assert out.kind==MIT and Control.decode(out).position==0 and Control.decode(out).kp>0
out=Control.decode(command(Control(.04,50,5000,100,36).encode(1),.05))
assert abs(out.position-.04)<.001 and (out.velocity,out.kp,out.kd,out.torque)==(50,5000,100,36)
assert command(request(STOP,1),.06).kind==MIT
for b,i in KEYS:
    frame=Feedback(out.position if (b,i)==(0,1) else ep.guard.layout.rest[i-1],mode=2 if (b,i)==(0,1) else 0).encode(i,253)
    motors[b].send(frame.pack())
    step(True,b,.09)
    if b==0:
        assert Frame.unpack(agent.recv(16))==frame
ep.next_probe=1
ep.advance(.16)
assert ep.guard.phase=="running" and not ep.guard.motors[0,1].stale
motors[0].send(Feedback(out.position,torque=32,mode=2).encode(1,253).pack())
step(True,0,.17)
ep.advance(.17)
held=Frame.unpack(motors[0].recv(16))
assert held.kind==MIT and Control.decode(held).position==out.position
assert ep.guard.phase=="holding"
ep.end()
assert ep.guard.phase=="holding"
for b,i in KEYS:
    motors[b].send(Feedback(ep.guard.layout.rest[i-1],mode=2 if (b,i)==(0,1) else 0).encode(i,253).pack())
    step(True,b,.18)
assert ep.guard.operator_park(.18)
ep.advance(.19)
assert Frame.unpack(motors[0].recv(16)).kind==MIT
ep.advance(.20)
for motor in motors:
    assert all(Frame.unpack(motor.recv(16)).kind==STOP for _ in range(7))
for b,i in KEYS:
    motors[b].send(Feedback(ep.guard.layout.rest[i-1]).encode(i,253).pack())
    step(True,b,.21)
ep.advance(.22)
assert ep.guard.phase=="stopped" and ep.ended
buses.close()
print("Forwarding tests passed. Evidence in",ep.record.path)
PY
python -m pytest -q tests/test_rigd.py
TEST
