"""Dry-run a classic candump -L recording against the emulator, without opening CAN."""

import argparse
import json
import math
from collections import Counter, defaultdict, deque
from pathlib import Path

import numpy as np

from .protocol import (
    FAULT,
    MIT,
    MODELS,
    READ,
    SCAN,
    SIGNATURE,
    STATUS,
    WRITE,
    Feedback,
    Frame,
    emulate,
)
from .safety import Guard
from .scene import DT, Scene


def compare(lines, buses):
    events = Counter()
    guard = Guard(lambda reason, **kw: events.update([reason]))
    scene = Scene(guard.layout, "touch", 0)
    expected = defaultdict(deque)
    start = None
    counts = Counter()
    errors = []
    latency = []
    for line in lines:
        stamp, dev, raw = line.split()
        ident, payload = raw.split("#")
        if len(ident) != 8 or len(payload) != 16:
            raise ValueError("expected candump -L extended 8-byte data")
        f = Frame(int(ident, 16), bytes.fromhex(payload))
        b = buses.index(dev)
        stamp = float(stamp.strip("()"))
        if start is None:
            start = stamp
        now = stamp - start
        if not math.isfinite(now) or now < 0 or now > 86400:
            raise ValueError("bad trace time")
        while scene.time + DT <= now:
            scene.step(guard)
            list(guard.tick(scene.time))
        if f.kind == FAULT:
            counts["faults"] += 1
            continue
        if f.kind == STATUS or (
            f.kind in (SCAN, READ, WRITE) and f.source in MODELS and f.dest not in MODELS
        ):
            pending = expected[b, f.source, f.kind]
            if not pending:
                counts["unexpected"] += 1
                continue
            then, reply = pending.popleft()
            counts["matched"] += 1
            latency.append((now - then) * 1000)
            if f.id != reply.id:
                counts["id_mismatch"] += 1
            if f.kind == STATUS and not f.data.startswith(SIGNATURE):
                observed, simulated = Feedback.decode(f), Feedback.decode(reply)
                errors.append(
                    [
                        observed.position - simulated.position,
                        observed.velocity - simulated.velocity,
                        observed.torque - simulated.torque,
                    ]
                )
            elif f.kind != SCAN and f.data != reply.data:
                counts["payload_mismatch"] += 1
            continue
        safe = guard.filter(b, f, now)
        if safe:
            motor = guard.motors[b, safe.dest]
            motor.state.mode = 2 if motor.enabled else 0
            reply = emulate(b, safe, motor.state, motor.host if safe.kind == MIT else safe.source)
            expected[b, safe.dest, reply.kind].append((now, reply))
    counts["missing"] = sum(map(len, expected.values()))
    return {
        "counts": counts,
        "safety": events,
        "latency_ms_p50_p95_p99": np.percentile(latency, [50, 95, 99]).tolist() if latency else None,
        "rmse_rad_rad_s_Nm": np.sqrt(np.mean(np.square(errors), axis=0)).tolist() if errors else None,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace", type=Path)
    parser.add_argument("--buses", nargs=2, default=["can0", "can1"])
    args = parser.parse_args()
    with args.trace.open() as stream:
        print(json.dumps(compare(stream, args.buses), indent=2))
