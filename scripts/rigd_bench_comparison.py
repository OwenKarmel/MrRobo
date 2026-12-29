"""Compare recorded physical feedback with and without position and timeout checks.

Run from the repo root via python -m scripts.rigd_bench_comparison PATH... > report.csv.
Treat position-mode loc_ref writes as hypothetical MIT targets. Infer drive enablement
from status mode 2. Compare independent trigger times up to the first fault rather
than simulating how the arm would move after a trip. No hardware access.
"""

import csv
import struct
import sys
from collections import defaultdict
from pathlib import Path

from mrrobo.rigd.geometry import CLOSED_DEADBAND, MOTOR_LIMITS
from mrrobo.rigd.limits import WATCHDOG, Load
from mrrobo.rigd.protocol import (
    AUTO_STATUS,
    EFF,
    FAULT,
    MIT,
    MODELS,
    SIGNATURE,
    STATUS,
    STOP,
    WRITE,
    Control,
    Feedback,
    Frame,
)
from mrrobo.rigd.safety import HOT_SECONDS
from mrrobo.rigd.wire import within_position


def compare(path):
    loads = defaultdict(Load)
    active = {}
    hot = {}
    hits = {}
    faults = {}
    fault = None
    max_gap = 0
    drops = 0
    targets = 0

    def mark(reason, stamp, key):
        hits.setdefault(reason, (stamp, key))

    with path.open() as rows:
        next(rows)
        for line in rows:
            stamp, bus, ident, payload, _, _, _, lost = line.split(",")
            code = int(ident, 16) & ~EFF
            kind = code >> 24
            if fault and kind not in (STATUS, AUTO_STATUS, FAULT):
                continue
            joint = (code >> 8 if kind in (STATUS, AUTO_STATUS, FAULT) else code) & 255
            if joint not in MODELS:
                continue
            t = float(stamp)
            key = f"{bus}.J{joint}"
            data = bytes.fromhex(payload)
            if not fault:
                drops = max(drops, int(lost or 0))
            if kind == STOP and data == bytes(8):
                if key in active:
                    max_gap = max(max_gap, t - active.pop(key))
                loads[key].clear()
                continue
            if kind == MIT or (kind == WRITE and data[:4] == b"\x16\x70\0\0"):
                targets += 1
                cmd = (
                    Frame(code, data)
                    if kind == MIT
                    else Control(struct.unpack_from("<f", data, 4)[0]).encode(joint)
                )
                if not within_position(cmd, True):
                    mark("target", t, key)
                continue
            if kind == FAULT and any(data):
                faults.setdefault(key, (t, payload))
                fault = fault or (t, key, payload)
                continue
            if kind not in (STATUS, AUTO_STATUS) or (
                kind == STATUS and data.startswith(SIGNATURE)
            ):
                continue
            state = Feedback.decode(Frame(code, data))
            if state.faults:
                bits = hex(state.faults)
                faults.setdefault(key, (t, bits))
                fault = fault or (t, key, bits)
            if fault:
                continue
            if key in active:
                max_gap = max(max_gap, t - active[key])
            lo, hi = MOTOR_LIMITS[joint - 1]
            lower = (
                -CLOSED_DEADBAND
                if joint == 7
                else (0 if joint in (2, 3) else lo) - 0.005
            )
            if not lower <= state.position <= hi + 0.005:
                mark("measured", t, key)
            if state.temperature > 80:
                if t - hot.setdefault(key, t) > HOT_SECONDS:
                    mark("thermal", t, key)
            else:
                hot.pop(key, None)
            if state.mode != 2:
                active.pop(key, None)
                loads[key].clear()
                continue
            active[key] = t
            reason = loads[key].update(joint, state.torque, t)
            if reason:
                mark("torque", t, key)
                hits.setdefault(key, (t, reason))
    end = fault[0] if fault else t
    max_gap = max([max_gap, *(end - last for last in active.values())])
    when, motor, bits = fault or (None, None, None)
    torque, rule = hits.get(motor, (None, None))
    result = {
        "run": path.parent.name,
        "screened_s": end,
        "fault_motor": motor,
        "fault_bits": bits,
        "fault_s": when,
        "all_fault_motors": " ".join(faults),
        "same_motor_torque_rule": rule,
        "same_motor_trip_s": torque,
        "lead_s": round(when - torque, 6) if torque is not None else None,
        "max_enabled_gap_ms": round(max_gap * 1000, 4),
        "timeout": max_gap > WATCHDOG,
        "targets": targets,
        "max_rx_drops": drops,
    }
    for reason in ("target", "measured", "torque", "thermal"):
        result[reason + "_s"], result[reason + "_motor"] = hits.get(
            reason, (None, None)
        )
    return result


if __name__ == "__main__":
    from concurrent.futures import ProcessPoolExecutor

    writer = None
    with ProcessPoolExecutor(max_workers=5) as pool:
        for row in pool.map(compare, map(Path, sys.argv[1:])):
            if writer is None:
                writer = csv.DictWriter(sys.stdout, fieldnames=row, lineterminator="\n")
                writer.writeheader()
            writer.writerow(row)
