"""Screen VR bench can.csv logs offline. Report first hits separately by rule."""

import argparse
import json
from collections import defaultdict
from pathlib import Path

from .limits import Load
from .protocol import AUTO_STATUS, EFF, MODELS, STATUS, Feedback, Frame


def screen(path):
    loads = defaultdict(Load)
    hits = {}
    fault = None
    with path.open() as rows:
        next(rows)
        for line in rows:
            stamp, bus, ident, payload, *_ = line.split(",")
            code = int(ident, 16) & ~EFF
            joint = (code >> 8) & 255
            if code >> 24 not in (STATUS, AUTO_STATUS) or joint not in MODELS:
                continue
            state = Feedback.decode(Frame(code, bytes.fromhex(payload)))
            t = float(stamp)
            key = f"{bus}.J{joint}"
            if state.faults:
                fault = (key, t, state.faults)
                break
            if state.mode != 2:
                loads[key].clear()
                continue
            reason = loads[key].update(joint, state.torque, t)
            if reason:
                hits.setdefault(f"{key} {reason}", t)
    return {"run": path.parent.name, "torque": hits, "fault": fault}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("files", nargs="+", type=Path)
    args = parser.parse_args()
    for path in args.files:
        print(json.dumps(screen(path)), flush=True)
