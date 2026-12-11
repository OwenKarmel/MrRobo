#!/usr/bin/env bash
# Reference solution for the fake touch task: read the marker from the instruction, go there, close.
set -euo pipefail
python3 - <<'PY'
import re
from robot_client import Robot

robot = Robot()
info = robot.info()
x, y, z = (float(v) for v in re.findall(r"[xyz]=(-?[0-9.]+)", info["instruction"]))
arm = next(iter(info["arms"]))
robot.run([
    {"op": "go", "arm": arm, "x": x, "y": y, "z": z + 0.1, "gripper": "open"},
    {"op": "go", "arm": arm, "z": z, "speed": 0.1},
    {"op": "grip", "arm": arm, "value": "close"},
])
print(robot.state()["episode"])
PY
