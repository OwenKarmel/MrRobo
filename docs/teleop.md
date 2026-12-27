# Local DROID simulation client

Use `mrrobo.rebot.teleop.Simulator(arena_root)` from a MrRobo checkout. The client exposes `tasks` (keyed by ID), `views`, `layout` and `arm_limits`. The Arena checkout supplies RoboLab and its Python environment. The client never starts a physical driver. The worker uses `REBOT_USD`, then `REBOT_URDF`, then the installed ReBot URDF. The VR launcher supplies its RS model path by default.

## Version 1

Only the parent and its own trusted child share the local multiprocessing pipe. The public send and receive methods add and check the version. Never expose this pipe to a network peer.

1. Start an episode with a catalog ID and integer seed. Send a mode (`demo` or `teleop`) and view (`top`, `left` or `right`).
2. Receive one frame before each further command. A frame includes state, measured joints, elapsed simulation seconds and an optional note. JPEG bytes arrive on view changes, periodically and at completion. Retain the previous image when absent.
3. Send the next view and optionally two targets in left, right order. Each target is six joint angles in radians and a gripper opening from 0 closed to 1 open. A null arm sends no new command to that arm. Omitting targets waits for input during teleoperation. Demo uses the oracle. The worker validates ranges before the simulator guard processes motor commands.
4. Stop on `result` (includes a score) or `error` (includes a note). Treat EOF as a stopped worker. Always close the episode. Start a new process for a new seed.

```python
import os
from mrrobo.rebot.teleop import Simulator

sim = Simulator(os.environ["ARENA_ROOT"])
episode = sim.start("banana_in_bowl", 17)
try:
    episode.send({"mode": "demo", "view": "top"})
    while True:
        frame = episode.recv()
        if frame["state"] in ("result", "error"):
            print(frame["state"], frame.get("score"), frame.get("note"))
            break
        episode.send({"view": "top"})
finally:
    episode.close()
```

Run `python -m pytest tests/test_teleop.py` for the protocol and subprocess tests without Isaac Sim.
