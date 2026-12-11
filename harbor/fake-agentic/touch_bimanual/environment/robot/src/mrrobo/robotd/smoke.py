"""Check a running robot server end to end, gently: ``python -m mrrobo.robotd.smoke --url http://host:7311``.

Reads ``info`` and ``state``, saves one image per camera, then for each arm moves up by ``--lift``
(default 3 cm) and back at ``--speed`` (default 5 cm/s), opens and closes the gripper, and reports
the tracking error of each move. Safe on hardware if the space just above each gripper is clear.
Does not end the episode unless ``--done`` is given.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from mrrobo.robotd.client import Robot, RobotError


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", required=True)
    parser.add_argument("--lift", type=float, default=0.03)
    parser.add_argument("--speed", type=float, default=0.05)
    parser.add_argument("--out", default="robotd-smoke")
    parser.add_argument("--done", action="store_true")
    args = parser.parse_args(argv)

    robot = Robot(args.url)
    report: dict = {"info": robot.info()}
    print(json.dumps({k: report["info"][k] for k in ("robot", "arms", "cameras", "control_hz", "instruction")}, indent=1))
    report["images"] = robot.look(directory=Path(args.out))
    state = robot.state()["arms"]
    failures = []
    for arm, row in state.items():
        z = row["commanded"]["z"] if "commanded" in row else row["pose"]["z"]
        for label, cmd in [("up", {"z": z + args.lift}), ("down", {"z": z}), ("open", {"gripper": 0}),
                           ("close", {"gripper": 1}), ("open again", {"gripper": 0})]:
            try:
                out = robot.go(arm=arm, speed=args.speed, **cmd)
                err = out["arms"][arm].get("error_mm")
                report.setdefault("moves", []).append({"arm": arm, "move": label, "error_mm": err,
                                                       "moved_s": out["moved_s"], "episode": out["episode"]})
                print(f"{arm:>6} {label:<10} error {err} mm in {out['moved_s']} s; steps {out['episode']['steps']}")
                if err is not None and err > 10:
                    failures.append(f"{arm} {label}: {err} mm off")
            except RobotError as exc:
                failures.append(f"{arm} {label}: {exc}")
                print(f"{arm:>6} {label:<10} REFUSED: {exc}")
    report["images_after"] = robot.look(directory=Path(args.out))
    if args.done:
        robot.done()
        report["result"] = robot.result()
    Path(args.out).mkdir(parents=True, exist_ok=True)
    (Path(args.out) / "report.json").write_text(json.dumps(report, indent=1, default=str))
    print("images:", report["images"], report["images_after"])
    print("FAILED: " + "; ".join(failures) if failures else "OK")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
