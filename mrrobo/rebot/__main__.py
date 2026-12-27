"""Generate the train and evaluation catalogs for both simulated ReBot interfaces."""

import argparse
import json
import math
from pathlib import Path

from mrrobo.embodiments.embodiment import arena_root
from mrrobo.embodiments.scene_spec import SceneSpec
from mrrobo.harbor.agentic_tasks import generate
from mrrobo.tasks.droid import HELD_OUT, generate_agent

from .vision import TASKS


def catalog(root, out, names=None, *, rig=False, runtimes=None, mjpeg_devices=False):
    if mjpeg_devices and not rig:
        raise ValueError("--mjpeg-devices requires --rig")
    names = set(names or TASKS)
    if names - TASKS.keys():
        raise ValueError(f"unknown ReBot tasks: {sorted(names - TASKS.keys())}")
    if runtimes is not None:
        if not rig:
            raise ValueError("runtime calibration requires --rig")
        for name in names:
            seconds = runtimes.get(name, 0)
            if type(seconds) not in (float, int) or not (0 < 3 * seconds < math.inf):
                raise ValueError(f"missing or invalid runtime for {name}")

    paths = []
    for split, group in (
        ("train", names.difference(HELD_OUT)),
        ("eval", names.intersection(HELD_OUT)),
    ):
        if not group:
            continue
        tasks = generate_agent(root, out / "inspect" / split, sorted(group), split)
        paths.extend(tasks)
        if rig:
            for task in tasks:
                generate(
                    out / "rig-sim" / split / task.name,
                    "rig-sim",
                    mjpeg_devices=mjpeg_devices,
                    droid_scene=SceneSpec.load(task),
                    wall_limit=3 * runtimes[task.name]
                    if runtimes is not None
                    else None,
                )
    return paths


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--arena-root", type=Path)
    parser.add_argument("--task", choices=sorted(TASKS), action="append")
    parser.add_argument(
        "--rig", action="store_true", help="also generate Harbor rig-sim tasks"
    )
    parser.add_argument(
        "--runtimes",
        type=Path,
        help="JSON mapping from task name to measured scripted seconds",
    )
    parser.add_argument("--mjpeg-devices", action="store_true", help="use MJPEG pipes instead of host V4L2 nodes")
    args = parser.parse_args()
    paths = catalog(
        args.arena_root or arena_root(),
        args.out,
        args.task,
        rig=args.rig,
        mjpeg_devices=args.mjpeg_devices,
        runtimes=json.loads(args.runtimes.read_text()) if args.runtimes else None,
    )
    print(f"Wrote {len(paths)} ReBot tasks under {args.out}")


if __name__ == "__main__":
    main()
