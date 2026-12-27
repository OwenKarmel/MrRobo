"""One Isaac Sim process per WebXR episode. No hardware devices or ROS topics."""

import math
import os
import sys
import time
import traceback
from multiprocessing.connection import Connection
from pathlib import Path

from mrrobo.rebot import control
from mrrobo.rebot.arena import DECIMATION
from mrrobo.rebot.inspect import InspectReBot, ReBotOracle
from mrrobo.rigd.geometry import LIMITS
from mrrobo.rigd.protocol import ENABLE, request
from mrrobo.rigd.scene import DT, jpeg
from mrrobo.tasks.inspect_task import build_task

from .teleop import VERSION, VIEWS, catalog


def receive(pipe, *, initial=False):
    command = pipe.recv()
    if command.get("version") != VERSION or command.get("view") not in VIEWS:
        raise ValueError("Invalid protocol version or camera")
    if initial:
        if command.get("mode") not in ("demo", "teleop") or "targets" in command:
            raise ValueError("Expected an episode mode")
    elif "targets" in command:
        targets = command["targets"]
        if not isinstance(targets, (list, tuple)) or len(targets) != 2:
            raise ValueError("Expected left and right targets")
        for arm in targets:
            if arm is None:
                continue
            if not isinstance(arm, (list, tuple)) or len(arm) != len(LIMITS) or not all(
                type(x) in (int, float) and math.isfinite(x) and low <= x <= high
                for x, (low, high) in zip(arm, LIMITS)
            ):
                raise ValueError("Expected six joint angles and a normalized gripper within limits")
    return command


def teleop_step(scene, targets):
    """Drive joint targets directly. Each leader already solved the six-axis IK."""
    guard = scene.guard
    for _ in range(DECIMATION):
        for bus, goal in enumerate(targets):
            if goal is None:
                continue
            for motor, frame in enumerate(control.commands(goal, guard.measured[bus]), 1):
                if not guard.motors[bus, motor].enabled:
                    guard.filter(bus, request(ENABLE, motor), scene.time)
                guard.filter(bus, frame, scene.time)
        list(guard.tick(scene.time))
        scene.step_physics(guard)
        if scene.done or guard.phase != "running":
            break


def episode(pipe, scene, seed, command):
    demo = command["mode"] == "demo"
    task = build_task(scene.spec, [seed]).scenes[0]
    observation = scene.reset(task)
    if demo:
        oracle = ReBotOracle(scene.spec)
        oracle.reset(task)
        actions = iter(())
    start = scene.time
    note = ""
    state = "running" if demo else "ready"
    last_view = None
    next_image = 0
    steps = 0
    while True:
        now = time.monotonic()
        view = command["view"]
        frame = dict(version=VERSION, state=state, measured=scene.guard.measured, elapsed=scene.time - start, note=note)
        if view != last_view or state == "result" or now >= next_image:
            frame["image"] = jpeg(next(im for name, im in scene.images() if name == view))
            last_view = view
            next_image = now + (.4 if state == "ready" else .1)
        if state == "result":
            frame["score"] = float(scene.success)
            pipe.send(frame)
            return
        pipe.send(frame)
        command = receive(pipe)
        if demo:
            action = next(actions, None)
            if action is None:
                chunk = oracle.act(observation)
                if chunk.terminal or not chunk.actions:
                    state, note = "result", "Demo ended · Task incomplete"
                    continue
                actions = iter(chunk.actions)
                action = next(actions)
            result = scene.step(action)
            observation = result.observation
        elif "targets" in command:
            state = "running"
            teleop_step(scene, command["targets"])
        else:
            time.sleep(.03)
            continue
        steps += 1
        if scene.done or scene.guard.phase != "running" or steps >= scene.spec.max_env_steps:
            state = "result"
            if scene.success:
                note = "Task complete"
            elif scene.guard.phase != "running":
                note = f"Stopped by simulator · {scene.guard.phase}"
            else:
                note = "Task incomplete" if scene.done else "Time limit reached"
        time.sleep(max(0, now + DECIMATION * DT - time.monotonic()))


def run(pipe, task, seed):
    scene = None
    try:
        command = receive(pipe, initial=True)
        spec = catalog(Path(os.environ["ARENA_ROOT"]))[task]
        options = {}
        if os.environ.get("REBOT_URDF"):
            options["urdf"] = str(Path(os.environ["REBOT_URDF"]).expanduser().resolve())
        scene = InspectReBot(spec, privileged=command["mode"] == "demo", **options)
        if not os.environ.get("REBOT_USD"):
            scene._ensure_app()
            from isaaclab.sim.utils.extensions import enable_extension
            enable_extension("isaacsim.asset.importer.urdf")
        episode(pipe, scene, seed, command)
    except (BrokenPipeError, EOFError):
        pass  # The operator left the scene.
    except Exception as error:
        traceback.print_exc()
        pipe.send({"version": VERSION, "state": "error", "note": f"{type(error).__name__}: {str(error)[:100]}"})
    finally:
        pipe.close()
        if scene is not None:
            scene.close()


if __name__ == "__main__":
    _, fd, task, seed = sys.argv
    sys.argv = sys.argv[:1]  # Kit parses the process arguments.
    run(Connection(int(fd)), task, int(seed))
