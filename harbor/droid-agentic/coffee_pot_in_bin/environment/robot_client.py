"""Client of the robot server: a Python API and the ``robot`` command. Standard library only.

This file has no imports from mrrobo, so it can be copied into an agent's container on its own
(as ``robot_client.py``). The server address is ``$MRROBO_ROBOT_URL`` (default
``http://robot:7311``). The first request waits until the robot has started.

Command line (every command prints JSON; the exit code is 1 when the robot refused)::

    robot info                                   # arms, workspace, cameras, control rate, frame
    robot state
    robot look [CAMERA ...] [--dir DIR]          # saves PNGs, prints their paths
    robot go x=0.45 y=0.1 z=0.2 yaw=0.5 [gripper=1] [--speed 0.15] [--arm left]
    robot go left.x=0.4 right.x=0.4 right.gripper=close     # several arms move together
    robot grip close [--arm left|all]            # open, close or 0..1
    robot joints --arm left shoulder_pan=10 elbow_flex=45 [--speed 30]
    robot wait 1.5
    robot run moves.json                         # a JSON list of commands, run in order ('-': stdin)
    robot done                                   # end the episode

Python::

    from robot_client import Robot               # or: from mrrobo.robotd.client import Robot
    robot = Robot()
    robot.go(x=0.45, y=0.1, z=0.25)
    robot.grip("close")
    robot.run([{"op": "go", "z": 0.3}, {"op": "go", "x": 0.6}])
"""

from __future__ import annotations

import argparse
import base64
import json
import os
import sys
import tempfile
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

DEFAULT_URL = "http://robot:7311"


class RobotError(RuntimeError):
    """The robot refused a command (it did not move), or the server could not be reached."""

    def __init__(self, message: str, response: dict[str, Any] | None = None) -> None:
        super().__init__(message)
        self.response = response or {}


class Robot:
    def __init__(self, url: str | None = None, wait_s: float | None = None, raise_on_refusal: bool = True) -> None:
        self.url = (url or os.environ.get("MRROBO_ROBOT_URL") or DEFAULT_URL).rstrip("/")
        self.wait_s = float(wait_s if wait_s is not None else os.environ.get("MRROBO_ROBOT_WAIT_S", 1800))
        self.raise_on_refusal = raise_on_refusal
        self._ready = False

    # ------------------------------------------------------------------ transport

    def _request(self, method: str, path: str, body: Any = None, timeout: float = 600.0) -> Any:
        data = None if body is None else json.dumps(body).encode()
        req = urllib.request.Request(self.url + path, data=data, method=method,
                                     headers={"Content-Type": "application/json"} if data else {})
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                raw = resp.read()
                kind = resp.headers.get("Content-Type", "")
        except urllib.error.HTTPError as exc:
            raw, kind = exc.read(), exc.headers.get("Content-Type", "")
        return json.loads(raw) if "json" in kind and "jsonl" not in kind else raw.decode()

    def wait_ready(self) -> None:
        if self._ready:
            return
        deadline = time.monotonic() + self.wait_s
        last = "no answer"
        while time.monotonic() < deadline:
            try:
                health = self._request("GET", "/health", timeout=10)
                if health.get("error"):
                    raise RobotError(f"the robot failed to start: {health['error']}")
                if health.get("ready"):
                    self._ready = True
                    return
                last = "starting"
            except (urllib.error.URLError, ConnectionError, TimeoutError, OSError) as exc:
                last = str(exc)
            time.sleep(2.0)
        raise RobotError(f"the robot at {self.url} was not ready after {self.wait_s:.0f} s ({last})")

    def command(self, op: str, **fields: Any) -> dict[str, Any]:
        self.wait_ready()
        out = self._request("POST", "/cmd", {"op": op, **{k: v for k, v in fields.items() if v is not None}})
        if self.raise_on_refusal and not out.get("ok"):
            raise RobotError(out.get("error", "refused"), out)
        return out

    # ------------------------------------------------------------------ API

    def info(self) -> dict[str, Any]:
        return self.command("info")

    def state(self) -> dict[str, Any]:
        return self.command("state")

    def go(self, arm: str | None = None, speed: float | None = None, angular_speed: float | None = None,
           **pose: Any) -> dict[str, Any]:
        """Move one arm to an absolute pose; fields left out keep their commanded value."""
        return self.command("go", arm=arm, speed=speed, angular_speed=angular_speed, **pose)

    def go_arms(self, arms: dict[str, dict[str, Any]], speed: float | None = None,
                angular_speed: float | None = None) -> dict[str, Any]:
        """Move several arms together: ``{"left": {"x": 0.4}, "right": {"x": 0.4}}``."""
        return self.command("go", arms=arms, speed=speed, angular_speed=angular_speed)

    def grip(self, value: str | float, arm: str | None = None) -> dict[str, Any]:
        return self.command("grip", value=value, arm=arm)

    def joints(self, positions: dict[str, float], arm: str | None = None, speed: float | None = None) -> dict[str, Any]:
        return self.command("joints", positions=positions, arm=arm, speed=speed)

    def wait(self, seconds: float) -> dict[str, Any]:
        return self.command("wait", seconds=seconds)

    def run(self, commands: list[dict[str, Any]]) -> dict[str, Any]:
        """Several commands in one request, in order; stops at the first refusal."""
        return self.command("run", commands=commands)

    def done(self) -> dict[str, Any]:
        return self.command("done")

    def look_png(self, cameras: list[str] | None = None) -> dict[str, bytes]:
        self.wait_ready()
        query = "&".join(f"camera={c}" for c in cameras or [])
        out = self._request("GET", "/look" + (f"?{query}" if query else ""))
        if not out.get("ok"):
            raise RobotError(out.get("error", "look failed"), out)
        return {k: base64.b64decode(v) for k, v in out["images"].items()}

    def look(self, cameras: list[str] | None = None, directory: str | Path | None = None) -> dict[str, str]:
        """Save the current camera images as PNG files; returns ``{camera: path}``."""
        directory = Path(directory or os.environ.get("MRROBO_LOOK_DIR") or Path(tempfile.gettempdir()) / "robot-look")
        directory.mkdir(parents=True, exist_ok=True)
        stamp = time.strftime("%H%M%S") + f"-{time.monotonic_ns() % 10**6:06d}"
        paths = {}
        for name, png in self.look_png(cameras).items():
            path = directory / f"{name}-{stamp}.png"
            path.write_bytes(png)
            paths[name] = str(path)
        return paths

    def result(self) -> dict[str, Any]:
        return self._request("GET", "/result")

    def log(self) -> str:
        return self._request("GET", "/log")


# --------------------------------------------------------------------------- command line


def _value(text: str) -> Any:
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        return text


def _pairs(items: list[str]) -> dict[str, Any]:
    out = {}
    for item in items:
        if "=" not in item:
            raise SystemExit(f"expected key=value, got {item!r}")
        key, value = item.split("=", 1)
        out[key.strip()] = _value(value.strip())
    return out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="robot", description="Drive the robot (see 'robot info').")
    parser.add_argument("--url", default=None, help="robot server (default $MRROBO_ROBOT_URL)")
    sub = parser.add_subparsers(dest="cmd", required=True)
    sub.add_parser("info")
    sub.add_parser("state")
    p = sub.add_parser("look", help="save camera images; prints their paths")
    p.add_argument("cameras", nargs="*")
    p.add_argument("--dir", default=None)
    p = sub.add_parser("go", help="move to an absolute pose: x=.. y=.. z=.. yaw=.. gripper=..; arm.x=.. for several arms")
    p.add_argument("fields", nargs="+")
    p.add_argument("--arm", default=None)
    p.add_argument("--speed", type=float, default=None, help="peak TCP speed, m/s")
    p.add_argument("--angular-speed", type=float, default=None, help="peak rotation speed, rad/s")
    p = sub.add_parser("grip")
    p.add_argument("value", help="open, close, or 0 (open) .. 1 (closed)")
    p.add_argument("--arm", default=None, help="an arm, or all")
    p = sub.add_parser("joints")
    p.add_argument("positions", nargs="+", help="joint=degrees")
    p.add_argument("--arm", default=None)
    p.add_argument("--speed", type=float, default=None, help="peak joint speed, deg/s")
    p = sub.add_parser("wait")
    p.add_argument("seconds", type=float)
    p = sub.add_parser("run", help="run a JSON list of commands from a file ('-' for stdin)")
    p.add_argument("file")
    sub.add_parser("done", help="end the episode")
    sub.add_parser("result", help="the episode's outcome, once it is over")
    args = parser.parse_args(argv)

    robot = Robot(args.url, raise_on_refusal=False)
    try:
        if args.cmd == "look":
            out: Any = {"ok": True, "images": robot.look(args.cameras or None, args.dir)}
        elif args.cmd == "go":
            fields = _pairs(args.fields)
            if any("." in k for k in fields):
                if args.arm is not None or not all("." in k for k in fields):
                    raise SystemExit("use arm.field=value for every field when moving several arms")
                arms: dict[str, dict[str, Any]] = {}
                for key, value in fields.items():
                    arm, field = key.split(".", 1)
                    arms.setdefault(arm, {})[field] = value
                out = robot.go_arms(arms, args.speed, args.angular_speed)
            else:
                out = robot.go(args.arm, args.speed, args.angular_speed, **fields)
        elif args.cmd == "grip":
            out = robot.grip(_value(args.value), args.arm)
        elif args.cmd == "joints":
            out = robot.joints(_pairs(args.positions), args.arm, args.speed)
        elif args.cmd == "wait":
            out = robot.wait(args.seconds)
        elif args.cmd == "run":
            text = sys.stdin.read() if args.file == "-" else Path(args.file).read_text()
            text = text.strip()
            commands = json.loads(text) if text.startswith("[") else [json.loads(line) for line in text.splitlines() if line.strip()]
            out = robot.run(commands)
        elif args.cmd == "result":
            out = robot.result()
        else:
            out = robot.command(args.cmd)
    except RobotError as exc:
        out = {"ok": False, "error": str(exc)}
    print(json.dumps(out, indent=1))
    return 0 if out.get("ok", True) else 1


if __name__ == "__main__":
    sys.exit(main())
