"""MCP server (stdio) over the robot client, for agents that prefer tools to a shell command.

Standard library only; copy it next to ``robot_client.py`` in an agent's container and register
``robot-mcp`` (``python robot_mcp.py``) as a stdio MCP server. ``robot_look`` returns the camera
images as MCP image content, so any MCP client with vision sees them directly.
"""

from __future__ import annotations

import base64
import json
import sys
from typing import Any

try:
    from mrrobo.robotd.client import Robot, RobotError
except ImportError:  # copied into an agent container on its own
    from robot_client import Robot, RobotError  # type: ignore[no-redef]

PROTOCOL_VERSION = "2025-06-18"

_POSE = {"type": "object", "additionalProperties": {"type": ["number", "string"]},
         "description": "Pose fields from robot_info (x, y, z in m; roll/pitch/yaw in rad; gripper 0..1 or open/close)"}

TOOLS: list[dict[str, Any]] = [
    {"name": "robot_info", "description": "Arms, workspace bounds, cameras, control rate and coordinate frame.",
     "inputSchema": {"type": "object", "properties": {}}},
    {"name": "robot_state", "description": "Measured and commanded pose, gripper and joints of every arm, and the step budget.",
     "inputSchema": {"type": "object", "properties": {}}},
    {"name": "robot_look", "description": "Current camera images (all cameras unless named).",
     "inputSchema": {"type": "object", "properties": {"cameras": {"type": "array", "items": {"type": "string"}}}}},
    {"name": "robot_go",
     "description": ("Move arms smoothly to absolute poses and wait until they arrive. Fields left out keep their "
                     "commanded value. Poses outside the workspace or out of reach are refused (nothing moves). "
                     "Example: {\"arms\": {\"left\": {\"x\": 0.4, \"z\": 0.2, \"gripper\": \"open\"}}, \"speed\": 0.15}"),
     "inputSchema": {"type": "object", "required": ["arms"], "properties": {
         "arms": {"type": "object", "additionalProperties": _POSE,
                  "description": "arm name -> target fields; a one-arm robot's arm is named in robot_info"},
         "speed": {"type": "number", "description": "peak TCP speed, m/s"},
         "angular_speed": {"type": "number", "description": "peak rotation speed, rad/s"}}}},
    {"name": "robot_grip", "description": "Open or close a gripper (or set 0..1).",
     "inputSchema": {"type": "object", "required": ["value"], "properties": {
         "value": {"type": ["string", "number"]}, "arm": {"type": "string", "description": "an arm, or all"}}}},
    {"name": "robot_joints", "description": "Move one arm's joints (degrees) smoothly.",
     "inputSchema": {"type": "object", "required": ["positions"], "properties": {
         "arm": {"type": "string"}, "positions": {"type": "object", "additionalProperties": {"type": "number"}},
         "speed": {"type": "number", "description": "peak joint speed, deg/s"}}}},
    {"name": "robot_wait", "description": "Hold every arm still for some seconds.",
     "inputSchema": {"type": "object", "required": ["seconds"], "properties": {"seconds": {"type": "number"}}}},
    {"name": "robot_run",
     "description": ("Run a list of commands in order in one call, stopping at the first refusal. Each command is "
                     "an object with op go/grip/joints/wait/state and that op's fields, e.g. "
                     "[{\"op\": \"go\", \"arm\": \"left\", \"z\": 0.3}, {\"op\": \"grip\", \"arm\": \"left\", \"value\": \"close\"}]"),
     "inputSchema": {"type": "object", "required": ["commands"], "properties": {
         "commands": {"type": "array", "items": {"type": "object"}}}}},
    {"name": "robot_done", "description": "End the episode. Call it once the task is done (or cannot be done).",
     "inputSchema": {"type": "object", "properties": {}}},
]


def call_tool(robot: Robot, name: str, args: dict[str, Any]) -> dict[str, Any]:
    try:
        if name == "robot_look":
            images = robot.look_png(args.get("cameras") or None)
            content: list[dict[str, Any]] = []
            for cam, png in images.items():
                content.append({"type": "text", "text": f"camera {cam}:"})
                content.append({"type": "image", "data": base64.b64encode(png).decode(), "mimeType": "image/png"})
            return {"content": content, "isError": False}
        if name == "robot_info":
            out = robot.info()
        elif name == "robot_state":
            out = robot.state()
        elif name == "robot_go":
            out = robot.go_arms(args.get("arms") or {}, args.get("speed"), args.get("angular_speed"))
        elif name == "robot_grip":
            out = robot.grip(args.get("value"), args.get("arm"))
        elif name == "robot_joints":
            out = robot.joints(args.get("positions") or {}, args.get("arm"), args.get("speed"))
        elif name == "robot_wait":
            out = robot.wait(args.get("seconds", 1.0))
        elif name == "robot_run":
            out = robot.run(args.get("commands") or [])
        elif name == "robot_done":
            out = robot.done()
        else:
            return {"content": [{"type": "text", "text": f"unknown tool {name}"}], "isError": True}
        return {"content": [{"type": "text", "text": json.dumps(out)}], "isError": not out.get("ok", True)}
    except RobotError as exc:
        return {"content": [{"type": "text", "text": json.dumps({"ok": False, "error": str(exc)})}], "isError": True}


def handle(robot: Robot, msg: dict[str, Any]) -> dict[str, Any] | None:
    method, msg_id = msg.get("method"), msg.get("id")
    if msg_id is None:  # a notification
        return None
    if method == "initialize":
        version = (msg.get("params") or {}).get("protocolVersion") or PROTOCOL_VERSION
        result: Any = {"protocolVersion": version, "capabilities": {"tools": {"listChanged": False}},
                       "serverInfo": {"name": "mrrobo-robot", "version": "0.1.0"}}
    elif method == "ping":
        result = {}
    elif method == "tools/list":
        result = {"tools": TOOLS}
    elif method == "tools/call":
        params = msg.get("params") or {}
        result = call_tool(robot, params.get("name", ""), params.get("arguments") or {})
    else:
        return {"jsonrpc": "2.0", "id": msg_id, "error": {"code": -32601, "message": f"method not found: {method}"}}
    return {"jsonrpc": "2.0", "id": msg_id, "result": result}


def main() -> int:
    robot = Robot(raise_on_refusal=False)
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        try:
            msg = json.loads(line)
        except json.JSONDecodeError:
            reply: dict[str, Any] | None = {"jsonrpc": "2.0", "id": None, "error": {"code": -32700, "message": "parse error"}}
        else:
            try:
                reply = handle(robot, msg)
            except Exception as exc:  # never die mid-session
                reply = {"jsonrpc": "2.0", "id": msg.get("id"), "error": {"code": -32603, "message": str(exc)}}
        if reply is not None:
            sys.stdout.write(json.dumps(reply) + "\n")
            sys.stdout.flush()
    return 0


if __name__ == "__main__":
    sys.exit(main())
