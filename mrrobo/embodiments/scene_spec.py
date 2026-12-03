"""``environment/scene.json``: the simulator-facing half of a Harbor task, shared by the
task generator, the inspect-robots task factory, the embodiment and the oracle."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Literal

ACTION_LABELS = ("x", "y", "z", "yaw", "gripper")
"""Agent-facing action dimensions: TCP position (m, robot base frame), yaw (rad, relative to the
start orientation) and gripper (0 = open, 1 = closed)."""

SuccessKind = Literal["arena", "goals", "lift"]


@dataclass(frozen=True)
class Goal:
    object: str
    """Scene entity key of the object to move."""
    destination: str | None = None
    """Scene entity key of the receptacle; None when the goal has no receptacle (lift, goal pose)."""
    destination_prim: str | None = None
    """USD prim of a receptacle that is a scene reference, not an entity (e.g. the kitchen cabinet)."""


@dataclass(frozen=True)
class Camera:
    name: str
    sensor: str
    """Scene sensor key that renders this view."""
    px: int = 256


@dataclass(frozen=True)
class SceneSpec:
    task_name: str
    instruction: str
    arena_env: str
    arena_args: tuple[str, ...]
    goals: tuple[Goal, ...]
    """Objects whose grasp, lift and transport earn partial credit (may be empty)."""
    success: SuccessKind = "arena"
    """'arena': the Arena task's own success term (Phase 1 default); 'goals'/'lift': mrrobo's tracker."""
    scene: str | None = None
    """Scene identity for the train/eval split check; defaults to ``arena_env``."""
    embodiment: str = "franka_ik"
    cameras: tuple[Camera, ...] = (Camera("front", "front_cam"), Camera("wrist", "wrist_cam"))
    max_tool_calls: int = 15
    max_env_steps: int = 4000
    control_hz: float = 50.0
    workspace_low: tuple[float, ...] = (0.20, -0.45, 0.00, -3.1416, 0.0)
    workspace_high: tuple[float, ...] = (0.80, 0.45, 0.60, 3.1416, 1.0)
    object_xy_jitter: float = 0.08
    object_yaw_jitter: float = 3.1416
    distractors: tuple[str, ...] = ()
    dest_radius: float = 0.07
    lift_height: float = 0.06
    place_hold_steps: int = 10
    seed_range: tuple[int, int] = (0, 1000)
    split: Literal["train", "eval"] = "train"
    level: int = 1
    metadata: dict = field(default_factory=dict)

    def to_json(self) -> str:
        return json.dumps(asdict(self), indent=2)

    @classmethod
    def from_dict(cls, data: dict) -> SceneSpec:
        data = dict(data)
        data["goals"] = tuple(Goal(**g) for g in data["goals"])
        data["cameras"] = tuple(Camera(**c) for c in data.get("cameras", [])) or cls.cameras
        for key in ("arena_args", "workspace_low", "workspace_high", "distractors", "seed_range"):
            if key in data:
                data[key] = tuple(data[key])
        return cls(**data)

    @classmethod
    def load(cls, path: str | Path) -> SceneSpec:
        path = Path(path)
        if path.is_dir():
            path = path / "environment" / "scene.json"
        return cls.from_dict(json.loads(path.read_text()))
