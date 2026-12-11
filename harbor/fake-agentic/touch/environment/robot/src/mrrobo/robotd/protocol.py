"""The interface every robot backend implements, and the types the session passes to it.

Poses are vectors over an arm's ``pose_labels``: positions in meters and angles in radians, in one
frame shared by every arm of the robot (the robot base for a single arm, the table frame for a
bimanual setup). Angles are absolute in that frame: a pose names the same orientation whatever the
arm did before. ``gripper`` runs from 0 (open) to 1 (closed).
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any, Protocol

import numpy as np

POSITION_LABELS = ("x", "y", "z")
ANGLE_LABELS = ("roll", "pitch", "yaw")


@dataclass(frozen=True)
class ArmSpec:
    name: str
    pose_labels: tuple[str, ...]
    """``("x", "y", "z", "yaw")`` for a top-down arm, ``("x", "y", "z", "roll", "pitch", "yaw")`` for 6-D."""
    low: tuple[float, ...]
    """Workspace bounds, one per pose label."""
    high: tuple[float, ...]
    joint_names: tuple[str, ...] = ()
    """Joints the ``joints`` command may set (none: the arm is Cartesian-only)."""
    joint_low: tuple[float, ...] = ()
    """Joint limits in degrees, one per joint name."""
    joint_high: tuple[float, ...] = ()
    gripper: str = "continuous"
    """``binary`` (closes at 0.5 and above) or ``continuous``."""

    def __post_init__(self) -> None:
        assert self.pose_labels[:3] == POSITION_LABELS, self.pose_labels
        assert all(a in ANGLE_LABELS for a in self.pose_labels[3:]), self.pose_labels
        assert len(self.low) == len(self.high) == len(self.pose_labels)
        assert len(self.joint_low) == len(self.joint_high) == len(self.joint_names) or not self.joint_low

    def to_json(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "pose": list(self.pose_labels),
            "workspace": {k: [lo, hi] for k, lo, hi in zip(self.pose_labels, self.low, self.high)},
            "gripper": self.gripper,
        }
        if self.joint_names:
            out["joints_deg"] = {n: [lo, hi] for n, lo, hi in zip(self.joint_names, self.joint_low, self.joint_high)}
        return out


@dataclass(frozen=True)
class RobotInfo:
    name: str
    arms: tuple[ArmSpec, ...]
    cameras: tuple[str, ...]
    control_hz: float
    """Rate at which targets are streamed: the rate VLA policies are run at on this robot."""
    realtime: bool
    """True for hardware: the session paces every step to the wall clock."""
    frame: str
    """One-paragraph description of the coordinate frame, shown to the agent."""
    max_speed: float = 0.5
    """Cap on the TCP speed (m/s) an agent may ask for."""
    max_angular_speed: float = 2.0
    """Cap on the rotation speed (rad/s)."""
    max_joint_speed: float = 90.0
    """Cap on joint speed (deg/s) for the ``joints`` command."""

    def arm(self, name: str) -> ArmSpec:
        for arm in self.arms:
            if arm.name == name:
                return arm
        raise KeyError(name)

    def to_json(self) -> dict[str, Any]:
        return {
            "robot": self.name,
            "arms": {a.name: a.to_json() for a in self.arms},
            "cameras": list(self.cameras),
            "control_hz": self.control_hz,
            "frame": self.frame,
            "max_speed_m_s": self.max_speed,
            "max_angular_speed_rad_s": self.max_angular_speed,
            "max_joint_speed_deg_s": self.max_joint_speed,
        }


@dataclass
class ArmState:
    pose: np.ndarray
    """Measured pose over the arm's pose labels."""
    gripper: float
    joints: np.ndarray | None = None
    """Measured joint positions in degrees (arms with joint names only)."""


@dataclass
class ArmTarget:
    """One arm's setpoint for one control step: a Cartesian pose or joint positions, plus the gripper."""

    gripper: float
    pose: np.ndarray | None = None
    joints: np.ndarray | None = None


@dataclass
class StepReport:
    done: bool = False
    """The backend ended the episode (success, or a failure the task defines)."""
    reason: str | None = None
    info: dict[str, Any] = field(default_factory=dict)


class Backend(Protocol):
    info: RobotInfo

    def reset(self, seed: int) -> None: ...

    def state(self) -> Mapping[str, ArmState]: ...

    def images(self) -> Mapping[str, np.ndarray]:
        """``HxWx3`` uint8 frames, one per camera name."""
        ...

    def check_pose(self, arm: str, pose: np.ndarray) -> str | None:
        """None if the arm can reach ``pose``, else why not (for example, no IK solution)."""
        ...

    def step(self, targets: Mapping[str, ArmTarget]) -> StepReport:
        """Apply one control step. A realtime backend returns as soon as the command is sent;
        the session keeps the rate."""
        ...

    def outcome(self) -> dict[str, Any]:
        """Task outcome so far: ``success`` (True, False, or None when no detector can judge it,
        as on hardware) plus any partial-credit terms."""
        ...

    def close(self) -> None: ...
