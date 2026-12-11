"""A CPU-only stand-in robot: arms that track their setpoints with a lag, and one toy task.

The task: bring a gripper within 2 cm of a marker and close it. The marker's position follows from
the seed and is stated in :attr:`FakeBackend.instruction`, so a scripted solution can solve it.
Two cameras render the scene from above and from the side. Use it to check a harness end to end
(server, client, MCP, Harbor plumbing, an agent's tool use) without a simulator or a GPU.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from typing import Any

import numpy as np

from mrrobo.robotd.protocol import ArmSpec, ArmState, ArmTarget, RobotInfo, StepReport

TOUCH_RADIUS = 0.02
PX = 256


class FakeBackend:
    def __init__(self, arms: str = "single", orientation: str = "yaw", control_hz: float = 15.0, lag: float = 0.5) -> None:
        names = ("arm",) if arms == "single" else ("left", "right")
        labels = ("x", "y", "z", "yaw") if orientation == "yaw" else ("x", "y", "z", "roll", "pitch", "yaw")
        lo = {"x": 0.2, "y": -0.5, "z": 0.0, "roll": -math.pi, "pitch": -math.pi / 2, "yaw": -math.pi}
        hi = {"x": 0.8, "y": 0.5, "z": 0.6, "roll": math.pi, "pitch": math.pi / 2, "yaw": math.pi}
        self.info = RobotInfo(
            name=f"fake-{arms}",
            arms=tuple(ArmSpec(n, labels, tuple(lo[k] for k in labels), tuple(hi[k] for k in labels)) for n in names),
            cameras=("overhead", "side"),
            control_hz=control_hz,
            realtime=False,
            frame=("Meters in the table frame: +x away from the robot, +y to the robot's left, +z up; angles in "
                   "radians about fixed axes. The overhead camera looks straight down (+x up the image, +y to the "
                   "left); the side camera looks along +y (+x to the right, +z up)."),
        )
        self.lag = lag
        self.marker = np.zeros(3)
        self.poses: dict[str, np.ndarray] = {}
        self.grippers: dict[str, float] = {}
        self.success = False
        self.closest = math.inf

    @property
    def instruction(self) -> str:
        x, y, z = (round(float(v), 3) for v in self.marker)
        return f"Move a gripper to the red marker at x={x}, y={y}, z={z} (within 2 cm) and close it."

    def reset(self, seed: int) -> None:
        rng = np.random.default_rng(seed)
        self.marker = np.array([rng.uniform(0.35, 0.7), rng.uniform(-0.35, 0.35), rng.uniform(0.02, 0.3)])
        self.poses, self.grippers = {}, {}
        for i, arm in enumerate(self.info.arms):
            pose = np.zeros(len(arm.pose_labels))
            pose[:3] = [0.4, 0.0 if len(self.info.arms) == 1 else (0.25 if i == 0 else -0.25), 0.4]
            self.poses[arm.name] = pose
            self.grippers[arm.name] = 0.0
        self.success = False
        self.closest = math.inf

    def state(self) -> Mapping[str, ArmState]:
        return {n: ArmState(pose=p.copy(), gripper=self.grippers[n]) for n, p in self.poses.items()}

    def check_pose(self, arm: str, pose: np.ndarray) -> str | None:
        reach = float(np.linalg.norm(pose[:3] - np.array([0.0, 0.0, 0.1])))
        return None if reach <= 0.85 else f"{reach:.2f} m from the shoulder; the arm reaches 0.85 m"

    def step(self, targets: Mapping[str, ArmTarget]) -> StepReport:
        for name, target in targets.items():
            assert target.pose is not None, "the fake arm takes Cartesian targets"
            self.poses[name] += self.lag * (target.pose - self.poses[name])
            self.grippers[name] += 0.5 * (target.gripper - self.grippers[name])
        for name, pose in self.poses.items():
            d = float(np.linalg.norm(pose[:3] - self.marker))
            self.closest = min(self.closest, d)
            if d <= TOUCH_RADIUS and self.grippers[name] >= 0.9:
                self.success = True
        return StepReport(done=self.success, reason="success" if self.success else None)

    def images(self) -> Mapping[str, np.ndarray]:
        return {"overhead": self._render(0, 1), "side": self._render(0, 2)}

    def _render(self, a: int, b: int) -> np.ndarray:
        """``a`` maps to image rows (overhead: x up) or columns (side: x right)."""
        img = np.full((PX, PX, 3), 235, dtype=np.uint8)
        yy, xx = np.mgrid[0:PX, 0:PX]

        def to_px(p: np.ndarray) -> tuple[float, float]:
            if b == 1:  # overhead: x 0..1 m up the image, y -0.5..0.5 to the left
                return (1 - p[0]) * PX, (0.5 - p[1]) * PX
            return (0.7 - p[2]) / 0.8 * PX, p[0] * PX  # side: z up, x right

        def disk(p: np.ndarray, r: float, color: tuple[int, int, int], ring: bool = False) -> None:
            row, col = to_px(p)
            d = np.hypot(yy - row, xx - col)
            mask = (d <= r) & (d >= r - 3) if ring else d <= r
            img[mask] = color

        disk(self.marker, 7, (220, 30, 30))
        colors = [(30, 90, 220), (30, 170, 60)]
        for i, (name, pose) in enumerate(self.poses.items()):
            disk(pose, 9, colors[i % 2], ring=self.grippers[name] < 0.5)
        return img

    def outcome(self) -> dict[str, Any]:
        return {"success": self.success, "closest_m": round(self.closest, 4)}

    def close(self) -> None:
        pass
