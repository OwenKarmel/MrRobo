"""Pinhole projection of robot-frame points into the agent's camera images. Pure numpy.

Pixels follow the image the agent receives: origin at the top-left corner, ``u`` to the right,
``v`` down, in pixels of the (square, ``camera_px``) image. A camera is described in the robot base
frame with the ROS optical convention (Isaac Lab's ``quat_w_ros``): its ``x`` axis points right in
the image, ``y`` down and ``z`` forward along the view.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from mrrobo.embodiments.geometry import quat_to_matrix


@dataclass(frozen=True)
class CameraModel:
    K: np.ndarray
    """3x3 intrinsics for a ``width x height`` image."""
    pos: np.ndarray
    """Optical centre in the robot base frame (m)."""
    rot: np.ndarray
    """3x3 rotation, camera (ROS optical) -> robot base frame: its columns are the camera's right,
    down and forward axes."""
    width: int
    height: int

    @classmethod
    def from_pose(cls, K, pos, quat_ros_xyzw, width: int, height: int) -> CameraModel:
        return cls(np.asarray(K, dtype=np.float64), np.asarray(pos, dtype=np.float64),
                   quat_to_matrix(np.asarray(quat_ros_xyzw, dtype=np.float64)), int(width), int(height))

    def to_camera(self, points: np.ndarray) -> np.ndarray:
        """Robot-frame points (..., 3) in the camera's optical frame."""
        return (np.asarray(points, dtype=np.float64) - self.pos) @ self.rot

    def project(self, points: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Pixel coordinates (..., 2) of robot-frame points, and their depth along the view (m).
        Points behind the camera (depth <= 0) get NaN pixels."""
        cam = self.to_camera(points)
        depth = cam[..., 2]
        with np.errstate(divide="ignore", invalid="ignore"):
            uv = np.stack([self.K[0, 0] * cam[..., 0] / depth + self.K[0, 2],
                           self.K[1, 1] * cam[..., 1] / depth + self.K[1, 2]], axis=-1)
        uv = np.where((depth > 1e-6)[..., None], uv, np.nan)
        return uv, depth

    def pixel(self, point: np.ndarray) -> tuple[int, int] | None:
        """Rounded pixel of one point, or None when it is behind the camera or outside the image."""
        uv, _ = self.project(np.asarray(point, dtype=np.float64)[None])
        u, v = uv[0]
        if not (np.isfinite(u) and np.isfinite(v)) or not (0 <= u < self.width and 0 <= v < self.height):
            return None
        return int(round(u)), int(round(v))

    def to_json(self) -> dict:
        return {"K": self.K.tolist(), "pos": self.pos.tolist(), "rot": self.rot.tolist(),
                "width": self.width, "height": self.height}

    @classmethod
    def from_json(cls, d: dict) -> CameraModel:
        return cls(np.asarray(d["K"], dtype=np.float64), np.asarray(d["pos"], dtype=np.float64),
                   np.asarray(d["rot"], dtype=np.float64), int(d["width"]), int(d["height"]))


def image_direction(cam: CameraModel, point: np.ndarray, reference: np.ndarray,
                    min_share: float = 0.4) -> tuple[str, np.ndarray] | None:
    """Where ``point`` appears relative to ``reference`` in ``cam``'s image, in words
    ("left of", "above and right of", ...: above = towards the top of the image), and the pixel
    offset ``uv(point) - uv(reference)``. A component is named when it is at least ``min_share`` of
    the offset's length. None if either point is behind the camera or they coincide."""
    uv, depth = cam.project(np.stack([np.asarray(point, float), np.asarray(reference, float)]))
    if not (depth > 1e-6).all():
        return None
    d = uv[0] - uv[1]
    n = float(np.linalg.norm(d))
    if n < 1e-6:
        return None
    parts = []
    if abs(d[1]) >= min_share * n:
        parts.append("above" if d[1] < 0 else "below")
    if abs(d[0]) >= min_share * n:
        parts.append("left of" if d[0] < 0 else "right of")
    return " and ".join(parts), d
