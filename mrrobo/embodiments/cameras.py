"""Agent cameras on any Arena env: the embodiment's own cameras, resized, plus (for embodiments
without a scene camera) a fixed front camera facing the robot. Applied to the built env cfg, so the
stock embodiments are unchanged."""

from __future__ import annotations

from typing import Any

import numpy as np

from mrrobo.embodiments.geometry import quat_from_yaw, quat_mul, quat_rotate

FRONT_CAM_IN_ROBOT = np.array([1.35, 0.0, 0.85])
"""Front camera position in the robot root frame."""
FRONT_CAM_PITCH = 0.55


def front_camera_pose(robot_pos: np.ndarray, robot_quat: np.ndarray) -> tuple[tuple, tuple]:
    """Env-frame pose of the front camera (``world`` convention: the camera looks along +x)."""
    pos = robot_pos + quat_rotate(robot_quat, FRONT_CAM_IN_ROBOT)
    pitch = np.array([0.0, np.sin(FRONT_CAM_PITCH / 2), 0.0, np.cos(FRONT_CAM_PITCH / 2)])
    quat = quat_mul(robot_quat, quat_mul(quat_from_yaw(np.pi), pitch))
    return tuple(float(v) for v in pos), tuple(float(v) for v in quat)


def add_cameras(env_cfg: Any, cameras: Any, front_sensor: str = "front_cam") -> None:
    """Size every camera the agent sees to its square ``px``; add the fixed front camera if asked for.

    Sensors the env already has (the embodiment's wrist camera, DROID's external cameras) are resized
    in place. Other RGB cameras the env carries but the agent does not use are cut to 64 px."""
    import isaaclab.sim as sim_utils
    from isaaclab.sensors import CameraCfg

    scene = env_cfg.scene
    wanted = {c.sensor: c.px for c in cameras}
    for name in dir(scene):
        cfg = getattr(scene, name, None)
        if isinstance(cfg, CameraCfg) and name not in wanted:
            cfg.height = cfg.width = 64
    for sensor, px in wanted.items():
        existing = getattr(scene, sensor, None)
        if existing is not None:
            existing.height = existing.width = px
            # Refresh the pose before every render (Isaac Lab otherwise keeps the pose from
            # initialization), so a moving camera's pose matches its frame (the teacher projects
            # into the wrist image with it).
            existing.update_latest_camera_pose = True
            continue
        assert sensor == front_sensor, f"env has no camera {sensor!r}; build it with --enable_cameras"
        robot_init = scene.robot.init_state
        pos, quat = front_camera_pose(np.asarray(robot_init.pos, dtype=float), np.asarray(robot_init.rot, dtype=float))
        setattr(
            scene,
            front_sensor,
            CameraCfg(
                prim_path="{ENV_REGEX_NS}/" + front_sensor,
                update_period=0.0,
                height=px,
                width=px,
                data_types=["rgb"],
                spawn=sim_utils.PinholeCameraCfg(focal_length=18.0, horizontal_aperture=20.955),
                offset=CameraCfg.OffsetCfg(pos=pos, rot=quat, convention="world"),
            ),
        )


VIEW_CENTER = np.array([0.5, 0.0, 0.05])
"""Roughly the middle of the tabletop workspace, robot frame (m)."""
HELD_OUT_AZIMUTH = (-75.0, -45.0)
"""Camera azimuths (degrees about ``VIEW_CENTER``; 0 = facing the robot) never used for training views."""
MAX_AZIMUTH = 145.0  # beyond it the camera would sit in or behind the robot


def random_view(rng: np.random.Generator, held_out: bool = False) -> tuple[np.ndarray, np.ndarray]:
    """``(eye, target)`` in the robot frame of a random scene camera looking at the tabletop."""
    lo, hi = HELD_OUT_AZIMUTH
    while True:
        azimuth = rng.uniform(lo, hi) if held_out else rng.uniform(-MAX_AZIMUTH, MAX_AZIMUTH)
        if held_out or not lo <= azimuth <= hi:
            break
    r, a = rng.uniform(0.55, 0.95), np.deg2rad(azimuth)
    eye = np.array([VIEW_CENTER[0] + r * np.cos(a), VIEW_CENTER[1] + r * np.sin(a), rng.uniform(0.45, 0.95)])
    return eye, VIEW_CENTER + rng.uniform([-0.08, -0.08, -0.05], [0.08, 0.08, 0.05])
