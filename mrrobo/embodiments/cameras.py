"""Two 256 px RGB cameras on any Arena env: the embodiment's wrist camera, resized, plus a fixed
front camera facing the robot. Applied to the built env cfg, so stock ``franka_ik`` is unchanged."""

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


def add_cameras(env_cfg: Any, px: int, front_sensor: str = "front_cam", wrist_sensor: str = "wrist_cam") -> None:
    import isaaclab.sim as sim_utils
    from isaaclab.sensors import CameraCfg

    scene = env_cfg.scene
    wrist = getattr(scene, wrist_sensor, None)
    assert wrist is not None, f"env has no {wrist_sensor!r}; build it with --enable_cameras"
    wrist.height = wrist.width = px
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
