"""Bimanual Seeed reBot Arm B601-RS (RobStride motors) through LeRobot, as a robotd backend.

The agent sees the same API as in simulation: arms ``left`` and ``right`` posed as
``[x, y, z, roll, pitch, yaw]`` in one table frame, a continuous gripper (0 open, 1 closed), and
joint control in the driver's degrees. Each Cartesian setpoint is solved to joint angles by IK on
the arm's URDF (:mod:`mrrobo.robotd.kinematics`), warm-started from the previous setpoint.
The result is clamped to ``max_joint_step_deg`` per step and sent to both arms in one action at
``control_hz``. That is 30 Hz by default, the rate LeRobot records reBot data at and runs policies
trained on it at. A pose with no IK solution is refused before anything moves.

Hardware facts this module relies on, from Seeed's and LeRobot's documentation. Check them against
your install (``configs/rebot_b601_rs_bimanual.yaml``):

* LeRobot's bimanual follower config has ``left_arm_config`` / ``right_arm_config``; for RS motors,
  ``motor_family: rs`` and ``can_adapter: socketcan`` on ``can0`` (left) and ``can1`` (right).
* Joint positions are public degrees; the action and observation keys are ``<prefix><joint>.pos``.
  The prefixes and joint names are checked against the robot's ``action_features`` at connect time.
* The URDF is ``urdf/RS/urdf/ReBot_Arm_RS.urdf`` in Seeed's ``reBotArm_control_py``.

Success cannot be detected on hardware: :meth:`ReBotBackend.outcome` reports ``success: None``
until an operator judges the episode (``mrrobo robotd judge``).
"""

from __future__ import annotations

import logging
import math
import time
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol

import numpy as np
import yaml

from mrrobo.robotd.kinematics import Chain
from mrrobo.robotd.motion import matrix_to_rpy, rpy_to_matrix
from mrrobo.robotd.protocol import ArmSpec, ArmState, ArmTarget, RobotInfo, StepReport

logger = logging.getLogger("mrrobo.robotd.rebot")
LABELS = ("x", "y", "z", "roll", "pitch", "yaw")


@dataclass
class ArmConfig:
    prefix: str
    """Key prefix of this arm in the robot's actions and observations, e.g. ``left_``."""
    base_xyz: list[float] = field(default_factory=lambda: [0.0, 0.0, 0.0])
    """The arm's base link in the table frame (measure it on the rig)."""
    base_rpy: list[float] = field(default_factory=lambda: [0.0, 0.0, 0.0])


@dataclass
class ReBotConfig:
    robot: dict[str, Any]
    """LeRobot robot config: ``type`` plus that type's fields."""
    urdf: str
    base_link: str
    tip_link: str
    arms: dict[str, ArmConfig]
    joints: list[str]
    """Driver joint names in chain order (base to wrist), matching the URDF's active joints."""
    tip_offset_xyz: list[float] = field(default_factory=lambda: [0.0, 0.0, 0.0])
    """From ``tip_link`` to the point between the fingertips."""
    tip_offset_rpy: list[float] = field(default_factory=lambda: [0.0, 0.0, 0.0])
    joint_sign: list[float] | None = None
    """driver_deg = sign * degrees(urdf_rad) + offset, per joint (calibration)."""
    joint_offset_deg: list[float] | None = None
    gripper_joint: str = "gripper"
    gripper_open: float = 0.0
    gripper_closed: float = 60.0
    """Driver value of the gripper joint when open and when closed."""
    cameras: dict[str, str] = field(default_factory=dict)
    """Agent camera name -> observation key."""
    workspace_low: list[float] = field(default_factory=lambda: [-0.1, -0.6, 0.0, -math.pi, -math.pi / 2, -math.pi])
    workspace_high: list[float] = field(default_factory=lambda: [0.6, 0.6, 0.6, math.pi, math.pi / 2, math.pi])
    control_hz: float = 30.0
    max_speed: float = 0.25
    max_angular_speed: float = 1.5
    max_joint_speed: float = 60.0
    max_joint_step_deg: float = 4.0
    """Largest change of any joint setpoint in one control step."""
    ik_position_tol: float = 0.003
    ik_rotation_tol_deg: float = 2.0
    rest_joints_deg: dict[str, float] | None = None
    """Where both arms are driven before disconnecting (None: stay put)."""
    frame: str = ("Two arms over a table. Meters in the table frame: +x away from the robots, +y to the left, "
                  "+z up from the tabletop. roll, pitch, yaw (rad) are about the fixed x, y, z axes, applied in "
                  "that order; all zero = the gripper's frame aligned with the table frame. gripper: 0 open, "
                  "1 closed. The pose is the point between the fingertips.")

    @classmethod
    def load(cls, path: str | Path) -> ReBotConfig:
        data = yaml.safe_load(Path(path).read_text())
        data["arms"] = {k: ArmConfig(**v) for k, v in data["arms"].items()}
        urdf = Path(data["urdf"]).expanduser()
        if not urdf.is_absolute():
            urdf = (Path(path).parent / urdf).resolve()
        data["urdf"] = str(urdf)
        return cls(**data)


class JointDriver(Protocol):
    def connect(self) -> None: ...

    def action_keys(self) -> list[str]: ...

    def read(self) -> dict[str, Any]:
        """One observation: ``<key>.pos`` joint values and camera frames."""
        ...

    def write(self, action: dict[str, float]) -> None: ...

    def disconnect(self) -> None: ...


class LeRobotDriver:
    """A LeRobot robot built from a config dict, e.g. ``{"type": "bi_rebot_b601_follower", ...}``."""

    def __init__(self, robot_config: dict[str, Any]) -> None:
        self.config = dict(robot_config)
        self.robot: Any = None

    def connect(self) -> None:
        import draccus

        try:  # third-party robot plugins (e.g. lerobot_robot_seeed_b601) register themselves here
            from lerobot.utils.import_utils import register_third_party_devices

            register_third_party_devices()
        except ImportError:
            pass
        from lerobot.robots import RobotConfig
        from lerobot.robots.utils import make_robot_from_config

        kind = self.config.pop("type")
        cls = RobotConfig.get_choice_class(kind)
        cfg = draccus.decode(cls, self.config)
        self.config["type"] = kind
        self.robot = make_robot_from_config(cfg)
        self.robot.connect()

    def action_keys(self) -> list[str]:
        return list(self.robot.action_features)

    def read(self) -> dict[str, Any]:
        return self.robot.get_observation()

    def write(self, action: dict[str, float]) -> None:
        self.robot.send_action(action)

    def disconnect(self) -> None:
        if self.robot is not None:
            self.robot.disconnect()


class ReBotBackend:
    def __init__(self, config: ReBotConfig, driver: JointDriver | None = None) -> None:
        self.cfg = config
        self.driver = driver or LeRobotDriver(config.robot)
        n = len(config.joints)
        self.sign = np.asarray(config.joint_sign or [1.0] * n, dtype=np.float64)
        self.offset = np.asarray(config.joint_offset_deg or [0.0] * n, dtype=np.float64)
        self.chains: dict[str, Chain] = {}
        self.base: dict[str, np.ndarray] = {}
        for name, arm in config.arms.items():
            chain = Chain.from_urdf(config.urdf, config.base_link, config.tip_link, tuple(config.tip_offset_xyz),
                                    tuple(config.tip_offset_rpy))
            assert len(chain.active) == n, f"the URDF chain has {len(chain.active)} joints, the config names {n}"
            self.chains[name] = chain
            t = np.eye(4)
            t[:3, :3], t[:3, 3] = rpy_to_matrix(*arm.base_rpy), arm.base_xyz
            self.base[name] = t
        chain = next(iter(self.chains.values()))
        lo = self._to_driver(chain.lower)
        hi = self._to_driver(chain.upper)
        joint_low, joint_high = np.minimum(lo, hi), np.maximum(lo, hi)
        self.info = RobotInfo(
            name="rebot-b601-rs-bimanual",
            arms=tuple(
                ArmSpec(name, LABELS, tuple(config.workspace_low), tuple(config.workspace_high),
                        joint_names=tuple(config.joints),
                        joint_low=tuple(round(float(v), 2) for v in joint_low),
                        joint_high=tuple(round(float(v), 2) for v in joint_high),
                        gripper="continuous")
                for name in config.arms
            ),
            cameras=tuple(config.cameras),
            control_hz=config.control_hz,
            realtime=True,
            frame=config.frame,
            max_speed=config.max_speed,
            max_angular_speed=config.max_angular_speed,
            max_joint_speed=config.max_joint_speed,
        )
        self.keys: dict[str, list[str]] = {}
        self.q_cmd: dict[str, np.ndarray] = {}
        """Last commanded joint angles per arm, URDF radians."""
        self.obs: dict[str, Any] = {}
        self.obs_at = 0.0
        self.ik_misses = 0
        self.connected = False

    @classmethod
    def from_config(cls, config: str | Path, driver: JointDriver | None = None) -> ReBotBackend:
        return cls(ReBotConfig.load(config), driver)

    # ------------------------------------------------------------------ units

    def _to_urdf(self, deg: np.ndarray) -> np.ndarray:
        return np.radians((np.asarray(deg, dtype=np.float64) - self.offset) / self.sign)

    def _to_driver(self, rad: np.ndarray) -> np.ndarray:
        return self.sign * np.degrees(np.asarray(rad, dtype=np.float64)) + self.offset

    def _gripper_to_driver(self, g: float) -> float:
        return self.cfg.gripper_open + float(np.clip(g, 0, 1)) * (self.cfg.gripper_closed - self.cfg.gripper_open)

    def _gripper_from_driver(self, v: float) -> float:
        span = self.cfg.gripper_closed - self.cfg.gripper_open
        return float(np.clip((v - self.cfg.gripper_open) / span, 0.0, 1.0)) if span else 0.0

    # ------------------------------------------------------------------ connection

    def _connect(self) -> None:
        if self.connected:
            return
        self.driver.connect()
        available = set(self.driver.action_keys())
        for name, arm in self.cfg.arms.items():
            keys = [f"{arm.prefix}{j}.pos" for j in (*self.cfg.joints, self.cfg.gripper_joint)]
            missing = [k for k in keys if k not in available]
            if missing:
                raise RuntimeError(f"arm {name}: the robot has no action key(s) {missing}; it has {sorted(available)}. "
                                   "Fix 'prefix', 'joints' or 'gripper_joint' in the config.")
            self.keys[name] = keys
        self.connected = True

    def _read(self) -> dict[str, Any]:
        self.obs = self.driver.read()
        self.obs_at = time.monotonic()
        return self.obs

    def _fresh(self) -> dict[str, Any]:
        """The last observation if it is from this control step, else a new one."""
        if not self.obs or time.monotonic() - self.obs_at > 1.0 / self.cfg.control_hz:
            self._read()
        return self.obs

    def _measured(self, name: str) -> tuple[np.ndarray, float]:
        keys = self.keys[name]
        deg = np.array([float(self.obs[k]) for k in keys[:-1]])
        return deg, self._gripper_from_driver(float(self.obs[keys[-1]]))

    # ------------------------------------------------------------------ Backend

    def reset(self, seed: int) -> None:
        """Hardware has no seeded reset: the operator sets the scene up; this holds the arms where they are."""
        self._connect()
        self._read()
        for name in self.cfg.arms:
            deg, _ = self._measured(name)
            self.q_cmd[name] = self._to_urdf(deg)
        self.ik_misses = 0

    def _pose_table(self, name: str, q: np.ndarray) -> np.ndarray:
        t = self.base[name] @ self.chains[name].fk(q)
        return np.concatenate([t[:3, 3], matrix_to_rpy(t[:3, :3])])

    def state(self) -> Mapping[str, ArmState]:
        self._fresh()
        out = {}
        for name in self.cfg.arms:
            deg, grip = self._measured(name)
            out[name] = ArmState(pose=self._pose_table(name, self._to_urdf(deg)), gripper=grip, joints=deg)
        return out

    def images(self) -> Mapping[str, np.ndarray]:
        self._fresh()
        return {name: np.asarray(self.obs[key]) for name, key in self.cfg.cameras.items()}

    def _target_in_base(self, name: str, pose: np.ndarray) -> np.ndarray:
        t = np.eye(4)
        t[:3, :3], t[:3, 3] = rpy_to_matrix(*pose[3:6]), pose[:3]
        return np.linalg.inv(self.base[name]) @ t

    def _ik(self, name: str, pose: np.ndarray, q0: np.ndarray) -> Any:
        return self.chains[name].ik(self._target_in_base(name, pose), q0, position_tol=self.cfg.ik_position_tol,
                                    rotation_tol=math.radians(self.cfg.ik_rotation_tol_deg))

    def check_pose(self, arm: str, pose: np.ndarray) -> str | None:
        result = self._ik(arm, pose, self.q_cmd[arm])
        if result.ok:
            return None
        return (f"no IK solution: the closest is {result.position_error * 1000:.0f} mm and "
                f"{math.degrees(result.rotation_error):.0f} deg away")

    def step(self, targets: Mapping[str, ArmTarget]) -> StepReport:
        action: dict[str, float] = {}
        max_step = math.radians(self.cfg.max_joint_step_deg)
        for name, target in targets.items():
            q_prev = self.q_cmd[name]
            if target.joints is not None:
                q = self._to_urdf(target.joints)
            else:
                assert target.pose is not None
                result = self._ik(name, target.pose, q_prev)
                if not result.ok:
                    self.ik_misses += 1
                q = result.q if result.ok else q_prev
            chain = self.chains[name]
            q = np.clip(q_prev + np.clip(q - q_prev, -max_step, max_step), chain.lower, chain.upper)
            self.q_cmd[name] = q
            deg = self._to_driver(q)
            keys = self.keys[name]
            action.update({k: float(v) for k, v in zip(keys[:-1], deg)})
            action[keys[-1]] = self._gripper_to_driver(target.gripper)
        self.driver.write(action)
        self._read()
        return StepReport()

    def outcome(self) -> dict[str, Any]:
        return {"success": None, "ik_misses": self.ik_misses}

    def park(self, seconds: float = 4.0) -> None:
        """Drive both arms to ``rest_joints_deg`` (a slow linear blend), if configured."""
        if not self.connected or not self.cfg.rest_joints_deg:
            return
        rest = np.array([self.cfg.rest_joints_deg[j] for j in self.cfg.joints], dtype=np.float64)
        start = {n: self._to_driver(self.q_cmd[n]) for n in self.cfg.arms}
        n = max(1, int(seconds * self.cfg.control_hz))
        for i in range(1, n + 1):
            f = i / n
            self.step({name: ArmTarget(gripper=0.0, joints=start[name] + (rest - start[name]) * f) for name in self.cfg.arms})
            time.sleep(1.0 / self.cfg.control_hz)

    def close(self) -> None:
        try:
            self.park()
        finally:
            if self.connected:
                self.driver.disconnect()
                self.connected = False
