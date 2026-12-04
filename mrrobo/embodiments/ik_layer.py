"""The IK layer: turn an absolute TCP target into the embodiment's native Arena action.

``franka_ik`` (Arena's Franka with differential IK) takes a *relative* pose action: 6-D
``[dx, dy, dz, rx, ry, rz]`` in the robot root frame, multiplied by the term's ``scale`` and applied
as ``target = current + delta`` with the rotation left-multiplied (Isaac Lab ``apply_delta_pose``).
An absolute-mode controller (``use_relative_mode=False``) takes ``[x, y, z, qx, qy, qz, qw]``.
:func:`read_action_map` detects which one the environment has, so the agent always sees the same
absolute ``move_to`` surface. Pure numpy apart from :func:`read_action_map`.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from mrrobo.embodiments import geometry as geo

MAX_STEP_POS = 0.02
"""Largest position change requested per control step in relative mode (m)."""
MAX_STEP_ROT = 0.15
"""Largest rotation change requested per control step in relative mode (rad)."""


@dataclass(frozen=True)
class ActionMap:
    action_dim: int
    arm: slice
    relative: bool
    scale: np.ndarray
    body_name: str
    gripper_index: int
    open_value: float = 1.0
    close_value: float = -1.0
    tcp_offset: tuple[float, float, float] = (0.0, 0.0, 0.107)
    """TCP in the IK body's frame (the IK term's ``body_offset``): the point ``move_to`` targets."""


def native_action(
    amap: ActionMap,
    target_pos: np.ndarray,
    target_quat: np.ndarray,
    gripper_closed: bool,
    tcp_pos: np.ndarray,
    tcp_quat: np.ndarray,
) -> np.ndarray:
    """One native action vector driving the TCP toward ``(target_pos, target_quat)`` (root frame)."""
    action = np.zeros(amap.action_dim, dtype=np.float32)
    if amap.relative:
        dpos = target_pos - tcp_pos
        norm = float(np.linalg.norm(dpos))
        if norm > MAX_STEP_POS:
            dpos = dpos * (MAX_STEP_POS / norm)
        drot = geo.quat_to_axis_angle(geo.quat_mul(target_quat, geo.quat_conj(tcp_quat)))
        angle = float(np.linalg.norm(drot))
        if angle > MAX_STEP_ROT:
            drot = drot * (MAX_STEP_ROT / angle)
        arm = np.concatenate([dpos, drot]) / amap.scale
    else:
        arm = np.concatenate([target_pos, target_quat]) / amap.scale
    action[amap.arm] = arm
    action[amap.gripper_index] = amap.close_value if gripper_closed else amap.open_value
    return action


def read_action_map(env) -> ActionMap:
    """Read the arm (differential IK) and gripper (binary) terms from an Arena env's action manager."""
    from isaaclab.envs.mdp.actions.binary_joint_actions import BinaryJointAction
    from isaaclab.envs.mdp.actions.task_space_actions import DifferentialInverseKinematicsAction

    manager = env.unwrapped.action_manager
    start = 0
    arm = gripper = None
    relative, scale, body = False, None, ""
    open_value, close_value, tcp_offset = 1.0, -1.0, (0.0, 0.0, 0.107)
    for name, dim in zip(manager.active_terms, manager.action_term_dim, strict=True):
        term = manager.get_term(name)
        if isinstance(term, DifferentialInverseKinematicsAction):
            controller = term.cfg.controller
            assert controller.command_type == "pose", f"{name}: need a pose IK command, got {controller.command_type}"
            relative = bool(controller.use_relative_mode)
            assert dim == (6 if relative else 7), f"{name}: unexpected pose action dim {dim}"
            arm, body = slice(start, start + dim), term.cfg.body_name
            scale = np.broadcast_to(np.asarray(term.cfg.scale, dtype=np.float64), (dim,)).copy()
            offset = term.cfg.body_offset
            assert offset is not None, f"{name}: the IK body needs a body_offset at the TCP (see set_tcp_offset)"
            tcp_offset = tuple(float(v) for v in offset.pos)
        elif isinstance(term, BinaryJointAction):
            assert dim == 1, f"{name}: expected a 1-D binary gripper action"
            gripper = start
            # BinaryJointAction closes on a negative command; DROID's zero-to-one variant closes above 0.5.
            if type(term).__name__ == "BinaryJointPositionZeroToOneAction":
                open_value, close_value = 0.0, 1.0
        else:
            raise AssertionError(f"unsupported action term {name!r} ({type(term).__name__})")
        start += dim
    assert arm is not None and gripper is not None, "need one differential-IK arm term and one binary gripper"
    return ActionMap(start, arm, relative, scale, body, gripper, open_value, close_value, tcp_offset)


ROBOTIQ_TCP_OFFSET = (0.131, 0.0, 0.0)
"""Robotiq 2F-85 ``base_link`` to the fingertip centre: +x is the approach axis."""


def set_tcp_offset(env_cfg) -> None:
    """Give a differential-IK arm without a ``body_offset`` (DROID's ``base_link``) one at the TCP,
    so absolute ``move_to`` targets are fingertip positions on every embodiment."""
    from isaaclab.envs.mdp.actions.actions_cfg import DifferentialInverseKinematicsActionCfg

    for name in dir(env_cfg.actions):
        term = getattr(env_cfg.actions, name, None)
        if isinstance(term, DifferentialInverseKinematicsActionCfg) and term.body_offset is None:
            assert term.body_name == "base_link", f"{name}: no TCP offset known for body {term.body_name!r}"
            term.body_offset = DifferentialInverseKinematicsActionCfg.OffsetCfg(pos=ROBOTIQ_TCP_OFFSET)
