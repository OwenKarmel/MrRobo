"""Forward and inverse kinematics of one serial chain read from a URDF (numpy only).

Enough for an arm like the reBot B601 (six revolute joints): the chain from ``base_link`` to
``tip_link`` is read from the URDF, and IK is damped least squares on the geometric Jacobian,
warm-started from the current joint angles, with a few restarts. Joint values are radians here;
the robot backend converts to and from the driver's units.
"""

from __future__ import annotations

import math
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from mrrobo.robotd.motion import rotation_error, rpy_to_matrix


def _transform(xyz: np.ndarray, rot: np.ndarray) -> np.ndarray:
    t = np.eye(4)
    t[:3, :3], t[:3, 3] = rot, xyz
    return t


def _axis_rotation(axis: np.ndarray, angle: float) -> np.ndarray:
    x, y, z = axis
    c, s, v = math.cos(angle), math.sin(angle), 1 - math.cos(angle)
    return np.array([
        [x * x * v + c, x * y * v - z * s, x * z * v + y * s],
        [y * x * v + z * s, y * y * v + c, y * z * v - x * s],
        [z * x * v - y * s, z * y * v + x * s, z * z * v + c],
    ])


@dataclass(frozen=True)
class Joint:
    name: str
    kind: str
    """revolute, continuous, prismatic or fixed."""
    origin: np.ndarray
    """4x4 transform from the parent link to the joint frame at zero."""
    axis: np.ndarray
    lower: float
    upper: float


@dataclass(frozen=True)
class IKResult:
    q: np.ndarray
    ok: bool
    position_error: float
    """m"""
    rotation_error: float
    """rad"""


class Chain:
    def __init__(self, joints: list[Joint], tip_offset: np.ndarray | None = None) -> None:
        self.joints = joints
        self.active = [j for j in joints if j.kind != "fixed"]
        self.tip_offset = np.eye(4) if tip_offset is None else tip_offset
        self.lower = np.array([j.lower for j in self.active])
        self.upper = np.array([j.upper for j in self.active])

    @property
    def names(self) -> list[str]:
        return [j.name for j in self.active]

    @classmethod
    def from_urdf(cls, urdf: str | Path, base_link: str, tip_link: str, tip_offset_xyz: tuple[float, float, float] = (0, 0, 0),
                  tip_offset_rpy: tuple[float, float, float] = (0, 0, 0)) -> Chain:
        text = Path(urdf).read_text() if not str(urdf).lstrip().startswith("<") else str(urdf)
        root = ET.fromstring(text)
        by_child = {}
        for j in root.iter("joint"):
            child = j.find("child").get("link")  # type: ignore[union-attr]
            by_child[child] = j
        chain: list[Joint] = []
        link = tip_link
        while link != base_link:
            if link not in by_child:
                raise ValueError(f"no joint leads to link {link!r}; is {base_link!r} an ancestor of {tip_link!r}?")
            j = by_child[link]
            origin = j.find("origin")
            xyz = np.array([float(v) for v in (origin.get("xyz", "0 0 0") if origin is not None else "0 0 0").split()])
            rpy = [float(v) for v in (origin.get("rpy", "0 0 0") if origin is not None else "0 0 0").split()]
            axis_el = j.find("axis")
            axis = np.array([float(v) for v in (axis_el.get("xyz") if axis_el is not None else "1 0 0").split()])
            limit = j.find("limit")
            kind = j.get("type", "fixed")
            lower, upper = (-math.pi * 4, math.pi * 4)
            if limit is not None and kind in ("revolute", "prismatic"):
                lower, upper = float(limit.get("lower", lower)), float(limit.get("upper", upper))
            chain.append(Joint(j.get("name"), kind, _transform(xyz, rpy_to_matrix(*rpy)),
                               axis / (np.linalg.norm(axis) or 1.0), lower, upper))
            link = j.find("parent").get("link")  # type: ignore[union-attr]
        chain.reverse()
        return cls(chain, _transform(np.asarray(tip_offset_xyz, float), rpy_to_matrix(*tip_offset_rpy)))

    def fk(self, q: np.ndarray) -> np.ndarray:
        """4x4 pose of the tip (with its offset) in the base link frame."""
        return self._frames(q)[1]

    def _frames(self, q: np.ndarray) -> tuple[list[tuple[np.ndarray, np.ndarray, str]], np.ndarray]:
        t = np.eye(4)
        axes = []
        i = 0
        for j in self.joints:
            t = t @ j.origin
            if j.kind == "fixed":
                continue
            axis_w = t[:3, :3] @ j.axis
            axes.append((t[:3, 3].copy(), axis_w, j.kind))
            if j.kind == "prismatic":
                t = t @ _transform(j.axis * q[i], np.eye(3))
            else:
                t = t @ _transform(np.zeros(3), _axis_rotation(j.axis, q[i]))
            i += 1
        return axes, t @ self.tip_offset

    def jacobian(self, q: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        axes, tip = self._frames(q)
        jac = np.zeros((6, len(axes)))
        for k, (p, a, kind) in enumerate(axes):
            if kind == "prismatic":
                jac[:3, k] = a
            else:
                jac[:3, k] = np.cross(a, tip[:3, 3] - p)
                jac[3:, k] = a
        return jac, tip

    def ik(self, target: np.ndarray, q0: np.ndarray, *, position_tol: float = 0.002, rotation_tol: float = math.radians(1.0),
           orientation: bool = True, iterations: int = 150, restarts: int = 4, damping: float = 0.02,
           seed: int = 0) -> IKResult:
        """Joint angles reaching the 4x4 ``target``; ``ok`` is whether it is within tolerance."""
        rng = np.random.default_rng(seed)
        best: IKResult | None = None
        starts = [np.clip(np.asarray(q0, float), self.lower, self.upper)]
        lo, hi = np.maximum(self.lower, -math.pi), np.minimum(self.upper, math.pi)
        starts += [rng.uniform(lo, hi) for _ in range(restarts)]
        for start in starts:
            result = self._solve(target, start, position_tol, rotation_tol, orientation, iterations, damping)
            if result.ok:
                return result
            if best is None or result.position_error + 0.1 * result.rotation_error < best.position_error + 0.1 * best.rotation_error:
                best = result
        assert best is not None
        return best

    def _solve(self, target: np.ndarray, q: np.ndarray, ptol: float, rtol: float, orientation: bool, iterations: int,
               damping: float) -> IKResult:
        q = q.copy()
        rows = slice(0, 6) if orientation else slice(0, 3)
        for _ in range(iterations):
            jac, tip = self.jacobian(q)
            err = np.concatenate([target[:3, 3] - tip[:3, 3], rotation_error(tip[:3, :3], target[:3, :3])])
            pe, re = float(np.linalg.norm(err[:3])), float(np.linalg.norm(err[3:]))
            if pe <= ptol and (not orientation or re <= rtol):
                return IKResult(q, True, pe, re)
            j, e = jac[rows], err[rows]
            dq = j.T @ np.linalg.solve(j @ j.T + damping**2 * np.eye(j.shape[0]), e)
            step = float(np.max(np.abs(dq)))
            if step > 0.3:
                dq *= 0.3 / step
            q = np.clip(q + dq, self.lower, self.upper)
        tip = self.fk(q)
        pe = float(np.linalg.norm(target[:3, 3] - tip[:3, 3]))
        re = float(np.linalg.norm(rotation_error(tip[:3, :3], target[:3, :3])))
        return IKResult(q, pe <= ptol and (not orientation or re <= rtol), pe, re)
