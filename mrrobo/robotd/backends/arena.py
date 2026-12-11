"""The Isaac Lab-Arena DROID tasks (Franka Panda + Robotiq 2F-85, absolute Cartesian IK) as a robotd backend.

Wraps the same :class:`~mrrobo.embodiments.embodiment.ArenaEmbodiment` the inspect-robots path uses,
so scenes, seeded layouts, cameras, success and the partial-credit terms are identical. Only the
agent harness differs. One arm named ``arm``, posed as ``[x, y, z, yaw]`` in the robot base frame,
with yaw measured from the start orientation. The gripper is binary. Targets stream at the scene's
``control_hz``, 15 Hz for the DROID tasks: the rate DROID was recorded at and π0.5-DROID runs at.

Needs the Arena runtime and a GPU (the ``mrrobo-worker`` image).
"""

from __future__ import annotations

import zlib
from collections.abc import Mapping
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np

from mrrobo.reward import PROGRESS, SUBTASKS, EpisodeOutcome
from mrrobo.robotd.protocol import ArmSpec, ArmState, ArmTarget, RobotInfo, StepReport

ARM = "arm"


class ArenaBackend:
    def __init__(self, task_dir: str | Path, device: str = "cuda:0", view: str | None = None) -> None:
        from mrrobo.embodiments.embodiment import ArenaEmbodiment
        from mrrobo.embodiments.scene_spec import SceneSpec

        self.spec = SceneSpec.load(Path(task_dir))
        self.view = view
        self.emb = ArenaEmbodiment(self.spec, device=device)
        self.emb.prelude = None
        low, high = self.spec.workspace_low, self.spec.workspace_high
        self.info = RobotInfo(
            name=f"arena:{self.spec.embodiment}",
            arms=(ArmSpec(ARM, ("x", "y", "z", "yaw"), tuple(low[:4]), tuple(high[:4]), gripper="binary"),),
            cameras=tuple(c.name for c in self.spec.cameras),
            control_hz=float(self.spec.control_hz),
            realtime=False,
            frame=("Franka Panda arm with a Robotiq gripper over a tabletop. Meters in the robot base frame: "
                   "+x away from the robot, +y to the robot's left, +z up. The gripper points straight down; "
                   "yaw (rad) turns it about the vertical axis, 0 = its start orientation. gripper: 0 open, "
                   "1 closed. The pose is the point between the fingertips."),
        )
        self._reset_flags()

    @property
    def instruction(self) -> str:
        return self.spec.instruction

    def _reset_flags(self) -> None:
        self.flags = dict.fromkeys(SUBTASKS, False)
        self.progress = dict.fromkeys(PROGRESS, 0.0)
        self.success = False
        self.end_reason: str | None = None

    def reset(self, seed: int) -> None:
        mode = self.view or "nominal"
        self.emb.view = {"mode": mode, "seed": [zlib.crc32(self.spec.task_name.encode()), int(seed)]}
        scene = SimpleNamespace(instruction=self.spec.instruction, metadata={"seed": int(seed)})
        self.emb.reset(scene, seed=int(seed))
        self._reset_flags()

    def state(self) -> Mapping[str, ArmState]:
        s = self.emb._eef_state()
        return {ARM: ArmState(pose=np.asarray(s[:4], dtype=np.float64), gripper=float(s[4]))}

    def images(self) -> Mapping[str, np.ndarray]:
        return self.emb._read_cameras()

    def check_pose(self, arm: str, pose: np.ndarray) -> str | None:
        return None  # the session has checked the workspace box; the arm's IK covers all of it

    def step(self, targets: Mapping[str, ArmTarget]) -> StepReport:
        target = targets[ARM]
        assert target.pose is not None
        action = SimpleNamespace(data=np.concatenate([target.pose, [1.0 if target.gripper >= 0.5 else 0.0]]))
        result = self.emb.step(action)
        info = result.info or {}
        for name in SUBTASKS:
            self.flags[name] = self.flags[name] or bool((info.get("subtasks") or {}).get(name, False))
        if info.get("progress"):
            self.progress = {k: float(info["progress"][k]) for k in PROGRESS}
        self.success = self.success or bool(info.get("success"))
        done = bool(result.terminated or result.truncated)
        if done:
            self.end_reason = result.termination_reason or ("truncated" if result.truncated else "terminated")
        return StepReport(done=done, reason=self.end_reason)

    def outcome(self) -> dict[str, Any]:
        outcome = EpisodeOutcome(
            scene_id=self.spec.task_name, seed=None, success=self.success, nearby=self.flags["nearby"],
            grasp=self.flags["grasp"], lift=self.flags["lift"], transport=self.flags["transport"],
            reach=self.progress["reach"], carry=self.progress["carry"], llm_calls=0, malformed_calls=0, status="scored",
        )
        return outcome.to_json()

    def close(self) -> None:
        self.emb.close()
