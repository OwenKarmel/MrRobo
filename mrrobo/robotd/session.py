"""One episode on one robot: the commands an agent sends, the step budget, the outcome and the log.

Every command is a JSON object with an ``op``; :meth:`Session.handle` answers each with a JSON
object that has ``ok`` and either the result or an ``error``. Commands run one at a time. With an
``owner`` (:class:`~mrrobo.robotd.owner.OwnerThread`), every call that touches the robot runs on the
owner's thread, whichever thread asked: Isaac Sim must be started and stepped on the main thread. A
refused command (bad arguments, a pose outside the workspace or out of reach, a speed over the
cap) does not move the robot.

Each arm holds a commanded setpoint between commands, so a pose the agent leaves out keeps its
commanded value (absolute: it does not drift with tracking error). Motion runs at the backend's
control rate; on hardware each step is paced to the wall clock.

The episode ends when the agent sends ``done``, the step budget runs out, or the backend reports
an end (for example, the simulated task's success). After that, motion commands are refused and
:meth:`Session.result` reports the outcome.
"""

from __future__ import annotations

import json
import logging
import math
import threading
import time
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from mrrobo.robotd import motion
from mrrobo.robotd.owner import OwnerThread
from mrrobo.robotd.png import encode_png
from mrrobo.robotd.protocol import ArmSpec, ArmTarget, Backend

logger = logging.getLogger("mrrobo.robotd")

OPS = ("info", "state", "go", "grip", "joints", "wait", "run", "done")
MAX_WAIT_S = 10.0
MAX_BATCH = 200


class CommandError(Exception):
    """The command was refused; the robot did not move."""


class EpisodeOver(Exception):
    pass


def _num(value: Any, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float, str)):
        raise CommandError(f"{name} must be a number, got {value!r}")
    try:
        out = float(value)
    except ValueError:
        raise CommandError(f"{name} must be a number, got {value!r}") from None
    if not math.isfinite(out):
        raise CommandError(f"{name} must be finite")
    return out


def _gripper_value(value: Any) -> float:
    if isinstance(value, str) and value.lower() in ("open", "close", "closed"):
        return 0.0 if value.lower() == "open" else 1.0
    out = _num(value, "gripper")
    if not 0.0 <= out <= 1.0:
        raise CommandError("gripper must be between 0 (open) and 1 (closed), or 'open' / 'close'")
    return out


class Session:
    def __init__(
        self,
        backend: Backend,
        *,
        seed: int = 0,
        max_steps: int | None = None,
        task: str = "",
        instruction: str = "",
        log_path: str | Path | None = None,
        default_speed: float = 0.15,
        default_angular_speed: float = 0.8,
        default_joint_speed: float = 30.0,
        grip_s: float = 0.8,
        settle_s: float = 0.4,
        tolerance_m: float = 0.005,
        tolerance_rad: float = math.radians(2.0),
        owner: OwnerThread | None = None,
    ) -> None:
        self.backend = backend
        self.owner = owner
        self.info = backend.info
        self.seed = int(seed)
        self.max_steps = max_steps
        self.task = task
        self.instruction_override = instruction
        self.instruction = instruction
        self.log_path = Path(log_path) if log_path else None
        self.default_speed = default_speed
        self.default_angular_speed = default_angular_speed
        self.default_joint_speed = default_joint_speed
        self.grip_s = grip_s
        self.settle_s = settle_s
        self.tolerance_m = tolerance_m
        self.tolerance_rad = tolerance_rad
        self.lock = threading.RLock()
        self.ready = threading.Event()
        self.start_error: str | None = None
        self.steps = 0
        self.commands = 0
        self.refused = 0
        self.over = False
        self.end_reason: str | None = None
        self.judgement: dict[str, Any] | None = None
        self.targets: dict[str, ArmTarget] = {}
        self.mode: dict[str, str] = {}
        self.started_at: float | None = None
        self.ended_at: float | None = None
        self._rate: motion.Rate | None = None
        self._in_command = False

    def _on_owner(self, fn, *args):  # noqa: ANN001, ANN202
        return self.owner.call(fn, *args) if self.owner is not None else fn(*args)

    # ------------------------------------------------------------------ lifecycle

    def start(self) -> None:
        """Reset the robot to the episode's seed. Commands wait until this has finished."""
        try:
            with self.lock:
                self.backend.reset(self.seed)
                self.instruction = self.instruction_override or getattr(self.backend, "instruction", "") or ""
                self._hold_current()
                self.steps = self.commands = self.refused = 0
                self.over, self.end_reason, self.judgement = False, None, None
                self.started_at, self.ended_at = time.time(), None
                self._rate = None
                self._log({"event": "start", "seed": self.seed, "task": self.task, "info": self.info.to_json()})
        except Exception as exc:
            self.start_error = f"{type(exc).__name__}: {exc}"
            logger.exception("robot reset failed")
            raise
        finally:
            self.ready.set()

    def _hold_current(self) -> None:
        for name, arm in self.backend.state().items():
            self.targets[name] = ArmTarget(gripper=float(arm.gripper), pose=np.array(arm.pose, dtype=np.float64))
            self.mode[name] = "pose"

    def end(self, reason: str) -> None:
        if not self.over:
            self.over, self.end_reason, self.ended_at = True, reason, time.time()
            self._log({"event": "end", "reason": reason, "steps": self.steps, "outcome": self._outcome()})

    def judge(self, success: bool, notes: str = "") -> None:
        """An operator's verdict, for backends that cannot detect success (hardware)."""
        self._on_owner(self._judge, success, notes)

    def _judge(self, success: bool, notes: str) -> None:
        with self.lock:
            self.judgement = {"success": bool(success), "notes": notes, "at": time.time()}
            self._log({"event": "judge", **self.judgement})

    # ------------------------------------------------------------------ dispatch

    def handle(self, cmd: Mapping[str, Any]) -> dict[str, Any]:
        if not self.ready.wait(timeout=3600):
            return {"ok": False, "error": "the robot is still starting"}
        if self.start_error:
            return {"ok": False, "error": f"the robot failed to start: {self.start_error}"}
        return self._on_owner(self._handle, cmd)

    def _handle(self, cmd: Mapping[str, Any]) -> dict[str, Any]:
        with self.lock:
            t0 = time.time()
            if not self._in_command:
                self._rate = None  # pace from now: the time the agent spent thinking is not an overrun
            op = cmd.get("op") if isinstance(cmd, Mapping) else None
            nested, self._in_command = self._in_command, True
            try:
                if op not in OPS:
                    raise CommandError(f"unknown op {op!r}; one of {', '.join(OPS)}")
                out = {"ok": True, **getattr(self, f"_op_{op}")(cmd)}
            except CommandError as exc:
                self.refused += 1
                out = {"ok": False, "error": str(exc)}
            except EpisodeOver:
                out = {"ok": False, "error": f"the episode is over ({self.end_reason})"}
            finally:
                self._in_command = nested
            if op not in ("info", "state", "run"):
                self.commands += 1
            out["episode"] = self._episode()
            self._log({"op": op, "cmd": cmd, "ok": out["ok"], "error": out.get("error"), "steps": self.steps,
                       "wall_s": round(time.time() - t0, 3)})
            return out

    def look(self, cameras: Sequence[str] | None = None) -> dict[str, bytes]:
        """PNG bytes per camera (all of them by default). Does not move the robot."""
        if not self.ready.wait(timeout=3600) or self.start_error:
            raise CommandError("the robot is not running")
        return self._on_owner(self._look, cameras)

    def _look(self, cameras: Sequence[str] | None) -> dict[str, bytes]:
        with self.lock:
            names = list(cameras) if cameras else list(self.info.cameras)
            unknown = [n for n in names if n not in self.info.cameras]
            if unknown:
                raise CommandError(f"unknown camera(s) {unknown}; cameras: {list(self.info.cameras)}")
            frames = self.backend.images()
            self._log({"op": "look", "cameras": names, "steps": self.steps})
            return {n: encode_png(np.asarray(frames[n])) for n in names}

    # ------------------------------------------------------------------ ops

    def _op_info(self, cmd: Mapping[str, Any]) -> dict[str, Any]:
        return {**self.info.to_json(), "task": self.task, "instruction": self.instruction,
                "max_steps": self.max_steps}

    def _op_state(self, cmd: Mapping[str, Any]) -> dict[str, Any]:
        return {"arms": self._arm_states()}

    def _op_done(self, cmd: Mapping[str, Any]) -> dict[str, Any]:
        self.end("agent_done")
        return {}

    def _op_wait(self, cmd: Mapping[str, Any]) -> dict[str, Any]:
        self._require_running()
        seconds = _num(cmd.get("seconds", 1.0), "seconds")
        if not 0 <= seconds <= MAX_WAIT_S:
            raise CommandError(f"seconds must be between 0 and {MAX_WAIT_S}")
        for _ in range(round(seconds * self.info.control_hz)):
            self._tick(self._hold_targets())
        return {"arms": self._arm_states()}

    def _op_run(self, cmd: Mapping[str, Any]) -> dict[str, Any]:
        """A batch of commands in one request: runs them in order and stops at the first refusal."""
        commands = cmd.get("commands")
        if not isinstance(commands, list) or not commands:
            raise CommandError("run needs a non-empty list 'commands'")
        if len(commands) > MAX_BATCH:
            raise CommandError(f"at most {MAX_BATCH} commands per run")
        results = []
        for i, sub in enumerate(commands):
            if not isinstance(sub, Mapping) or sub.get("op") in ("run", "info"):
                raise CommandError(f"commands[{i}]: each command is an object with an op other than run/info")
            result = self.handle(sub)
            result.pop("episode", None)
            results.append(result)
            if not result["ok"]:
                break
        return {"results": results, "completed": sum(r["ok"] for r in results), "arms": self._arm_states()}

    def _op_go(self, cmd: Mapping[str, Any]) -> dict[str, Any]:
        self._require_running()
        goals = self._parse_arm_goals(cmd)
        speed = self._speed(cmd, "speed", self.default_speed, self.info.max_speed, "m/s")
        angular = self._speed(cmd, "angular_speed", self.default_angular_speed, self.info.max_angular_speed, "rad/s")
        starts = {}
        for name, (pose, grip) in goals.items():
            arm = self.info.arm(name)
            if self.mode[name] != "pose":  # after a joints move, continue from where the arm is
                self.targets[name].pose = np.array(self.backend.state()[name].pose, dtype=np.float64)
                self.mode[name] = "pose"
            start = self.targets[name].pose
            assert start is not None
            starts[name] = (start.copy(), self.targets[name].gripper)
            self._check_workspace(arm, pose)
            problem = self.backend.check_pose(name, pose)
            if problem:
                raise CommandError(f"{name}: pose out of reach ({problem}); nothing moved")
        duration = 0.0
        for name, (pose, grip) in goals.items():
            arm = self.info.arm(name)
            duration = max(duration, motion.pose_duration(arm.pose_labels, starts[name][0], pose, speed, angular))
            if abs(grip - starts[name][1]) > 1e-6:
                duration = max(duration, self.grip_s)
        n = motion.move_steps(duration, self.info.control_hz) if duration > 0 else 0
        fractions = motion.profile(n) if n else np.zeros(0)
        for f in fractions:
            for name, (pose, grip) in goals.items():
                arm = self.info.arm(name)
                start, g0 = starts[name]
                self.targets[name].pose = motion.interpolate_pose(arm.pose_labels, start, pose, float(f))
                self.targets[name].gripper = g0 + (grip - g0) * float(f)
            self._tick(self._hold_targets())
        for name, (pose, grip) in goals.items():
            self.targets[name].pose, self.targets[name].gripper = pose.copy(), grip
        self._settle(goals)
        return {"moved_s": round(n / self.info.control_hz, 3), "arms": self._arm_states(goals)}

    def _op_grip(self, cmd: Mapping[str, Any]) -> dict[str, Any]:
        self._require_running()
        names = self._arm_names(cmd, allow_all=True)
        if "value" not in cmd:
            raise CommandError("grip needs 'value': 'open', 'close' or 0..1")
        value = _gripper_value(cmd["value"])
        return self._op_go({"arms": {n: {"gripper": value} for n in names}})

    def _op_joints(self, cmd: Mapping[str, Any]) -> dict[str, Any]:
        self._require_running()
        (name,) = self._arm_names(cmd)
        arm = self.info.arm(name)
        if not arm.joint_names:
            raise CommandError(f"{name} takes Cartesian commands only (go)")
        positions = cmd.get("positions")
        if not isinstance(positions, Mapping) or not positions:
            raise CommandError(f"joints needs 'positions': {{joint: degrees}} over {list(arm.joint_names)}")
        unknown = [k for k in positions if k not in arm.joint_names]
        if unknown:
            raise CommandError(f"unknown joint(s) {unknown}; joints: {list(arm.joint_names)}")
        state = self.backend.state()[name]
        assert state.joints is not None
        start = np.array(self.targets[name].joints if self.mode[name] == "joints" else state.joints, dtype=np.float64)
        goal = start.copy()
        for k, v in positions.items():
            i = arm.joint_names.index(k)
            goal[i] = _num(v, k)
            if arm.joint_low and not arm.joint_low[i] <= goal[i] <= arm.joint_high[i]:
                raise CommandError(f"{k}={goal[i]} is outside its limits [{arm.joint_low[i]}, {arm.joint_high[i]}] deg")
        speed = self._speed(cmd, "speed", self.default_joint_speed, self.info.max_joint_speed, "deg/s")
        duration = motion.PEAK_OVER_MEAN * float(np.max(np.abs(goal - start))) / speed
        self.mode[name] = "joints"
        target = self.targets[name]
        n = motion.move_steps(duration, self.info.control_hz) if duration > 0 else 0
        for f in motion.profile(n) if n else []:
            target.joints = start + (goal - start) * float(f)
            self._tick(self._hold_targets())
        target.joints = goal
        for _ in range(round(self.settle_s * self.info.control_hz)):
            self._tick(self._hold_targets())
        return {"moved_s": round(n / self.info.control_hz, 3), "arms": self._arm_states()}

    # ------------------------------------------------------------------ helpers

    def _require_running(self) -> None:
        if self.over:
            raise EpisodeOver()

    def _arm_names(self, cmd: Mapping[str, Any], allow_all: bool = False) -> list[str]:
        names = [a.name for a in self.info.arms]
        arm = cmd.get("arm")
        if arm is None or (allow_all and arm == "all"):
            if len(names) == 1 or (allow_all and arm == "all"):
                return names
            raise CommandError(f"name the arm: one of {names}" + (" or 'all'" if allow_all else ""))
        if arm not in names:
            raise CommandError(f"unknown arm {arm!r}; arms: {names}")
        return [arm]

    def _parse_arm_goals(self, cmd: Mapping[str, Any]) -> dict[str, tuple[np.ndarray, float]]:
        if "arms" in cmd:
            spec = cmd["arms"]
            if not isinstance(spec, Mapping) or not spec:
                raise CommandError("'arms' must map arm names to targets")
            extra = set(cmd) - {"op", "arms", "speed", "angular_speed"}
        else:
            (name,) = self._arm_names(cmd)
            spec = {name: {k: v for k, v in cmd.items() if k not in ("op", "arm", "speed", "angular_speed")}}
            extra = set()
        if extra:
            raise CommandError(f"unexpected field(s) {sorted(extra)}")
        goals = {}
        for name, values in spec.items():
            if name not in self.targets:
                raise CommandError(f"unknown arm {name!r}; arms: {list(self.targets)}")
            if not isinstance(values, Mapping) or not values:
                raise CommandError(f"{name}: give at least one of {list(self.info.arm(name).pose_labels) + ['gripper']}")
            arm = self.info.arm(name)
            unknown = [k for k in values if k not in (*arm.pose_labels, "gripper")]
            if unknown:
                raise CommandError(f"{name}: unknown field(s) {unknown}; fields: {list(arm.pose_labels) + ['gripper']}")
            target = self.targets[name]
            current = target.pose if self.mode[name] == "pose" else np.array(self.backend.state()[name].pose)
            assert current is not None
            pose = np.array(current, dtype=np.float64)
            for k, v in values.items():
                if k != "gripper":
                    pose[arm.pose_labels.index(k)] = _num(v, f"{name}.{k}")
            grip = _gripper_value(values["gripper"]) if "gripper" in values else target.gripper
            goals[name] = (pose, grip)
        return goals

    def _speed(self, cmd: Mapping[str, Any], key: str, default: float, cap: float, unit: str) -> float:
        value = _num(cmd.get(key, default), key)
        if not 0 < value <= cap:
            raise CommandError(f"{key} must be above 0 and at most {cap} {unit}")
        return value

    def _check_workspace(self, arm: ArmSpec, pose: np.ndarray) -> None:
        bad = [f"{k}={v:.4g} not in [{lo:.4g}, {hi:.4g}]" for k, v, lo, hi in zip(arm.pose_labels, pose, arm.low, arm.high)
               if not lo - 1e-9 <= v <= hi + 1e-9]
        if bad:
            raise CommandError(f"{arm.name}: outside the workspace: {'; '.join(bad)}; nothing moved")

    def _hold_targets(self) -> dict[str, ArmTarget]:
        out = {}
        for name, t in self.targets.items():
            if self.mode[name] == "joints":
                out[name] = ArmTarget(gripper=t.gripper, joints=np.array(t.joints))
            else:
                out[name] = ArmTarget(gripper=t.gripper, pose=np.array(t.pose))
        return out

    def _tick(self, targets: Mapping[str, ArmTarget]) -> None:
        if self.over:
            raise EpisodeOver()
        if self.max_steps is not None and self.steps >= self.max_steps:
            self.end("step_budget")
            raise EpisodeOver()
        if self.info.realtime:
            if self._rate is None:
                self._rate = motion.Rate(self.info.control_hz)
            else:
                self._rate.sleep()
        report = self.backend.step(targets)
        self.steps += 1
        if report.done:
            self.end(report.reason or "ended by the task")
            raise EpisodeOver()

    def _settle(self, goals: Mapping[str, tuple[np.ndarray, float]]) -> None:
        """Hold the goal until every arm is within tolerance or ``settle_s`` has passed."""
        for _ in range(round(self.settle_s * self.info.control_hz)):
            state = self.backend.state()
            if all(self._within(name, state[name].pose, goals[name][0]) for name in goals):
                return
            self._tick(self._hold_targets())

    def _within(self, name: str, pose: np.ndarray, goal: np.ndarray) -> bool:
        lin, ang = motion.pose_distance(self.info.arm(name).pose_labels, np.asarray(pose), goal)
        return lin <= self.tolerance_m and ang <= self.tolerance_rad

    def _arm_states(self, goals: Mapping[str, Any] | None = None) -> dict[str, Any]:
        state = self.backend.state()
        out = {}
        for name, s in state.items():
            arm = self.info.arm(name)
            row: dict[str, Any] = {
                "pose": {k: round(float(v), 4) for k, v in zip(arm.pose_labels, s.pose)},
                "gripper": round(float(s.gripper), 3),
            }
            target = self.targets[name]
            if self.mode[name] == "pose" and target.pose is not None:
                lin, ang = motion.pose_distance(arm.pose_labels, np.asarray(s.pose), target.pose)
                row["commanded"] = {k: round(float(v), 4) for k, v in zip(arm.pose_labels, target.pose)}
                row["error_mm"] = round(lin * 1000, 1)
                if len(arm.pose_labels) > 3:
                    row["error_deg"] = round(math.degrees(ang), 2)
            if s.joints is not None and arm.joint_names:
                row["joints_deg"] = {k: round(float(v), 2) for k, v in zip(arm.joint_names, s.joints)}
            if goals is None or name in goals:
                out[name] = row
        return out

    def _episode(self) -> dict[str, Any]:
        out: dict[str, Any] = {"over": self.over, "steps": self.steps,
                               "seconds": round(self.steps / self.info.control_hz, 2)}
        if self.max_steps is not None:
            out["steps_left"] = max(0, self.max_steps - self.steps)
        if self.over:
            out["reason"] = self.end_reason
        return out

    def _outcome(self) -> dict[str, Any]:
        outcome = dict(self.backend.outcome())
        if outcome.get("success") is None and self.judgement is not None:
            outcome["success"] = self.judgement["success"]
            outcome["judged_by"] = "operator"
        return outcome

    def result(self) -> dict[str, Any]:
        """For the verifier: the outcome once the episode is over (``status: running`` before)."""
        if not self.ready.is_set() or self.start_error:  # don't queue behind a reset that is still running
            return {"status": "starting" if not self.ready.is_set() else "failed", "error": self.start_error}
        return self._on_owner(self._result)

    def _result(self) -> dict[str, Any]:
        with self.lock:
            if not self.over:
                return {"status": "running" if self.ready.is_set() else "starting", "error": self.start_error}
            outcome = self._outcome()
            return {
                "status": "ended" if outcome.get("success") is not None else "awaiting_judgement",
                "end_reason": self.end_reason,
                "task": self.task,
                "seed": self.seed,
                "steps": self.steps,
                "robot_seconds": round(self.steps / self.info.control_hz, 2),
                "commands": self.commands,
                "refused": self.refused,
                "wall_s": round((self.ended_at or time.time()) - (self.started_at or time.time()), 1),
                "outcome": outcome,
                "judgement": self.judgement,
            }

    def _log(self, row: dict[str, Any]) -> None:
        if self.log_path is None:
            return
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        with self.log_path.open("a") as f:
            f.write(json.dumps({"t": round(time.time(), 3), **row}, default=str) + "\n")
