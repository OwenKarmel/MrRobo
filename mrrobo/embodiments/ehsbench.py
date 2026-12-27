"""inspect-robots ``Embodiment`` over an EHSBench task: two reBot B601-RS arms with Cartesian control.

EHSBench (the ``ehsbench`` package: ``ehsbench.arena.env.EHSBenchEnv``) takes absolute joint targets for both arms
and leaves Cartesian control to the harness. This embodiment declares a 12-D ``eef_abs_pose`` action, per arm
(``left_*`` then ``right_*``, :data:`ACTION_LABELS`)::

    x, y, z   the pinch point between the finger pads (m, EHSBench's table frame: origin on the tabletop midway
              between the arm bases, +x across the table away from the arms, +y the arms' left, +z up)
    yaw       the hand's turn about the vertical (rad): 0 has the fingers closing along y
    tilt      how far the hand leans from pointing straight down (rad), towards the ``yaw`` heading: 0 is a vertical
              hand (caps), ~0.6 the leaned grip that gets the fingers round a tube's body below its wider cap
    gripper   0 open (100 mm between the fingers) to 1 closed, in proportion; the fingers slew at 8.35 mm/s

so the unmodified agent policy offers ``move_to`` over it, and :class:`~mrrobo.embodiments.ehsbench_oracle.
EHSBenchOraclePolicy` drives the same action. Each step solves the arms' IK (``ehsbench.kinematics``, chained from
the last solution) and sends EHSBench's joint targets. Success is the EHSBench task's own success term.

Isaac imports are lazy: constructing the embodiment and reading ``.info`` work anywhere; ``reset``/``step`` need
Isaac Lab-Arena, ``ehsbench`` and a GPU.
"""

from __future__ import annotations

import logging
import math
from collections.abc import Iterator, Mapping
from typing import Any

import numpy as np

from mrrobo.embodiments.scene_spec import SceneSpec

logger = logging.getLogger(__name__)

EMBODIMENT = "ehsbench_b601rs"
"""``SceneSpec.embodiment`` of EHSBench tasks."""
ARMS = ("left", "right")
ARM_DIMS = ("x", "y", "z", "yaw", "tilt", "gripper")
ACTION_LABELS = tuple(f"{arm}_{dim}" for arm in ARMS for dim in ARM_DIMS)
ARM_SIZE = len(ARM_DIMS)
GRIPPER_OPEN_TRAVEL = 0.05
"""One finger's travel when open (m); 0 is closed (ehsbench.robot.GRIPPER_OPEN)."""
GRIPPER_SPEED = 0.008349
"""How fast each finger moves (m/s): the B601-RS gripper motor's top speed (EHSBench slews the target at it)."""
CONTROL_HZ = 30.0
"""EHSBench's control rate (ehsbench.rig.CONTROL_HZ)."""
CAMERAS = ("top", "left_wrist", "right_wrist", "side")
IMAGE_HW = (480, 640)
WORKSPACE_LOW = (0.0, -0.55, 0.0, -2 * math.pi, -0.3, 0.0)
WORKSPACE_HIGH = (0.60, 0.55, 0.40, 2 * math.pi, 1.75, 1.0)
"""Per-arm bounds of the action (both arms the same). Yaw spans two turns so that a hand orbiting a cap is never
wrapped mid-stroke; tilt reaches a level hand (pi/2)."""
IK_TOL = (2e-3, 0.03)
"""Position (m) and angle (rad) error at which an IK solution counts."""
MAX_JUMP = 0.6
"""Largest joint change (rad) accepted from a re-seeded IK solve in one step (a different arm configuration)."""
MAX_JOINT_STEP = 0.06
"""Largest joint-target change per control step (rad): 1.8 rad/s at 30 Hz, so no target jumps."""
GOTO_POS, GOTO_ANGLE = 0.02, 0.15
"""A target this far (m, rad) from the arm's previous target is a move *to* a pose, not a path being tracked: its IK
may take any arm configuration (MAX_JUMP does not apply), and the joints slew there at MAX_JOINT_STEP. A path is
tracked by sending targets closer together than this (a straight line at 0.1 m/s moves 3.3 mm a step)."""


def arm_slice(arm: str) -> slice:
    i = ARMS.index(arm)
    return slice(ARM_SIZE * i, ARM_SIZE * (i + 1))


def travel(gripper: float) -> float:
    """One finger's travel (m) for the action's gripper value (0 open .. 1 closed)."""
    return GRIPPER_OPEN_TRAVEL * (1.0 - float(np.clip(gripper, 0.0, 1.0)))


def gripper_value(finger_travel: float) -> float:
    """The action's gripper value for one finger's travel (m)."""
    return float(np.clip(1.0 - finger_travel / GRIPPER_OPEN_TRAVEL, 0.0, 1.0))


def hand_rotation(ik: Any, yaw: float, tilt: float) -> np.ndarray:
    """The pinch frame for ``yaw`` and ``tilt`` (``ArmIK.grasp_rotation``: lean towards +x, then turn about z)."""
    return ik.grasp_rotation(yaw=float(yaw), tilt=float(tilt))


def yaw_tilt(ik: Any, rot: np.ndarray) -> tuple[float, float]:
    """Inverse of :func:`hand_rotation` for a pinch frame: yaw from the fingers' closing axis (which the lean leaves
    horizontal), signed tilt from the approach axis. A wrist roll about the approach is folded into the yaw."""
    rot = np.asarray(rot, dtype=np.float64)
    down_closing = ik.down[:, 1]
    closing = rot[:, 1]
    yaw = math.atan2(closing[1], closing[0]) - math.atan2(down_closing[1], down_closing[0])
    yaw = math.remainder(yaw, 2 * math.pi)
    approach = rot[:, 0]
    heading = np.array([math.cos(yaw), math.sin(yaw), 0.0])
    tilt = math.atan2(float(approach @ heading), float(-approach[2]))
    return yaw, tilt


class ArmIKLayer:
    """Cartesian targets (the 12-D action) to EHSBench's 14 joint targets, one arm at a time.

    Each arm's IK is solved from its last joint solution, so a moving target is tracked without changing the arm's
    configuration; a target far from the last one (GOTO_POS, GOTO_ANGLE) is gone to in joint space, in whatever
    configuration reaches it; an unreachable target holds the arm where it is (``failed`` counts those steps)."""

    def __init__(self, iks: Mapping[str, Any], home: Mapping[str, np.ndarray]):
        self.iks = dict(iks)
        self.q = {arm: np.asarray(home[arm], dtype=np.float64).copy() for arm in ARMS}
        self._last: dict[str, np.ndarray | None] = {arm: None for arm in ARMS}
        self._goal = dict(self.q)
        self.failed = {arm: 0 for arm in ARMS}

    def reset(self, home: Mapping[str, np.ndarray]) -> None:
        self.q = {arm: np.asarray(home[arm], dtype=np.float64).copy() for arm in ARMS}
        self._last = {arm: None for arm in ARMS}
        self._goal = dict(self.q)
        self.failed = {arm: 0 for arm in ARMS}

    def solve_arm(self, arm: str, target: np.ndarray) -> np.ndarray:
        """Joint targets for one arm's ``[x, y, z, yaw, tilt]``: its IK goal, approached at most MAX_JOINT_STEP."""
        ik = self.iks[arm]
        pose = np.asarray(target[:5], dtype=np.float64)
        q = self.q[arm]
        last = self._last[arm]
        if last is not None and np.allclose(last, pose, atol=1e-7):
            goal = self._goal[arm]
        else:
            rot = hand_rotation(ik, pose[3], pose[4])
            goal, perr, aerr = ik.solve(pose[:3], rot, q, iters=80)
            if perr > IK_TOL[0] or aerr > IK_TOL[1]:
                other = ik.reach(pose[:3], rot, q, tol=IK_TOL)
                goto = last is None or (float(np.linalg.norm(pose[:3] - last[:3])) > GOTO_POS
                                        or float(np.abs(pose[3:5] - last[3:5]).max()) > GOTO_ANGLE)
                if other is not None and (goto or float(np.abs(other - q).max()) <= MAX_JUMP):
                    goal = other
                else:
                    self.failed[arm] += 1
                    goal = q
            self._last[arm] = pose
            self._goal[arm] = goal
        step = goal - q   # all joints arrive together: a straight line in joint space, not one joint at a time
        biggest = float(np.abs(step).max())
        if biggest > MAX_JOINT_STEP:
            step *= MAX_JOINT_STEP / biggest
        self.q[arm] = q + step
        return self.q[arm]

    def joint_action(self, target: np.ndarray) -> np.ndarray:
        """EHSBench's action (14): each arm's joint1..joint6 and its finger travel."""
        out = []
        for arm in ARMS:
            t = np.asarray(target, dtype=np.float64)[arm_slice(arm)]
            out += list(self.solve_arm(arm, t)) + [travel(t[5])]
        return np.asarray(out, dtype=np.float64)


class _LazyImages(Mapping[str, np.ndarray]):
    """Camera frames rendered on first access, and only while their observation is the latest."""

    def __init__(self, owner: EHSBenchEmbodiment, step_id: int):
        self._owner, self._step_id = owner, step_id
        self._cache: dict[str, np.ndarray] | None = None

    def _frames(self) -> dict[str, np.ndarray]:
        if self._cache is None:
            self._cache = self._owner._render() if self._step_id == self._owner._step_id else {}
        return self._cache

    def __getitem__(self, key: str) -> np.ndarray:
        return self._frames()[key]

    def __iter__(self) -> Iterator[str]:
        return iter(self._frames())

    def __len__(self) -> int:
        return len(self._frames())


class EHSBenchEmbodiment:
    """One EHSBench task (``spec.arena_env`` is ``ehsbench:<task id>``) in Isaac Sim, driven by the 12-D action."""

    def __init__(self, scene: str | SceneSpec, *, device: str = "cuda:0", headless: bool = True,
                 privileged: bool = False, cameras: bool = True, env: Any | None = None) -> None:
        """``scene``: a SceneSpec, a task dir or scene.json, or an EHSBench task id (:func:`scene_spec`). ``env``: an
        already built ``EHSBenchEnv`` (or a stand-in) for this task to drive instead of building one; it stays the
        caller's to close."""
        from inspect_robots import (
            ActionSemantics,
            Box,
            CameraSpec,
            EmbodimentInfo,
            ObservationSpace,
            StateField,
            StateSpec,
        )

        self.spec = scene if isinstance(scene, SceneSpec) else load_spec(scene)
        assert self.spec.arena_env.startswith("ehsbench:"), f"not an EHSBench task: {self.spec.arena_env}"
        self.task_id = self.spec.arena_env.removeprefix("ehsbench:")
        self.device, self.headless, self.privileged, self.cameras = device, headless, privileged, cameras
        self.low = np.asarray(self.spec.workspace_low, dtype=np.float64)
        self.high = np.asarray(self.spec.workspace_high, dtype=np.float64)
        self.info = EmbodimentInfo(
            name="mrrobo_ehsbench",
            action_space=Box(
                shape=(len(ACTION_LABELS),), low=self.low, high=self.high,
                semantics=ActionSemantics(control_mode="eef_abs_pose", rotation_repr="none", gripper="continuous",
                                          frame="base", dim_labels=ACTION_LABELS),
            ),
            observation_space=ObservationSpace(
                cameras=tuple(CameraSpec(name, *IMAGE_HW, 3) for name in CAMERAS) if cameras else (),
                state=StateSpec(fields=(StateField("eef_state", (len(ACTION_LABELS),), "m,m,m,rad,rad,1 per arm"),)),
            ),
            control_hz=self.spec.control_hz,
            is_simulated=True,
            capabilities=frozenset({"seedable", "resettable", "privileged_success", "renderable"}),
            docs=(
                "Two reBot B601-RS arms at a lab bench. Coordinates are meters in the table frame: origin on the "
                "tabletop midway between the arm bases (left arm at y=+0.30, right arm at y=-0.30), +x across the "
                "table away from the arms, +y to the arms' left, +z up. Per arm: x, y, z of the point between the "
                "finger pads; yaw turns the hand about the vertical (0: fingers close along y; + is anticlockwise "
                "seen from above, which unscrews a cap); tilt leans the hand from straight down towards its yaw "
                "heading; gripper 0 open (100 mm) to 1 closed, slow (8 mm/s per finger). "
                f"Cameras: {', '.join(CAMERAS)}."
            ),
            environment_id=f"ehsbench:{self.task_id}",
        )
        self._scores = None
        self._app = None
        self._env: Any | None = env
        self._owns_env = env is None
        self._ik: ArmIKLayer | None = None
        self._step_id = 0
        self._env_step = 0
        self._target: np.ndarray | None = None
        self._last_state: Any | None = None

    # ------------------------------------------------------------------ bring-up

    def set_scene(self, spec: SceneSpec) -> None:
        if spec.arena_env != self.spec.arena_env:
            raise ValueError("Create a new EHSBench embodiment when the task changes")
        self.spec = spec

    def release_scene(self):
        """Keep the worker's Isaac app alive across task changes."""
        if self._env is not None and self._owns_env:
            self._app = self._env.app
            if self._env.realtime is not None:
                self._env.realtime.close()
            self._env.env.close()
            self._env = self._ik = None
        return self._app

    def _ensure_env(self) -> Any:
        from ehsbench import rig

        if self._env is None:
            from ehsbench.arena.env import EHSBenchEnv

            self._env = EHSBenchEnv(self.task_id, headless=self.headless, cameras=self.cameras, device=self.device, app=self._app)
        if self._ik is None:
            self._ik = ArmIKLayer(self._env.ik, {arm: np.asarray(rig.HOME_Q[arm]) for arm in ARMS})
        return self._env

    def _render(self) -> dict[str, np.ndarray]:
        return self._env.images() if self._env is not None and self.cameras else {}

    # ------------------------------------------------------------------ observation

    def _eef_state(self, state: Any) -> np.ndarray:
        out = []
        for arm in ARMS:
            a = state.arms[arm]
            yaw, tilt = yaw_tilt(self._env.ik[arm], a.pinch_rot)
            out += [*np.asarray(a.pinch_pos, dtype=np.float64), yaw, tilt, gripper_value(a.gripper)]
        return np.asarray(out, dtype=np.float64)

    def _privileged(self, state: Any) -> dict[str, Any]:
        """Planning snapshot for the scripted oracle (``privileged=True``), table frame, as
        :meth:`ArenaEmbodiment._privileged` gives DROID's oracle.

        ``objects``: the ``vessel``'s and ``cap``'s origin ``pos``, ``quat`` (x y z w) and ``speed``. ``racks``: each
        rack's ``pos`` and ``yaw`` (``rack``; ``source``/``destination`` for pick_place). ``destinations``:
        ``{"vessel": [[x, y, z], ...]}`` where the vessel may come to rest (each well of the destination rack at its
        floor, or the middle of the destination's taped section). ``table_z``. ``completion``: per goal (one, the
        vessel), the task's own success term now. ``sequential``: False.
        """
        from ehsbench import geometry as geo
        from ehsbench.tasks import success

        env = self._env

        def body(name: str) -> dict[str, Any]:
            b = state.objects[name]
            return {"pos": np.asarray(b.pos, dtype=np.float64).copy(), "quat": np.asarray(b.quat, dtype=np.float64).copy(),
                    "speed": float(np.linalg.norm(getattr(b, "lin_vel", np.zeros(3))))}

        def yaw(name: str) -> float:
            x, y, z, w = state.objects[name].quat
            return math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))

        racks = {}
        for name in ("rack", "source_rack", "destination_rack"):
            if name in state.objects:
                racks[name.removesuffix("_rack") or "rack"] = {"pos": body(name)["pos"], "yaw": yaw(name)}
        destinations: dict[str, list] = {}
        if env.spec.capability == "pick_place":
            if "destination" in racks:
                r = racks["destination"]
                wells = geo.rack_wells(r["pos"][:2], r["yaw"])
                destinations["vessel"] = [np.array([x, y, geo.RACK_FLOOR]) for x, y in wells]
            elif "destination_square" in state.objects:
                destinations["vessel"] = [np.array([*body("destination_square")["pos"][:2], 0.0])]
        return {
            "objects": {name: body(name) for name in ("vessel", "cap") if name in state.objects},
            "racks": racks,
            "destinations": destinations,
            "table_z": 0.0,
            "completion": [bool(success(state, env.layout, env.spec))],
            "sequential": False,
        }

    def _observation(self, state: Any, instruction: str | None) -> Any:
        from inspect_robots import Observation

        self._step_id += 1
        extra: dict[str, Any] = {"env_step": self._env_step}
        if self.privileged:
            extra["privileged"] = self._privileged(state)
        return Observation(images=_LazyImages(self, self._step_id), state={"eef_state": self._eef_state(state)},
                           instruction=instruction, extra=extra)

    # ------------------------------------------------------------------ callers that step the env themselves

    def begin_episode(self, state: Any, instruction: str | None = None) -> Any:
        """The first observation of an episode the caller has reset (``env.reset(seed)`` returned ``state``)."""
        self._ensure_env()
        self._ik.reset({arm: np.asarray(state.arms[arm].q, dtype=np.float64) for arm in ARMS})
        self._env_step = 0
        self._target = self._eef_state(state)
        self._last_state = state
        return self._observation(state, instruction)

    def observe(self, state: Any) -> Any:
        """The observation of ``state``, the result of the caller's last ``env.step(joint_action(...))``."""
        self._env_step += 1
        self._last_state = state
        return self._observation(state, None)

    def joint_action(self, data: Any) -> np.ndarray:
        """EHSBenchEnv's 14 joint targets for one 12-D action (the IK layer's next step)."""
        self._ensure_env()
        target = np.clip(np.asarray(data, dtype=np.float64), self.low, self.high)
        self._target = target
        return self._ik.joint_action(target)

    # ------------------------------------------------------------------ Embodiment protocol

    def reset(self, scene: Any, *, seed: int | None = None) -> Any:
        env = self._ensure_env()
        seed = int((getattr(scene, "metadata", None) or {}).get("seed", 0 if seed is None else seed))
        from ehsbench.scoring import ScoreReader

        state = env.reset(seed)
        self._scores = ScoreReader(env, state)
        logger.info("[ehsbench] %s seed %d: layout %s", self.task_id, seed, env.layout.to_json())
        return self.begin_episode(state, getattr(scene, "instruction", None))

    def step(self, action: Any) -> Any:
        from inspect_robots import StepResult

        env = self._ensure_env()
        result = env.step(self.joint_action(action.data))
        reward = self._scores.read(result)
        score = self._scores.score
        progress = score.progress
        flags = {key: value >= 1. for key, value in progress.items()}
        return StepResult(
            observation=self.observe(result.state), reward=reward,
            terminated=bool(result.success),
            termination_reason="success" if result.success else None,
            truncated=bool(result.truncated) and not result.success,
            info={"success": score.success, "subtasks": flags, "progress": progress,
                  "ehsbench": score.as_dict(), "ik_failed": dict(self._ik.failed)},
        )

    def close(self) -> None:
        if self._env is not None and self._owns_env:
            self._env.close()
        self._env = None


def scene_spec(task: str) -> SceneSpec:
    """The SceneSpec of EHSBench task ``task`` (an ``ehsbench.tasks.TASKS`` id): its instruction, the vessel as the one
    goal object, the rig's cameras and control rate, and this embodiment's action bounds."""
    from ehsbench.tasks import TASKS

    from mrrobo.embodiments.scene_spec import Camera, Goal

    t = TASKS[task]
    destination = {"pick_place": "destination_rack" if t.vessel == "tube_50ml" else "destination_square"}.get(
        t.capability)
    return SceneSpec(
        task_name=f"ehsbench_{t.id}", instruction=t.instruction, arena_env=f"ehsbench:{t.id}", arena_args=(),
        goals=(Goal("vessel", destination),), embodiment=EMBODIMENT,
        cameras=tuple(Camera(name, f"{name}_camera", IMAGE_HW[1]) for name in CAMERAS),
        max_tool_calls=1000, max_env_steps=int(t.episode_length_s * CONTROL_HZ), control_hz=CONTROL_HZ,
        workspace_low=WORKSPACE_LOW * 2, workspace_high=WORKSPACE_HIGH * 2, metadata={"ehsbench_task": t.id})


def load_spec(scene: str) -> SceneSpec:
    """A SceneSpec from a task dir or scene.json, or from an EHSBench task id (``lift_tube`` or ``ehsbench:lift_tube``)."""
    from ehsbench.tasks import TASKS

    task = str(scene).removeprefix("ehsbench:")
    return scene_spec(task) if task in TASKS else SceneSpec.load(scene)


def _flag(value: Any) -> bool:
    return value if isinstance(value, bool) else str(value).strip().lower() in ("1", "true", "yes")


def ehsbench_embodiment(scene: str, *, privileged: Any = False, headless: Any = True, cameras: Any = True,
                        device: str = "cuda:0") -> EHSBenchEmbodiment:
    """Registry factory (entry point ``mrrobo_ehsbench``): ``-E scene=<task dir or scene.json>``."""
    return EHSBenchEmbodiment(scene, privileged=_flag(privileged), headless=_flag(headless), cameras=_flag(cameras),
                              device=device)
