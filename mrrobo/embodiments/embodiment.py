"""inspect-robots ``Embodiment`` over an Isaac Lab-Arena environment with Cartesian control.

Declares a 5-D ``eef_abs_pose`` action ``[x, y, z, yaw, gripper]`` (``ACTION_LABELS``), so the
Inspect Robots agent policy offers ``move_to``. Each absolute target is converted by the IK layer
(``ik_layer``) into the native action of ``franka_ik`` (relative differential IK), or of any
absolute-IK embodiment. Every step also reports partial-credit flags computed from simulator state
in ``StepResult.info["subtasks"]``; full success is the Arena task's own ``success`` term.

Isaac imports are lazy, as in inspect-robots-isaacsim: constructing the embodiment and reading
``.info`` work anywhere; ``reset``/``step`` need the Arena runtime and a GPU.
"""

from __future__ import annotations

import fcntl
import hashlib
import itertools
import json
import logging
import os
import sys
import tempfile
from collections.abc import Iterator, Mapping
from pathlib import Path
from typing import Any

import numpy as np

from mrrobo.embodiments import geometry as geo
from mrrobo.embodiments.confinement import Trial, checked_target
from mrrobo.embodiments.grasp import footprint, sample_mesh_surface
from mrrobo.embodiments.pick_place import Receptacle
from mrrobo.embodiments.predicates import SubtaskTracker, WorldState
from mrrobo.embodiments.progress import ProgressTracker
from mrrobo.embodiments.scene_spec import ACTION_LABELS, SceneSpec

logger = logging.getLogger(__name__)

_ACTIVE_APP: Any | None = None
_ENV_BUILDS = itertools.count()
SETTLE_STEPS = 15
"""Minimum steps to settle after reset and jitter."""
SETTLE_MAX_STEPS = 250
SETTLE_SPEED = 0.01
"""Objects count as settled once every one moves slower than this (m/s) for SETTLE_STEPS steps.
A fixed short settle let a block still be falling when the oracle and the tracker read its pose."""
SURFACE_SAMPLES = 2000
SURFACE_DENSITY = 40000.0
MAX_SURFACE_SAMPLES = 20000
"""Large meshes (bins) get one sample per 0.25 cm^2, so a footprint the size of a can still holds
samples of the floor it would land on."""
ROBOTIQ_STROKE = 0.085
ROBOTIQ_CLOSED_RAD = 0.8
"""Approximate linear map from the Robotiq ``finger_joint`` angle to the opening between the pads."""
EPISODE_LENGTH_S = 3600.0
"""Arena's own timeout is disabled; inspect-robots' max_steps bounds the episode."""


def arena_root() -> Path:
    """Arena checkout: ``$ARENA_ROOT``, else the installed ``isaaclab_arena`` package's parent, else
    ``IsaacLab-Arena`` under the root (``mrrobo.paths``)."""
    root = os.environ.get("ARENA_ROOT")
    if root:
        return Path(root)
    try:
        import isaaclab_arena
    except ImportError:
        from mrrobo import paths

        return paths.arena_root()
    return Path(isaaclab_arena.__file__).resolve().parent.parent


LAYOUT_BLOCK = 25
"""Consecutive seeds whose object layouts are solved together."""


def layout_key(parts: Any) -> str:
    return hashlib.sha256(json.dumps(parts).encode()).hexdigest()[:12]


def layout_cache_name(spec: SceneSpec, names, block: int) -> str:
    key = [spec.arena_env, list(spec.arena_args), spec.embodiment, sorted(names), LAYOUT_BLOCK]
    return f"{spec.task_name}-{layout_key(key)}-{block}"


def layout_cache_path(name: str) -> Path:
    root = Path(os.environ.get("MRROBO_LAYOUT_CACHE") or
                Path(os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache") / "mrrobo/layouts")
    return root / f"{name}.json"


def cached_layouts(name: str, solve: Any) -> list[dict[str, Any]]:
    """The layouts saved as ``name``, or ``solve()``'s, saved. One process solves; others wait for it."""
    path = layout_cache_path(name)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.with_suffix(".lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if not path.exists():
            tmp = path.with_suffix(".tmp")
            tmp.write_text(json.dumps(solve()))
            tmp.rename(path)
    return json.loads(path.read_text())


def arena_argv(spec: SceneSpec, num_envs: int = 1) -> list[str]:
    """Arena CLI arguments that build ``spec``'s environment with ``spec.embodiment``."""
    argv = ["--num_envs", str(num_envs), "--enable_cameras"]
    if spec.arena_env.startswith("spec:"):
        return argv + ["--env_spec", str(graph_spec_with_embodiment(spec.arena_env, spec.embodiment))]
    return argv + [spec.arena_env, *spec.arena_args, "--embodiment", spec.embodiment]


OWN_SPECS = "mrrobo/"
"""``spec:`` paths that start with this are MrRobo's own task files (``mrrobo/tasks/robolab``), not Arena's."""
ROBOLAB_TASKS = "isaaclab_arena_environments/robolab/tasks"


def graph_spec_source(arena_env: str) -> Path:
    """The file behind ``spec:<path>``: under ``ARENA_ROOT``, or one of MrRobo's own (:data:`OWN_SPECS`),
    copied with its ``external_yaml`` entries resolved as if it lay in Arena's RoboLab task directory."""
    import yaml

    path = arena_env.removeprefix("spec:")
    if not path.startswith(OWN_SPECS):
        return arena_root() / path
    source = Path(__file__).resolve().parents[2] / path
    data = yaml.safe_load(source.read_text())
    includes = data.get("external_yaml", [])
    includes = [includes] if isinstance(includes, str) else includes
    data["external_yaml"] = [str((arena_root() / ROBOLAB_TASKS / name).resolve()) for name in includes]
    out = Path(tempfile.mkdtemp(prefix="mrrobo-own-spec-")) / source.name
    out.write_text(yaml.safe_dump(data, sort_keys=False))
    return out


def graph_spec_with_embodiment(arena_env: str, embodiment: str) -> Path:
    """Copy of a graph-spec task (``spec:<path>``, see :func:`graph_spec_source`) driven by ``embodiment``.

    Resolve the graph before replacing the embodiment. RoboLab defines the DROID arm in an
    included scene, and Arena rejects duplicate values when it merges the files.
    """
    import yaml
    from isaaclab_arena.environment_spec.arena_env_graph_yaml_loader import load_env_graph_spec_dict

    source = graph_spec_source(arena_env)
    data = load_env_graph_spec_dict(source)
    entity_id = (data.get("embodiment") or {}).get("id", "robot")
    data["embodiment"] = {"id": entity_id, "registry_name": embodiment, "params": {}}
    out = Path(tempfile.mkdtemp(prefix="mrrobo-spec-")) / source.name
    out.write_text(yaml.safe_dump(data, sort_keys=False))
    return out


class _LazyImages(Mapping[str, np.ndarray]):
    """Camera frames read from the sensors on first access, and only while still current.

    The rollout keeps every intermediate observation in its record; reading frames lazily means
    only the observations the agent actually looks at are copied off the GPU.
    """

    def __init__(self, owner: ArenaEmbodiment, step_id: int):
        self._owner = owner
        self._step_id = step_id
        self._cache: dict[str, np.ndarray] | None = None

    def _frames(self) -> dict[str, np.ndarray]:
        if self._cache is None:
            if self._step_id != self._owner._step_id:
                self._cache = {}
            else:
                self._cache = self._owner._read_cameras()
        return self._cache

    def __getitem__(self, key: str) -> np.ndarray:
        return self._frames()[key]

    def __iter__(self) -> Iterator[str]:
        return iter(self._frames())

    def __len__(self) -> int:
        return len(self._frames())


class _LazyPrivileged(Mapping[str, Any]):
    """:meth:`ArenaEmbodiment._privileged`, computed on first access.

    Every control step makes an observation, but the oracle reads the snapshot only at the end of a
    motion. Read it while its observation is the latest one: it reports the state at first access.
    """

    def __init__(self, owner: ArenaEmbodiment):
        self._owner = owner
        self._data: dict[str, Any] | None = None

    def _snapshot(self) -> dict[str, Any]:
        if self._data is None:
            self._data = self._owner._privileged()
        return self._data

    def __getitem__(self, key: str) -> Any:
        return self._snapshot()[key]

    def __iter__(self) -> Iterator[str]:
        return iter(self._snapshot())

    def __len__(self) -> int:
        return len(self._snapshot())


class ArenaEmbodiment:
    def __init__(
        self,
        scene: str | Path | SceneSpec,
        *,
        device: str = "cuda:0",
        headless: bool = True,
        privileged: bool = False,
    ) -> None:
        self.spec = scene if isinstance(scene, SceneSpec) else SceneSpec.load(scene)
        self.device = device
        self.headless = headless
        self.privileged = privileged
        self.info = self._describe()
        self._env: Any | None = None
        self._env_key: tuple | None = None
        self._torch: Any | None = None
        self._amap: Any | None = None
        self._tracker = SubtaskTracker(self.spec)
        self._progress = ProgressTracker(self.spec)
        self._step_id = 0
        self._trial = Trial()
        self._start_quat_r: np.ndarray | None = None
        self._finger_heading = 0.0
        self._table_z = 0.0
        self._gripper_closed = False
        self._local_points: dict[str, np.ndarray | None] = {}

    def _describe(self) -> Any:
        from inspect_robots import (
            ActionSemantics,
            Box,
            CameraSpec,
            EmbodimentInfo,
            ObservationSpace,
            StateField,
            StateSpec,
        )

        low = np.asarray(self.spec.workspace_low, dtype=np.float64)
        high = np.asarray(self.spec.workspace_high, dtype=np.float64)
        return EmbodimentInfo(
            name="mrrobo_franka",
            action_space=Box(
                shape=(len(ACTION_LABELS),),
                low=low,
                high=high,
                semantics=ActionSemantics(
                    control_mode="eef_abs_pose",
                    rotation_repr="none",
                    gripper="binary",
                    frame="base",
                    dim_labels=ACTION_LABELS,
                ),
            ),
            observation_space=ObservationSpace(
                cameras=tuple(CameraSpec(c.name, c.px, c.px, 3) for c in self.spec.cameras),
                state=StateSpec(fields=(StateField("eef_state", (len(ACTION_LABELS),), "m,m,m,rad,1"),)),
            ),
            control_hz=self.spec.control_hz,
            is_simulated=True,
            capabilities=frozenset({"seedable", "resettable", "privileged_success", "renderable"}),
            docs=(
                "Franka Panda arm over a tabletop. Coordinates are meters in the robot base frame: "
                "+x away from the robot, +y to the robot's left, +z up. yaw turns the gripper about "
                "the vertical axis (0 = start orientation). gripper: 0 open, 1 closed. "
                f"Cameras: {', '.join(c.name for c in self.spec.cameras)}."
            ),
            environment_id=f"arena:{self.spec.arena_env}",
        )

    # ------------------------------------------------------------------ Isaac bring-up

    def _ensure_app(self) -> None:
        global _ACTIVE_APP
        if _ACTIVE_APP is None:
            from isaaclab.app import AppLauncher

            _ACTIVE_APP = AppLauncher(headless=self.headless, enable_cameras=True, device=self.device).app
        import torch

        self._torch = torch

    view: dict[str, Any] | None = None
    """Scene-camera randomization of the next episodes: ``{"mode": "random" | "held_out" | "nominal",
    "seed": [ints]}``; None leaves the camera alone."""
    prelude: Any = None
    """``prelude(observation) -> [x, y, z, yaw, gripper] | None``: where the hand starts the episode
    (it is driven there, over everything on the table, before step 0)."""
    _nominal_view: Any = None

    def _apply_view(self) -> None:
        from mrrobo.embodiments.cameras import random_view

        if self.view is None:
            return
        torch = self._torch
        name = next(c.sensor for c in self.spec.cameras if c.name != "wrist")
        sensor = self._scene().sensors[name]
        if self._nominal_view is None or self._nominal_view[0] is not sensor:
            pose = [torch.as_tensor(geo.to_np(getattr(v, "torch", v)).copy(), device=self.device)
                    for v in (sensor.data.pos_w, sensor.data.quat_w_ros)]
            self._nominal_view = (sensor, *pose)
        if self.view["mode"] == "nominal":
            sensor.set_world_poses(self._nominal_view[1], self._nominal_view[2], convention="ros")
            return
        robot = self._scene()["robot"].data
        origins = list(zip(geo.to_np(robot.root_pos_w), geo.to_np(robot.root_quat_w), strict=True))
        pts = random_view(np.random.default_rng(self.view["seed"]), self.view["mode"] == "held_out")
        eye, target = (torch.as_tensor(np.stack([pos + geo.quat_rotate(quat, p) for pos, quat in origins]),
                                       dtype=torch.float32, device=self.device) for p in pts)
        sensor.set_world_poses_from_view(eye, target)

    def _drive_to(self, env: Any, target: np.ndarray) -> None:
        """Up, across above everything on the table, down; then hold until the arm has arrived."""
        target = np.clip(np.asarray(target, dtype=np.float64), self.spec.workspace_low, self.spec.workspace_high)
        here = self._eef_state().astype(np.float64)
        top = max([float(hi[2]) for _, _, hi in self._obstacles_r()] + [self._table_z])
        safe = min(max(top + 0.06, here[2], target[2]), float(self.spec.workspace_high[2]))
        for goal in ([here[0], here[1], safe, here[3], 0.0], [target[0], target[1], safe, target[3], 0.0], target):
            goal = np.asarray(goal, dtype=np.float64)
            start = here.copy()
            n = int(np.ceil(max(np.linalg.norm(goal[:3] - start[:3]) / 0.03, abs(goal[3] - start[3]) / 0.12, 1)))
            for i in range(n):
                env.step(self._native_action(start + (goal - start) * (i + 1) / n))
            here = goal
        for _ in range(15):
            env.step(self._native_action(here))

    def set_scene(self, spec: SceneSpec) -> None:
        """Switch to another task; the Arena env is rebuilt only if its definition changed."""
        self._trial = Trial()
        self.spec = spec
        self.info = self._describe()
        self._tracker = SubtaskTracker(spec)
        self._progress = ProgressTracker(spec)

    _num_envs = 1

    def _build_env_cfg(self, builder: Any):
        """Build the construction placement pool and scene configuration."""
        return builder.build_env_cfg()

    def _configure_env(self, env_cfg: Any) -> None:
        """Optional scene configuration before Gym registration."""

    def _ensure_env(self) -> Any:
        key = (self.spec.arena_env, self.spec.arena_args, self.spec.embodiment, self.spec.cameras)
        if self._env is not None and self._env_key == key:
            return self._env
        self._ensure_app()
        if self._env is not None:
            self._env.close()
            self._env = None
        from isaaclab_arena_environments.cli import (
            get_arena_builder_from_cli,
            get_isaaclab_arena_environments_cli_parser,
        )

        import mrrobo.embodiments.franka_abs_ik  # noqa: F401  (registers the embodiment with Arena)
        from mrrobo.embodiments.cameras import add_cameras
        from mrrobo.embodiments.ik_layer import read_action_map, set_tcp_offset

        argv = arena_argv(self.spec, self._num_envs)
        # Arena's parser reads sys.argv while it is built (graph specs register their override flags).
        saved, sys.argv = sys.argv, ["mrrobo", *argv]
        try:
            args = get_isaaclab_arena_environments_cli_parser().parse_args(argv)
        finally:
            sys.argv = saved
        builder = get_arena_builder_from_cli(args)
        env_cfg, env_kwargs = self._build_env_cfg(builder)
        env_cfg.episode_length_s = EPISODE_LENGTH_S
        recorders = getattr(env_cfg, "recorders", None)
        if recorders is not None:  # Arena names the file to the second: parallel workers collide on its lock
            recorders.dataset_export_dir_path = str(Path(tempfile.gettempdir()) / "mrrobo-recorder")
            recorders.dataset_filename = f"dataset_pid{os.getpid()}_{next(_ENV_BUILDS)}"
        set_tcp_offset(env_cfg)
        add_cameras(env_cfg, self.spec.cameras)
        self._configure_env(env_cfg)
        env = builder.make_registered(env_cfg=env_cfg, env_kwargs=env_kwargs)
        self._env, self._env_key, self._amap = env, key, read_action_map(env)
        self._local_points = {}
        return env

    # ------------------------------------------------------------------ state readout

    def _scene(self) -> Any:
        return self._env.unwrapped.scene

    def _scene_key(self, name: str) -> str:
        if self.spec.arena_env == "pick_and_place_maple_table":
            args = self.spec.arena_args
            for flag, entity in (("--pick_up_object", "pick_up_object"), ("--destination_location", "destination_location")):
                if flag in args and name == args[args.index(flag) + 1]:
                    return entity
        return name

    def _entity(self, name: str) -> Any:
        return self._scene()[self._scene_key(name)]

    def _entity_prim(self, name: str) -> Any:
        """The entity's rigid-body prim in env 0 (the frame ``root_pos_w``/``root_quat_w`` report)."""
        import re

        from pxr import Usd, UsdPhysics

        stage = self._env.unwrapped.sim.stage
        path = self._entity(name).cfg.prim_path.replace("{ENV_REGEX_NS}", "/World/envs/env_0")
        prim = stage.GetPrimAtPath(path)
        if not prim.IsValid():
            prim = next((p for p in stage.Traverse() if re.fullmatch(path, str(p.GetPath()))), None)
            assert prim is not None, f"no prim matches {path}"
        for candidate in Usd.PrimRange(prim, Usd.TraverseInstanceProxies()):
            if candidate.HasAPI(UsdPhysics.RigidBodyAPI):
                return candidate
        return prim

    def _surface_points_local(self, name: str) -> np.ndarray | None:
        """Surface samples of ``name``'s render meshes in its rigid-body frame (cached per env)."""
        if name in self._local_points:
            return self._local_points[name]
        from pxr import Usd, UsdGeom

        points = None
        try:
            body = self._entity_prim(name)
            cache = UsdGeom.XformCache(Usd.TimeCode.Default())
            world_to_body = cache.GetLocalToWorldTransform(body).RemoveScaleShear().GetInverse()
            verts, counts, indices = [], [], []
            offset = 0
            for prim in Usd.PrimRange(body, Usd.TraverseInstanceProxies()):
                if not prim.IsA(UsdGeom.Mesh) or UsdGeom.Imageable(prim).ComputePurpose() == UsdGeom.Tokens.guide:
                    continue
                mesh = UsdGeom.Mesh(prim)
                pts = mesh.GetPointsAttr().Get()
                if pts is None or len(pts) == 0:
                    continue
                to_body = np.asarray(cache.GetLocalToWorldTransform(prim) * world_to_body, dtype=np.float64)
                p = np.asarray(pts, dtype=np.float64)
                verts.append(np.c_[p, np.ones(len(p))] @ to_body[:, :3])
                counts.append(np.asarray(mesh.GetFaceVertexCountsAttr().Get(), dtype=np.int64))
                indices.append(np.asarray(mesh.GetFaceVertexIndicesAttr().Get(), dtype=np.int64) + offset)
                offset += len(p)
            if verts:
                points = sample_mesh_surface(np.concatenate(verts), np.concatenate(counts),
                                             np.concatenate(indices), SURFACE_SAMPLES, np.random.default_rng(0),
                                             density=SURFACE_DENSITY, max_n=MAX_SURFACE_SAMPLES)
                lo, hi = points.min(axis=0), points.max(axis=0)
                logger.info("%s: local bounds %s .. %s (size %s)", name, lo.round(4), hi.round(4), (hi - lo).round(4))
        except Exception:  # noqa: BLE001  (fall back to the origin-based plan, but say so)
            logger.exception("could not read the geometry of %s; using its origin", name)
        self._local_points[name] = points
        return points

    def _surface_points_r(self, name: str) -> np.ndarray | None:
        local = self._surface_points_local(name)
        if local is None:
            return None
        pos, quat, _ = self._entity_pose_r(name)
        return pos + local @ geo.quat_to_matrix(quat).T

    def _box_r(self, name: str) -> geo.Box | None:
        local = self._surface_points_local(name)
        if local is None:
            return None
        pos, quat, _ = self._entity_pose_r(name)
        return geo.Box(pos, quat, local.min(axis=0), local.max(axis=0))

    def _root(self) -> tuple[np.ndarray, np.ndarray]:
        robot = self._scene()["robot"]
        return geo.to_np(robot.data.root_pos_w)[0], geo.to_np(robot.data.root_quat_w)[0]

    def _tcp_pose_r(self) -> tuple[np.ndarray, np.ndarray]:
        robot = self._scene()["robot"]
        body = self._amap.body_name
        idx = robot.find_bodies(body)[0][0]
        hand_pos = geo.to_np(robot.data.body_pos_w)[0, idx]
        hand_quat = geo.to_np(robot.data.body_quat_w)[0, idx]
        root_pos, root_quat = self._root()
        tcp_w = hand_pos + geo.quat_rotate(hand_quat, np.asarray(self._amap.tcp_offset))
        pos_r, quat_r = geo.world_to_root(tcp_w, hand_quat, root_pos, root_quat)
        return pos_r, quat_r

    def _finger_opening(self) -> float:
        robot = self._scene()["robot"]
        if "finger_joint" in robot.joint_names:  # Robotiq 2F-85: 0 rad = 85 mm open, ~0.8 rad = shut
            q = float(geo.to_np(robot.data.joint_pos)[0, robot.joint_names.index("finger_joint")])
            return ROBOTIQ_STROKE * max(0.0, 1.0 - q / ROBOTIQ_CLOSED_RAD)
        ids = robot.find_joints("panda_finger.*")[0]
        return float(geo.to_np(robot.data.joint_pos)[0, ids].sum())

    def _entity_pose_r(self, name: str) -> tuple[np.ndarray, np.ndarray, float]:
        entity = self._entity(name)
        root_pos, root_quat = self._root()
        pos_w = geo.to_np(entity.data.root_pos_w)[0]
        quat_w = geo.to_np(entity.data.root_quat_w)[0]
        vel = getattr(entity.data, "root_lin_vel_w", None)
        speed = float(np.linalg.norm(geo.to_np(vel)[0])) if vel is not None else 0.0
        pos_r, quat_r = geo.world_to_root(pos_w, quat_w, root_pos, root_quat)
        return pos_r, quat_r, speed

    def _destination_pos_r(self, goal: Any) -> np.ndarray:
        """Receptacle ``[x, y, top_z]``: footprint centre and rim height, in the robot frame."""
        if goal.destination_prim is None:
            points = self._surface_points_r(goal.destination)
            if points is None:
                return self._entity_pose_r(goal.destination)[0]
            xy, top = footprint(points)
            return np.array([xy[0], xy[1], top])
        from pxr import Usd, UsdGeom

        stage = self._env.unwrapped.sim.stage
        path = goal.destination_prim.replace("{ENV_REGEX_NS}", "/World/envs/env_0")
        prim = stage.GetPrimAtPath(path)
        assert prim.IsValid(), f"no prim at {path}"
        bounds = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_]).ComputeWorldBound(prim)
        box = bounds.ComputeAlignedRange()
        center = np.asarray(box.GetMidpoint(), dtype=np.float64)
        center[2] = box.GetMax()[2]
        root_pos, root_quat = self._root()
        return geo.world_to_root(center, None, root_pos, root_quat)[0]

    def _world_state(self) -> WorldState:
        tcp, tcp_quat = self._tcp_pose_r()
        objects, speeds, dests, boxes, points, poses = {}, {}, {}, {}, {}, {}
        for goal in self.spec.goals:
            pos, quat, speed = self._entity_pose_r(goal.object)
            box = self._box_r(goal.object)
            objects[goal.object], speeds[goal.object] = (pos if box is None else box.center()), speed
            poses[goal.object] = (pos, quat)
            if box is not None:
                boxes[goal.object] = box
                local = self._surface_points_local(goal.object)
                points[goal.object] = pos + local @ geo.quat_to_matrix(quat).T
            if goal.destination is not None:
                dests[goal.destination] = self._destination_pos_r(goal)
        state = WorldState(
            tcp=tcp,
            gripper_closed=self._gripper_closed,
            finger_opening=self._finger_opening(),
            objects=objects,
            object_speeds=speeds,
            destinations=dests,
            object_boxes=boxes,
            tcp_quat=tcp_quat,
            object_points=points,
        )
        self._log_state(state, poses)
        return state

    # A per-step log of the subtask tracker's inputs, so the grader can be re-run offline
    # (``MRROBO_STATE_LOG=<dir>``): a header per episode with each goal object's local surface
    # points, then one line per state with the hand, fingers, object poses and the latched flags.
    def _start_state_log(self, seed: int) -> None:
        if getattr(self, "_state_log", None) is not None:
            self._state_log.close()
        self._state_log = None
        root = os.environ.get("MRROBO_STATE_LOG")
        if not root:
            return
        import json
        import time

        Path(root).mkdir(parents=True, exist_ok=True)
        lane = getattr(self, "_log_suffix", "")
        path = Path(root) / f"{self.spec.task_name}{lane}-s{seed}-{time.strftime('%Y%m%d_%H%M%S')}-{os.getpid()}.jsonl"
        self._state_log = path.open("w", buffering=1)  # line-buffered: a killed worker loses nothing
        local = {g.object: self._surface_points_local(g.object) for g in self.spec.goals}
        self._state_log.write(json.dumps({"kind": "header", "task": self.spec.task_name, "seed": seed,
                                          "goals": [[g.object, g.destination] for g in self.spec.goals],
                                          "lift_height": float(self.spec.lift_height), "dest_radius": float(self.spec.dest_radius),
                                          "local_points": {k: None if v is None else np.round(v, 5).tolist()
                                                           for k, v in local.items()}}) + "\n")

    def _log_state(self, state: WorldState, poses: Mapping[str, tuple[np.ndarray, np.ndarray]]) -> None:
        log = getattr(self, "_state_log", None)
        if log is None:
            return
        import json

        r = lambda a: np.round(np.asarray(a, dtype=np.float64), 5).tolist()  # noqa: E731
        log.write(json.dumps({
            "t": self._trial.steps, "tcp": r(state.tcp), "tcp_quat": r(state.tcp_quat),
            "closed": bool(state.gripper_closed), "opening": round(float(state.finger_opening), 5),
            "objects": {k: [r(p), r(q)] for k, (p, q) in poses.items()},
            "speeds": {k: round(float(v), 4) for k, v in state.object_speeds.items()},
            "dests": {k: r(v) for k, v in state.destinations.items()},
            "flags": {k: bool(v) for k, v in self._tracker.flags.items()}}) + "\n")

    def _eef_state(self) -> np.ndarray:
        pos, quat = self._tcp_pose_r()
        assert self._start_quat_r is not None
        yaw = geo.relative_yaw(quat, self._start_quat_r)
        return np.array([pos[0], pos[1], pos[2], yaw, 1.0 if self._gripper_closed else 0.0])

    def _read_cameras(self) -> dict[str, np.ndarray]:
        sensors = self._scene().sensors
        frames = {}
        for cam in self.spec.cameras:
            rgb = geo.to_np(sensors[cam.sensor].data.output["rgb"])[0][..., :3]
            frames[cam.name] = np.clip(rgb, 0, 255).astype(np.uint8)
        return frames

    def _arena_world(self) -> Any | None:
        return getattr(self._env.unwrapped, "arena_world", None)

    def _corners_to_root(self, lo_w: np.ndarray, hi_w: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Axis-aligned bounds, in the robot frame, of a world-frame box."""
        root_pos, root_quat = self._root()
        corners = np.array(np.meshgrid(*zip(lo_w, hi_w))).T.reshape(-1, 3)
        pts = np.array([geo.world_to_root(c, None, root_pos, root_quat)[0] for c in corners])
        return pts.min(axis=0), pts.max(axis=0)

    def _obstacles_r(self) -> list[tuple[str, np.ndarray, np.ndarray]]:
        """Robot-frame bounds of the rigid objects on the tabletop (large or far-off entities are skipped)."""
        world = self._arena_world()
        out = []
        for key in self._scene().rigid_objects.keys():
            try:
                if world is not None:
                    aabb = world.get_aabb_w(key)
                    lo, hi = self._corners_to_root(geo.to_np(aabb.min_point)[0], geo.to_np(aabb.max_point)[0])
                else:
                    points = self._surface_points_r(key)
                    if points is None:
                        continue
                    lo, hi = points.min(axis=0), points.max(axis=0)
            except Exception:  # noqa: BLE001  (an entity without bounds is no obstacle we can plan around)
                continue
            if -0.15 < lo[2] - self._table_z < 0.5 and hi[2] - lo[2] < 0.6 and np.all(np.abs(lo[:2]) < 2.0):
                out.append((key, lo, hi))
        return out

    def _receptacle_r(self, goal: Any) -> Receptacle | None:
        """The destination's bounds in its own frame at its live pose, in the robot frame.

        From Arena's world (what ``object_on_destination`` tests) when the env has one, else the
        axis-aligned bounds of the destination's mesh or prim."""
        from pxr import Usd, UsdGeom

        world = self._arena_world()
        root_pos, root_quat = self._root()
        if goal.destination_prim is None and world is not None:
            from isaaclab.utils.math import matrix_from_quat

            local = world.get_aabb_in_local_frame(goal.destination)
            pose = geo.to_np(world.get_pose_w(goal.destination))[0]
            rot_w = geo.to_np(matrix_from_quat(self._torch.as_tensor(pose[None, 3:7])))[0]
            pos_r, _ = geo.world_to_root(pose[:3], None, root_pos, root_quat)
            return Receptacle(lo=geo.to_np(local.min_point)[0], hi=geo.to_np(local.max_point)[0], pos=pos_r,
                              rot=geo.quat_to_matrix(root_quat).T @ rot_w)
        if goal.destination_prim is None:
            points = self._surface_points_r(goal.destination)
            if points is None:
                return None
            lo, hi = points.min(axis=0), points.max(axis=0)
        else:
            path = goal.destination_prim.replace("{ENV_REGEX_NS}", "/World/envs/env_0")
            prim = self._env.unwrapped.sim.stage.GetPrimAtPath(path)
            box = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_]).ComputeWorldBound(prim)
            box = box.ComputeAlignedRange()
            lo, hi = self._corners_to_root(np.asarray(box.GetMin(), dtype=np.float64),
                                           np.asarray(box.GetMax(), dtype=np.float64))
        return Receptacle(lo=lo, hi=hi, pos=np.zeros(3), rot=np.eye(3))

    def _goal_completion(self) -> tuple[list[bool | None], bool]:
        """Per-goal completion from Arena's progress tracker (None where it has no matching subtask),
        and whether the subtasks must be done in order."""
        tracker = getattr(self._env.unwrapped, "progress_tracker", None)
        if tracker is None:
            return [None] * len(self.spec.goals), False
        from mrrobo.embodiments.pick_place import goals_from_tracker

        done = [bool(x) for x in geo.to_np(tracker.get_completion_by_subtask())[0].reshape(-1)]
        subtask = {(g.object, g.destination): g.subtask for g in goals_from_tracker(tracker)}
        out: list[bool | None] = []
        for goal in self.spec.goals:
            i = subtask.get((self._scene_key(goal.object), goal.destination))
            out.append(None if i is None else done[0 if len(done) == 1 else i])
        return out, bool(getattr(tracker, "subtasks_are_sequential", False))

    def _privileged(self) -> dict[str, Any]:
        """Planning snapshot for the scripted oracle (``privileged=True``), in the robot frame.

        ``objects``: each goal object's origin ``pos``, ``heading`` (of its x axis), ``com`` (centre of
        mass) and ``speed``. ``points``: surface samples of the goal objects, destinations and
        obstacles. ``obstacles``: ``(name, lo, hi)`` bounds of the rigid objects on the tabletop.
        ``receptacles``: each destination as a :class:`~mrrobo.embodiments.pick_place.Receptacle`.
        ``destinations``: ``[x, y, top_z]`` of each destination. ``completion``: per goal, from Arena's
        progress tracker (None if unknown); ``sequential``: goals must be done in order.
        """
        objects = {}
        for goal in self.spec.goals:
            pos, quat, speed = self._entity_pose_r(goal.object)
            com = getattr(self._entity(goal.object).data, "root_com_pos_w", None)
            if com is not None:
                com = geo.world_to_root(geo.to_np(com)[0], None, *self._root())[0]
            objects[goal.object] = {"pos": pos, "heading": geo.yaw_of(quat), "com": com, "speed": speed}
        obstacles = self._obstacles_r()
        names = [g.object for g in self.spec.goals] + [g.destination for g in self.spec.goals if g.destination]
        points = {}
        for name in dict.fromkeys(names + [n for n, _, _ in obstacles]):
            surface = self._surface_points_r(name)
            if surface is not None:
                points[name] = surface
        completion, sequential = self._goal_completion()
        return {
            "objects": objects,
            "points": points,
            "obstacles": obstacles,
            "receptacles": {g.destination: self._receptacle_r(g) for g in self.spec.goals if g.destination},
            "destinations": {g.destination: self._destination_pos_r(g) for g in self.spec.goals if g.destination},
            "table_z": self._table_z,
            "finger_heading": self._finger_heading,
            "completion": completion,
            "sequential": sequential,
            "cameras": self._camera_models(),
        }

    def _camera_models(self) -> dict[str, Any]:
        """Each agent camera as a :class:`~mrrobo.embodiments.projection.CameraModel` in the robot
        frame, from the live sensor (intrinsics for the image the agent gets, pose at this step)."""
        from mrrobo.embodiments.projection import CameraModel

        def arr(value: Any) -> np.ndarray:
            return geo.to_np(getattr(value, "torch", value))

        sensors = self._scene().sensors
        root_pos, root_quat = self._root()
        out = {}
        for cam in self.spec.cameras:
            data = sensors[cam.sensor].data
            pos_r, quat_r = geo.world_to_root(arr(data.pos_w)[0], arr(data.quat_w_ros)[0], root_pos, root_quat)
            height, width = data.image_shape
            out[cam.name] = CameraModel.from_pose(arr(data.intrinsic_matrices)[0], pos_r, quat_r, width, height)
        return out

    def _observation(self, instruction: str | None) -> Any:
        from inspect_robots import Observation

        self._step_id += 1
        extra: dict[str, Any] = {"env_step": self._trial.steps}
        if self.privileged:
            extra["privileged"] = _LazyPrivileged(self)
        return Observation(
            images=_LazyImages(self, self._step_id),
            state={"eef_state": self._eef_state()},
            instruction=instruction,
            extra=extra,
        )

    # ------------------------------------------------------------------ command

    def _native_action(self, target: np.ndarray) -> Any:
        from mrrobo.embodiments.ik_layer import native_action

        self._gripper_closed = bool(target[4] >= 0.5)
        tcp_pos, tcp_quat = self._tcp_pose_r()
        action = native_action(
            self._amap,
            np.asarray(target[:3], dtype=np.float64),
            geo.target_quat(self._start_quat_r, float(target[3])),
            self._gripper_closed,
            tcp_pos,
            tcp_quat,
        )
        return self._torch.as_tensor(action, device=self.device).reshape(1, -1)

    def _hold_action(self) -> np.ndarray:
        state = self._eef_state()
        state[4] = 1.0 if self._gripper_closed else 0.0
        return state

    def _seed_layout(self, env: Any, seed: int) -> None:
        """Make the next reset's object layout a function of ``seed``. Arena otherwise hands out the next
        layout of an unseeded pool, so episodes with the same seed see unrelated layouts.

        Seeds are solved ``LAYOUT_BLOCK`` at a time (a solve costs 7-30 s for one layout or for 25) and
        kept on disk, so every process reads the same numbers."""
        from isaaclab_arena.relations.placement_result import PlacementResult
        from isaaclab_arena.relations.pooled_object_placer import EnvLayoutPool
        from isaaclab_arena.relations.runtime.placement_events import get_placement_pool

        pool = get_placement_pool(env)
        if pool is None:
            return
        block, index = divmod(int(seed), LAYOUT_BLOCK)
        assets = {a.name: a for a in pool.objects}

        def solve() -> list[dict[str, Any]]:
            # Homogeneous DROID clones share one prompt. Generate exactly the same
            # block as the scalar worker, independently of group width.
            from copy import copy

            scalar = pool
            if pool.num_envs > 1:
                scalar = copy(pool)
                scalar._num_envs = 1
                scalar._env_pools = [EnvLayoutPool([])]
                # The placer's candidate generator retains the original params
                # object. The seed must reach it as well as the outer solver.
            scalar._base_placement_seed, scalar._num_seeded_solves = block, 0
            scalar._env_pools[0] = EnvLayoutPool([])
            scalar._solve_and_store(LAYOUT_BLOCK)
            return [{"positions": {a.name: [float(v) for v in xyz] for a, xyz in r.positions.items()},
                     "orientations": {a.name: float(yaw) for a, yaw in r.orientations.items()},
                     "valid": bool(r.success)} for r in scalar._env_pools[0].layouts]

        row = cached_layouts(layout_cache_name(self.spec, assets, block), solve)[index]
        self._layout_template = getattr(self, "_layout_template", None) or pool._env_pools[0].layouts[0].validation_results
        pool._env_pools[0] = EnvLayoutPool([PlacementResult(
            validation_results=self._layout_template, final_loss=0.0, attempts=1,
            positions={assets[n]: tuple(xyz) for n, xyz in row["positions"].items()},
            orientations={assets[n]: yaw for n, yaw in row["orientations"].items()})])

    def _randomize(self, seed: int) -> None:
        """Seeded jitter of the goal objects' and distractors' planar pose."""
        if self.spec.object_xy_jitter == 0 and self.spec.object_yaw_jitter == 0:
            return  # the Arena task's own placement only (native RoboLab tasks)
        torch = self._torch
        rng = np.random.default_rng(seed)
        names = [g.object for g in self.spec.goals] + list(self.spec.distractors)
        for name in names:
            entity = self._entity(name)
            pose = torch.cat([entity.data.root_pos_w, entity.data.root_quat_w], dim=-1).clone()
            jitter = rng.uniform(-self.spec.object_xy_jitter, self.spec.object_xy_jitter, size=2)
            pose[0, 0] += float(jitter[0])
            pose[0, 1] += float(jitter[1])
            yaw = rng.uniform(-self.spec.object_yaw_jitter, self.spec.object_yaw_jitter)
            q = geo.quat_mul(geo.quat_from_yaw(yaw), geo.to_np(pose[0, 3:7]))
            pose[0, 3:7] = torch.as_tensor(q, dtype=pose.dtype, device=pose.device)
            entity.write_root_pose_to_sim(pose)

    # ------------------------------------------------------------------ Embodiment protocol

    def _start_trial(self, instruction: str) -> Any:
        observation = self._observation(instruction)
        self._trial = Trial(live=True)
        return observation

    def _begin_step(self, action: Any, low: tuple, high: tuple) -> np.ndarray:
        allowed, reserved = self._trial.reserve(self.spec.max_env_steps)
        if not allowed:
            raise RuntimeError("no live Inspect Robots trial with steps remaining")
        self._trial = reserved
        return checked_target(action.data, low, high, self.info.action_space.shape)

    def _finish_step(
        self, action: Any, *, success: bool, terminated: bool, truncated: bool, info: dict,
    ) -> Any:
        from inspect_robots import StepResult

        terminated = success or terminated
        if not terminated and self._trial.steps >= self.spec.max_env_steps:
            truncated = True
        result = StepResult(
            observation=self._observation(None),
            terminated=terminated,
            truncated=truncated,
            termination_reason="success" if success else ("arena_failure" if terminated else None),
            info={**info, "success": success},
        )
        self._trial = self._trial.finish(terminated, truncated, action.terminal is not None)
        return result

    def reset(self, scene: Any, *, seed: int | None = None) -> Any:
        self._trial = Trial()
        env = self._ensure_env()
        seed = 0 if seed is None else int(seed)
        # inspect-robots passes a seed derived from the episode's; the episode's own keeps blocks shared.
        self._seed_layout(env, int((getattr(scene, "metadata", None) or {}).get("seed", seed)))
        env.reset(seed=seed)
        self._gripper_closed = False
        _, self._start_quat_r = self._tcp_pose_r()
        # The fingers slide along the hand's y axis.
        self._finger_heading = geo.heading(geo.quat_rotate(self._start_quat_r, np.array([0.0, 1.0, 0.0])))
        self._randomize(seed)
        self._apply_view()
        self._settle(env)
        self._start_state_log(seed)
        state = self._world_state()
        self._tracker.start(state)
        bottoms = [self._surface_points_r(g.object) for g in self.spec.goals]
        if all(b is not None for b in bottoms) and bottoms:
            self._table_z = float(min(b[:, 2].min() for b in bottoms))
        else:
            self._table_z = min(self._tracker.initial_z.values()) - 0.03
        # Refine to the median bottom of everything on the tabletop: a goal
        # object's own lowest sample sits a few mm above the table, and grasps are planned from it.
        resting = [lo[2] for _, lo, _ in self._obstacles_r()]
        if resting:
            self._table_z = float(np.median(resting))
        if self.prelude is not None:
            start = self.prelude(self._observation(scene.instruction))
            if start is not None:
                self._drive_to(env, start)
        self._progress.any_order = not self._goal_completion()[1]
        self._progress.start(self._world_state())
        return self._start_trial(scene.instruction)

    def _settle(self, env: Any) -> None:
        """Hold the arm until every jittered object has come to rest."""
        hold = self._hold_action()
        names = [g.object for g in self.spec.goals] + list(self.spec.distractors)
        still = 0
        for step in range(SETTLE_MAX_STEPS):
            env.step(self._native_action(hold))
            slow = all(self._entity_pose_r(n)[2] < SETTLE_SPEED for n in names)
            still = still + 1 if slow else 0
            if still >= SETTLE_STEPS and step + 1 >= SETTLE_STEPS:
                return
        logger.warning("objects still moving after %d settle steps", SETTLE_MAX_STEPS)

    def step(self, action: Any) -> Any:
        target = self._begin_step(action, self.spec.workspace_low, self.spec.workspace_high)
        env = self._ensure_env()
        _, _, terminated, truncated, _ = env.step(self._native_action(target))
        return self._step_result(action, terminated, truncated)

    def _step_result(self, action: Any, terminated: Any, truncated: Any) -> Any:
        world = self._world_state()
        flags = self._tracker.update(world)
        progress = self._progress.update(world, self._tracker)
        return self._finish_step(
            action,
            success=self._success(terminated),
            terminated=bool(geo.to_np(terminated).reshape(-1)[0]),
            truncated=bool(geo.to_np(truncated).reshape(-1)[0]),
            info={"subtasks": flags, "progress": progress},
        )

    def _success(self, terminated: Any) -> bool:
        if self.spec.success != "arena":
            return self._tracker.done
        if not bool(geo.to_np(terminated).reshape(-1)[0]):
            return False
        manager = self._env.unwrapped.termination_manager
        assert "success" in manager.active_terms, f"no 'success' term in {manager.active_terms}"
        return bool(geo.to_np(manager.get_term("success")).reshape(-1)[0])

    def close(self) -> None:
        global _ACTIVE_APP
        self._trial = Trial()
        if self._env is not None:
            self._env.close()
            self._env = None
        if _ACTIVE_APP is not None:
            _ACTIVE_APP.close()
            _ACTIVE_APP = None


def _flag(value: Any) -> bool:
    return value if isinstance(value, bool) else str(value).strip().lower() in ("1", "true", "yes")


def franka_embodiment(scene: str, *, privileged: Any = False, headless: Any = True, device: str = "cuda:0") -> ArenaEmbodiment:
    """Registry factory (entry point ``mrrobo_franka``): ``-E scene=<task dir or scene.json>``."""
    return ArenaEmbodiment(scene, privileged=_flag(privileged), headless=_flag(headless), device=device)
