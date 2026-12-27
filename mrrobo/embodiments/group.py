"""Homogeneous DROID GRPO attempts in a single stock Isaac Lab physics scene."""

from __future__ import annotations

import logging
import time
from pathlib import Path

import numpy as np

from mrrobo.embodiments import geometry as geo
from mrrobo.embodiments.confinement import Trial
from mrrobo.embodiments.embodiment import (
    LAYOUT_BLOCK,
    ROBOTIQ_CLOSED_RAD,
    ROBOTIQ_STROKE,
    SETTLE_MAX_STEPS,
    SETTLE_SPEED,
    SETTLE_STEPS,
    ArenaEmbodiment,
)
from mrrobo.embodiments.ik_layer import native_action
from mrrobo.embodiments.scene_spec import SceneSpec

logger = logging.getLogger(__name__)


class Lane(ArenaEmbodiment):
    """One Inspect embodiment. Only reset, step and lazy RGB requests run on policy threads."""

    def __init__(self, spec: SceneSpec, index: int, rpc):
        super().__init__(spec)
        self.index, self.rpc = index, rpc
        self._log_suffix = f"-lane{index}"
        self.entities = {}
        self._bounds = {}
        self._destinations = {}

    def reset(self, scene, *, seed=None):
        return self.rpc.call(self.index, "reset", (scene, seed))

    def step(self, action):
        return self.rpc.call(self.index, "step", action)

    def _read_cameras(self):
        return self.rpc.call(self.index, "image")

    def close(self):
        self._trial = Trial(steps=self._trial.steps)
        # The group owns the shared environment and Kit.
        if getattr(self, "_state_log", None) is not None:
            self._state_log.close()

    def _tcp_pose_r(self):
        return self.tcp

    def _root(self):
        return self.root

    def _finger_opening(self):
        return self.opening

    def _entity_pose_r(self, name):
        if name not in self.entities:
            pos, quat, vel = self.snapshot[name]
            p, q = geo.world_to_root(pos[self.index], quat[self.index], *self.root)
            self.entities[name] = p, q, float(np.linalg.norm(vel[self.index])) if vel is not None else 0.0
        return self.entities[name]

    def _box_r(self, name):
        """A rigid object's rest-frame mesh is immutable. Its pose still updates every step."""
        local = self._surface_points_local(name)
        if local is None:
            return None
        cached = self._bounds.get(name)
        if cached is None or cached[0] is not local:
            cached = self._bounds[name] = local, local.min(axis=0), local.max(axis=0)
        pos, quat, _ = self._entity_pose_r(name)
        return geo.Box(pos, quat, cached[1], cached[2])

    def _destination_pos_r(self, goal):
        """Several goals may use one bin. Recompute its footprint on any pose or mesh change."""
        if goal.destination_prim is not None:
            return super()._destination_pos_r(goal)
        name = goal.destination
        local = self._surface_points_local(name)
        pos, quat, _ = self._entity_pose_r(name)
        if local is None:
            return pos
        key = pos.tobytes(), quat.tobytes()
        cached = self._destinations.get(name)
        if cached is None or cached[0] is not local or cached[1] != key:
            cached = self._destinations[name] = local, key, super()._destination_pos_r(goal)
        return cached[2]

    def _success(self, terminated):
        return bool(terminated and self.success)

    def command(self, target):
        self._gripper_closed = bool(target[4] >= 0.5)
        return native_action(
            self._amap,
            target[:3],
            geo.target_quat(self._start_quat_r, float(target[3])),
            self._gripper_closed,
            *self.tcp,
        )

    def begin(self, scene, seed, sequential):
        self._start_state_log(seed)
        state = self._world_state()
        self._tracker.start(state)
        self._progress.any_order = not sequential
        self._progress.start(state)
        return self._start_trial(scene.instruction)


class GroupSim(ArenaEmbodiment):
    """Kit owner. All methods run on the worker main thread, including camera reads."""

    lane_type = Lane

    def __init__(self, path: Path, width: int, *, compact_pairs: bool = False):
        if compact_pairs and width != 8:
            raise ValueError("Compact PhysX pair buffers were tested with eight DROID clones")
        super().__init__(path)
        self._num_envs = width
        self._compact_pairs = compact_pairs
        self._prepared = False
        self._cached_block = None
        self.lanes = []
        self.frames = None

    def _ensure_app(self):
        from isaac_sim_accelerator.control import pause_hidden_viewport

        super()._ensure_app()
        pause_hidden_viewport()

    def _build_env_cfg(self, builder):
        from isaaclab_arena.relations.object_placer_params import ObjectPlacerParams

        from mrrobo.embodiments.group_layout import cached_construction

        # Arena needs a construction pose. The first explicit reset replaces
        # every lane with its normal seeded layout block before taking a step.
        params = builder.arena_env.placer_params or ObjectPlacerParams()
        if not params.resolve_on_reset or builder.cfg.resolve_on_reset is False:
            raise ValueError("Grouped rollouts require seeded placements on reset")
        with cached_construction(self.spec, self._layout_seed) as build:
            result = builder.build_env_cfg()
        self._cached_block = build.block
        return result

    def _configure_env(self, env_cfg):
        from isaac_sim_accelerator.rollout import configure_cameras

        configure_cameras(env_cfg, {c.sensor for c in self.spec.cameras})
        if self._compact_pairs:
            from isaaclab_physx.physics import PhysxCfg

            # This is the found/lost aggregate queue, independent of solver
            # iterations, patch buffers and rigid contact stream capacity.
            if env_cfg.sim.physics is None:
                env_cfg.sim.physics = PhysxCfg()
            physics = env_cfg.sim.physics
            if not isinstance(physics, PhysxCfg):
                raise ValueError("Compact pair buffers require PhysX")
            physics.gpu_found_lost_aggregate_pairs_capacity = 2**20
        self._prepared = False
        self._layout_template = None
        self._nominal_view = None

    def bind(self, spec, count, rpc):
        if (
            spec.embodiment != "droid_abs_ik"
            or spec.success != "arena"
            or spec.object_xy_jitter
            or spec.object_yaw_jitter
            or any(g.destination_prim for g in spec.goals)
            or spec.metadata.get("family") != "robolab_droid"
        ):
            raise ValueError("Grouped rollouts support the native RoboLab DROID tasks only")
        if not 0 < count <= self._num_envs:
            raise ValueError("Invalid number of jobs")
        self.set_scene(spec)
        self.lanes = [self.lane_type(spec, i, rpc) for i in range(count)]
        self.frames = None
        self.steps = self.useful = self.renders = 0
        self.sim_s = self.render_s = self.state_s = self.reset_s = 0.0

    def _snapshot(self, indices):
        """Read each field once across clones. The grader sees the same float64 inputs as in scalar mode."""
        robot = self._scene()["robot"].data
        roots, rotations = geo.to_np(robot.root_pos_w), geo.to_np(robot.root_quat_w)
        hands = geo.to_np(robot.body_pos_w)[:, self.hand]
        quats = geo.to_np(robot.body_quat_w)[:, self.hand]
        fingers = geo.to_np(robot.joint_pos)[:, self.finger]
        entities = {}
        for name in self.names:
            data = self._entity(name).data
            vel = getattr(data, "root_lin_vel_w", None)
            entities[name] = (
                geo.to_np(data.root_pos_w),
                geo.to_np(data.root_quat_w),
                None if vel is None else geo.to_np(vel),
            )
        for i in indices:
            lane = self.lanes[i]
            lane.root = roots[i], rotations[i]
            tcp = hands[i] + geo.quat_rotate(quats[i], np.asarray(self._amap.tcp_offset))
            lane.tcp = geo.world_to_root(tcp, quats[i], *lane.root)
            lane.opening = ROBOTIQ_STROKE * max(0.0, 1.0 - float(fingers[i]) / ROBOTIQ_CLOSED_RAD)
            lane.snapshot = entities
            lane.entities.clear()

    def _layout(self, seed):
        from isaaclab_arena.relations.pooled_object_placer import EnvLayoutPool
        from isaaclab_arena.relations.runtime.placement_events import get_placement_pool

        self._seed_layout(self._env, seed)
        pool = get_placement_pool(self._env)
        if pool is not None:
            if pool.num_envs != self._num_envs:
                raise RuntimeError("Wrong placement pool width")
            # A finished lane is never assigned another attempt until the next
            # explicit reset. Supply the same valid layout for its discarded
            # auto-reset instead of triggering a solver refill for the entire group.
            row = pool._env_pools[0].layouts[0]
            for i in range(self._num_envs):
                pool._env_pools[i] = EnvLayoutPool([row, row])

    def _prepare_controls(self, sim):
        from isaac_sim_accelerator.rollout import prepare_rollouts

        prepare_rollouts(sim)

    def reset(self, requests):
        for lane in self.lanes:
            lane._trial = Trial()

        from isaac_sim_accelerator.rollout import same_joint_draw

        t = time.perf_counter()
        first = next(iter(requests))
        scene, seed = requests[first]
        self.view = self.lanes[first].view
        layout = int(scene.metadata.get("seed", seed))
        for i, (other, other_seed) in requests.items():
            lane = self.lanes[i]
            if (
                other_seed != seed
                or other.metadata.get("seed", seed) != layout
                or lane.view != self.view
                or lane.privileged
                or lane.prelude is not None
            ):
                raise ValueError("Expected one shared seed, layout and view, without a teacher")
        self._layout_seed = layout
        if self._cached_block is not None and self._cached_block != layout // LAYOUT_BLOCK:
            # A cached construction did not initialize the IK validator. Build
            # a new pool before a seed in another block might require a solve.
            self._env_key = None
        env = self._ensure_env()
        sim = env.unwrapped
        if self._amap.relative:
            raise ValueError("Expected an absolute pose controller")
        self._layout(layout)
        with same_joint_draw(sim):
            env.reset(seed=seed)
        if not self._prepared:
            self._prepare_controls(sim)
            self._prepared = True
        robot = self._scene()["robot"]
        self.hand = robot.find_bodies(self._amap.body_name)[0][0]
        self.finger = robot.joint_names.index("finger_joint")
        # The nonprivileged policy and grader only need goal poses. Distractors
        # still participate in rendering, every physics step and the settle test.
        self.names = {name for g in self.spec.goals for name in (g.object, g.destination) if name}
        self._snapshot(requests)
        for i in requests:
            lane = self.lanes[i]
            lane._env, lane._amap, lane._local_points = env, self._amap, self._local_points
            lane._start_quat_r = lane.tcp[1]
        self._apply_view()
        self._settle_group(requests, first)
        self._snapshot(requests)
        sequential = bool(getattr(getattr(sim, "progress_tracker", None), "subtasks_are_sequential", False))
        replies = {i: self.lanes[i].begin(s, seed, sequential) for i, (s, _) in requests.items()}
        self.reset_s = time.perf_counter() - t
        return replies

    def _settle_group(self, indices, first):
        lane = self.lanes[first]
        hold = lane.command(lane._hold_action())
        self.hold = np.tile(hold, (self._num_envs, 1))
        for i in indices:
            lane = self.lanes[i]
            self.hold[i] = lane.command(lane._hold_action())
        action = self._torch.as_tensor(self.hold, device=self.device)
        names = [g.object for g in self.spec.goals] + list(self.spec.distractors)
        still = 0
        for _ in range(SETTLE_MAX_STEPS):
            self._env.step(action)
            slow = all(
                np.all(np.linalg.norm(geo.to_np(self._entity(n).data.root_lin_vel_w), axis=1) < SETTLE_SPEED)
                for n in names
            )
            still = still + 1 if slow else 0
            if still >= SETTLE_STEPS:
                return
        logger.warning("objects still moving after %d settle steps", SETTLE_MAX_STEPS)

    def step(self, requests):
        self.frames = None
        actions = self.hold.copy()
        for i, action in requests.items():
            lane = self.lanes[i]
            target = lane._begin_step(action, lane.spec.workspace_low, lane.spec.workspace_high)
            actions[i] = lane.command(target)
        t = time.perf_counter()
        _, _, term, trunc, _ = self._env.step(self._torch.as_tensor(actions, device=self.device))
        ended, timeout = geo.to_np(term).astype(bool), geo.to_np(trunc).astype(bool)
        self.sim_s += time.perf_counter() - t
        t = time.perf_counter()
        self._snapshot(requests)
        success = geo.to_np(self._env.unwrapped.termination_manager.get_term("success")) if ended.any() else None
        replies = {}
        for i in requests:
            lane = self.lanes[i]
            lane.success = bool(ended[i] and success[i])
            replies[i] = lane._step_result(requests[i], ended[i], timeout[i])
        self.state_s += time.perf_counter() - t
        self.steps += 1
        self.useful += len(requests)
        return replies

    def image(self, i):
        if self.frames is None:
            t = time.perf_counter()
            self.frames = {}
            for cam in self.spec.cameras:
                raw = self._scene().sensors[cam.sensor].data.output["rgb"]
                rgb = raw.detach().cpu().numpy() if hasattr(raw, "detach") else raw.numpy()
                if rgb.shape[:3] != (self._num_envs, cam.px, cam.px) or rgb.dtype != np.uint8:
                    raise RuntimeError(f"Unexpected camera output: {cam.sensor} {rgb.shape} {rgb.dtype}")
                self.frames[cam.name] = rgb[..., :3].copy()
            self.render_s += time.perf_counter() - t
            self.renders += 1
        return {name: frames[i].copy() for name, frames in self.frames.items()}
