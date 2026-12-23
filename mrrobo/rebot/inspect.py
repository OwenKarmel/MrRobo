"""Inspect Robots adapter and privileged oracle for the bimanual DROID port."""

import logging
from dataclasses import replace

import numpy as np
from PIL import ImageOps

from mrrobo.embodiments.embodiment import _flag
from mrrobo.embodiments.grasp import HandGeometry, plan_grasp, plan_topdown_grasp
from mrrobo.embodiments.oracle import OraclePolicy, motion
from mrrobo.embodiments.pick_place import path_top
from mrrobo.embodiments.scene_spec import ACTION_LABELS, Camera, SceneSpec
from mrrobo.rigd.protocol import ENABLE, request
from mrrobo.rigd.safety import Guard
from mrrobo.rigd.scene import DT

from .arena import DECIMATION, DroidScene
from .calibration import (
    BASE_X,
    FOOT_HALF_X,
    LAYOUT,
    TABLE_BACK,
    TABLE_WIDTH,
    TABLE_Z,
    VIEWS,
)
from .control import OPEN, PAD, choose_arm, commands, inverse, pose

LOW = (*LAYOUT.low[:2], LAYOUT.low[2] + PAD, -np.pi, 0.0)
HIGH = (*LAYOUT.high, np.pi, 1.0)
HAND = HandGeometry(
    opening=OPEN * 0.1,
    finger_width=0.020,
    finger_thickness=0.013,
    tip_below_tcp=PAD,
    pad_length=0.042,
)


def action_space():
    from inspect_robots import ActionSemantics, Box

    labels = tuple(
        f"{side}_{name}" for side in ("left", "right") for name in ACTION_LABELS
    )
    return Box(
        shape=(10,),
        low=np.array(LOW * 2),
        high=np.array(HIGH * 2),
        semantics=ActionSemantics(
            control_mode="eef_abs_pose",
            rotation_repr="none",
            gripper="binary",
            frame="base",
            dim_labels=labels,
        ),
    )


class InspectReBot(DroidScene):
    def __init__(
        self, scene, *, urdf="/opt/rebot/urdf/RS/urdf/ReBot_Arm_RS.urdf", **kwargs
    ):
        from inspect_robots import CameraSpec, ObservationSpace, StateField, StateSpec

        super().__init__(scene, **kwargs)
        self.urdf = urdf
        self.set_scene(self.spec)
        self.info = replace(
            self.info,
            name="mrrobo_rebot",
            action_space=action_space(),
            observation_space=ObservationSpace(
                cameras=tuple(CameraSpec(k, 256, 256, 3) for k in VIEWS),
                state=StateSpec(
                    fields=(StateField("eef_state", (10,), "m,m,m,rad,1,m,m,m,rad,1"),)
                ),
            ),
            docs=f"Two B601-RS arms at {LAYOUT.bases} m, facing +x. Left then right pad centre in "
            f"metres, +x forward, +y left, +z up, tabletop z={TABLE_Z}. Yaw of the closing axis "
            "in radians, gripper 0 open / 1 closed. Top view has +x up "
            "and +y left. Hold the unused arm at its previous target.",
            environment_id="rebot:" + self.spec.arena_env,
        )

    def set_scene(self, spec):
        if abs(spec.control_hz * DT * DECIMATION - 1) > 1e-6:
            raise ValueError("ReBot DROID control is 15 Hz")
        if (self.spec.arena_env, self.spec.arena_args, self.spec.embodiment) != (
            spec.arena_env,
            spec.arena_args,
            spec.embodiment,
        ):
            self._close_env()
            self.info = replace(self.info, environment_id="rebot:" + spec.arena_env)
        super().set_scene(
            replace(spec, cameras=tuple(Camera(k, "rig_" + k, 256) for k in VIEWS))
        )

    @staticmethod
    def _event(reason, **context):
        if "phase" in context and reason != "locked":
            logging.getLogger(__name__).warning(
                "ReBot guard %s: %s", context["phase"], reason
            )

    def reset(self, scene, *, seed=None):
        if self._env is None:
            self.build(self.urdf)
        self.guard = Guard(self._event, LAYOUT)
        self.settle(int((scene.metadata or {}).get("seed", seed or 0)), self.guard)
        self._env_step = 0
        self.goals = {}
        self.prior = self._eef_state()
        self.targets = np.array([LAYOUT.rest] * 2)
        return self._observation(scene.instruction)

    def _eef_state(self):
        values = np.stack([pose(b, q) for b, q in enumerate(self.guard.measured)])
        # Match the DROID binary command even when a wide load holds the pads apart.
        for b, goal in self.goals.items():
            values[b, 4] = float(goal[6] < OPEN)
        return values.flatten()

    def _camera_models(self):
        # Scale and letterbox the native camera calibration like _read_cameras.
        resize = np.array([[0.2, 0, 0], [0, 0.2, 56], [0, 0, 1]])
        return {
            k: replace(cam, K=resize @ cam.K, width=256, height=256)
            for k, cam in super()._camera_models().items()
        }

    def _read_cameras(self):
        return {
            k: np.asarray(ImageOps.pad(image, (256, 256))) for k, image in self.images()
        }

    def step(self, action):
        from inspect_robots import StepResult

        x = np.asarray(action.data)
        if x.shape != (10,) or not np.isfinite(x).all():
            raise ValueError("expected two finite [x,y,z,yaw,gripper] targets")
        g = self.guard
        rejected = []
        for b in range(2):
            idx = slice(5 * b, 5 * b + 5)
            if np.allclose(x[idx], self.prior[idx], atol=1e-6):
                continue
            try:
                self.goals[b] = inverse(b, x[idx], self.targets[b])
            except ValueError:
                rejected.append(b)
                continue
            for i in range(1, 8):
                if not g.motors[b, i].enabled:
                    g.filter(b, request(ENABLE, i), self.time)
            self.prior[idx] = x[idx]
        for _ in range(DECIMATION):
            for b, goal in self.goals.items():
                delta = goal - self.targets[b]
                self.targets[b] += delta * min(
                    1.0, 0.84 * DT / max(1e-9, np.abs(delta).max())
                )
                for f in commands(self.targets[b], g.measured[b]):
                    g.filter(b, f, self.time)
            list(g.tick(self.time))
            self.step_physics(g)
            if self.done or g.phase != "running":
                break
        self._env_step += 1
        end = self.done or g.phase != "running"
        truncated = not end and self._env_step >= self.spec.max_env_steps
        return StepResult(
            observation=self._observation(None),
            terminated=end,
            truncated=truncated,
            termination_reason=("success" if self.success else "arena_failure")
            if end
            else None,
            info={"success": self.success, "phase": g.phase, "unreachable": rejected},
        )


class ReBotOracle(OraclePolicy):
    """Keep the DROID planner's goal ordering, collision checks, lift verification and retries."""

    def __init__(self, spec):
        super().__init__(replace(spec, workspace_low=LOW, workspace_high=HIGH))
        self.info = replace(
            self.info, name="mrrobo_rebot_oracle", action_space=action_space()
        )

    def reset(self, scene):
        super().reset(scene)
        self.bus = 0
        self.targets = None
        self.joints = np.array([LAYOUT.rest] * 2)

    def act(self, observation):
        if "privileged" not in observation.extra:
            raise ValueError("mrrobo_rebot_oracle requires -E privileged=true")
        if self.targets is None:
            self.targets = (
                np.asarray(observation.state["eef_state"], dtype=float)
                .reshape(2, 5)
                .copy()
            )
            self._current = self.targets[0].copy()
            self._script = self._run()
        return super().act(observation)

    def _tcp(self):
        return np.asarray(self._obs.state["eef_state"]).reshape(2, 5)[self.bus, :3]

    def _grasp(self, points, neighbours, table_z, com):
        grasp = plan_topdown_grasp(points, neighbours, table_z, HAND, com_xy=com)
        if grasp is None:
            # For a flat carton near the limit of the stroke, align the
            # fingers with its long sides instead of sampling 15° increments.
            centred = plan_grasp(points, HAND.opening, tip_clearance=PAD + 0.008)
            if centred.fits(HAND.opening) and centred.top - centred.bottom < 0.06:
                return centred, "ReBot centre slice"
            return super()._grasp(points, neighbours, table_z, com)
        return grasp, "ReBot top-down"

    def _approach(self, wp, index, goal, kind, point):
        # At long reach a tilted wrist puts the near fingertip below the
        # far one. Enter along the wrist axis so it clears a tall box's lip.
        if kind == "grasp" and point[2] > TABLE_Z + 0.17:
            delta = point[:2] - LAYOUT.bases[self.bus][:2]
            reach = np.linalg.norm(delta)
            if reach > 0.48:
                target = wp.target.copy()
                target[:2] -= 0.032 * delta / reach
                wp = replace(wp, target=target)
        yield wp

    def _pick_place(self, index, goal):
        xyz = self._points(goal.object).mean(axis=0)
        dest = self._priv["destinations"].get(goal.destination)
        selected = choose_arm(xyz, dest)
        pull = self._pull_path(goal.object) if self.calls == 0 else None
        if pull is not None:
            selected, start, finish, yaw = pull
        if selected != self.bus and not np.array_equal(
            self.joints[self.bus], LAYOUT.rest
        ):
            # Free the common drop area before the other hand enters it.
            side = 0.43 if self.bus == 0 else -0.43
            yield self._wp(
                [0.44, side, 0.29], grip=0.0, hold_s=0.4, label="clear the other arm"
            )
        self.bus = selected
        self._current = self.targets[self.bus].copy()
        if pull is not None:
            # Draw the item into the shared workspace with closed, level pads,
            # then let the ordinary surface planner remeasure it after retreat.
            yield self._wp(
                [*start, 0.15], yaw, grip=1.0, hold_s=0.35, label="above far edge"
            )
            yield self._wp(
                [*start, 0.025], slow_end=0.04, hold_s=0.20, label="behind object"
            )
            yield self._wp(
                [*finish, 0.025], speed=0.12, hold_s=0.2, label="draw within reach"
            )
            yield self._wp([*finish, 0.15], hold_s=0.4, label="clear object")
        elif self.calls == 0:
            yield from self._free_carton(goal.object, goal.destination)
        yield from super()._pick_place(index, goal)

    def _pull_path(self, name):
        """Find a clear radial stroke for a flat, elongated object beyond both vertical reaches."""
        points = self._points(name)
        lo, hi = points.min(axis=0), points.max(axis=0)
        if hi[2] > 0.055 or max(hi[:2] - lo[:2]) < 0.14:
            return None
        centre = (hi[:2] + lo[:2]) / 2
        radii = np.linalg.norm(centre - np.array(LAYOUT.bases)[:, :2], axis=1)
        if min(radii) < 0.59:
            return None
        for b in np.argsort(radii):
            base = np.asarray(LAYOUT.bases[b][:2])
            direction = (centre - base) / radii[b]
            start = base + min(0.703, radii[b] + 0.04) * direction
            finish = base + 0.445 * direction
            if (
                path_top(start, finish, self._obstacles({name}), TABLE_Z, 0.10)
                > TABLE_Z
            ):
                continue
            yaw = np.arctan2(direction[1], direction[0]) + np.pi / 2
            return int(b), start, finish, yaw
        return None

    def _free_carton(self, name, destination):
        """Shift a blocking bin with closed pads above the lid, then remeasure both."""
        points = self._points(name)
        lo, hi = points.min(axis=0), points.max(axis=0)
        size = hi - lo
        if size[2] > 0.055 or min(size[:2]) < 0.078 or max(size[:2]) < 0.10:
            return
        centre = (hi + lo) / 2
        for other, edge, end in self._obstacles({name}):
            if other != destination or "bin" not in other or end[2] < hi[2] + 0.04:
                continue
            closest = np.clip(centre[:2], edge[:2], end[:2])
            offset = closest - centre[:2]
            distance = np.linalg.norm(offset)
            if not 0.03 < distance < HAND.opening / 2 + HAND.finger_thickness + 0.006:
                continue
            direction = offset / distance
            stroke = 0.084 * direction
            # Leave the entire bin on the native tabletop and keep the swept
            # rectangle clear of other objects and both mounting feet.
            low = edge[:2] + np.minimum(stroke, 0)
            high = end[:2] + np.maximum(stroke, 0)
            if (
                low[0] < BASE_X + FOOT_HALF_X
                or high[0] > TABLE_BACK
                or max(-low[1], high[1]) > TABLE_WIDTH / 2
            ):
                return
            if any(
                np.all(high > a[:2]) and np.all(low < b[:2])
                for _, a, b in self._obstacles({name, destination})
            ):
                return
            start = centre[:2]
            finish = start + stroke
            yaw = self._yaw_for(np.arctan2(direction[1], direction[0]))
            hover = max(end[2] + 0.055, 0.18)
            contact = max(hi[2] + PAD + 0.01, end[2] - 0.021)
            yield self._wp(
                [*start, hover], yaw, grip=1.0, hold_s=0.4, label="above carton"
            )
            yield self._wp(
                [*start, contact], slow_end=0.05, hold_s=0.2, label="beside rim"
            )
            yield self._wp(
                [*finish, contact],
                speed=0.085,
                hold_s=0.25,
                label="clear blocked finger",
            )
            yield self._wp([*finish, hover], hold_s=0.35, label="clear rim")
            return

    def _motion(self, wp):
        # Budget the straight Cartesian line for the shoulder and wrist slew as
        # well. The first approach starts from the folded support pose.
        hz = self.spec.control_hz
        b = self.bus
        line = motion(self._current, replace(wp, hold_s=0.0), hz)
        if np.array_equal(self.joints[b], LAYOUT.rest):
            line = [wp.target]
        steps = []
        for point in line:
            try:
                q = inverse(b, point, self.joints[b])
            except ValueError:
                continue
            distance = np.abs(q - self.joints[b]).max()
            self.joints[b] = q
            self.targets[b] = point
            steps.extend([self.targets.flatten()] * max(1, round(distance * hz / 0.78)))
        steps.extend([self.targets.flatten()] * round(wp.hold_s * hz))
        return steps or [self.targets.flatten()]


def rebot_embodiment(scene, *, privileged=False, headless=True, **kwargs):
    return InspectReBot(
        scene, privileged=_flag(privileged), headless=_flag(headless), **kwargs
    )


def rebot_oracle(scene, **kwargs):
    return ReBotOracle(SceneSpec.load(scene))
