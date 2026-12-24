"""ReBot port of the RoboLab scene. Isaac imports stay on the simulator thread."""

import os
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from PIL import Image

from mrrobo.embodiments.embodiment import ArenaEmbodiment, arena_argv
from mrrobo.embodiments.geometry import quat_from_yaw, to_np
from mrrobo.rigd.protocol import MODELS, Feedback
from mrrobo.rigd.scene import DT, jpeg

from .calibration import (
    CAMERAS,
    LAYOUT,
    TABLE_FRONT,
    TABLE_JOIN,
    TABLE_WIDTH,
    TABLE_Z,
    VIEWS,
)

JOINTS = [f"joint{i}" for i in range(1, 7)] + ["gripper_joint1", "gripper_joint2"]
ARMS = ("robot", "rebot_right")
DECIMATION = 16
ARMATURE = 0.025
FINGER_MASS = 0.0559  # kg per slide in the RS URDF
TRAVEL = 0.05  # metres per motor radian, per slide


def finger_force(command, position, velocity):
    """Solve the slide's impedance at the end of this physics tick.

    Two slides share one motor torque. In motor coordinates their reflected
    inertia is 2*m*r². Applying a stale damping force for a whole tick can
    reverse the velocity and add energy, especially on a watchdog hold.
    Substitute v_next = v + dt*tau/I and q_next = q + dt*v_next into the
    PD law before clipping the resulting torque to the motor limit.
    """
    inertia = 2 * (FINGER_MASS + ARMATURE) * TRAVEL**2
    damping = command.kd + DT * command.kp
    torque = (
        command.kp * (command.position - position)
        + command.kd * command.velocity
        - damping * velocity
        + command.torque
    ) / (1 + DT * damping / inertia)
    limit = MODELS[7].torque
    return max(-limit, min(limit, torque)) / (2 * TRAVEL)


def robot_usd(urdf, directory):
    if os.environ.get("REBOT_USD"):
        return str(Path(os.environ["REBOT_USD"]).resolve(strict=True))
    # AppLauncher uses a leaner headless experience than SimulationApp.
    import omni.kit.app

    manager = omni.kit.app.get_app().get_extension_manager()
    manager.set_extension_enabled_immediate("isaacsim.asset.importer.urdf", True)
    from isaacsim.asset.importer.urdf import URDFImporter, URDFImporterConfig

    cfg = URDFImporterConfig()
    cfg.urdf_path = str(Path(urdf).resolve(strict=True))
    cfg.usd_path = directory
    cfg.fix_base = True
    cfg.merge_fixed_joints = False
    cfg.override_joint_stiffness = 0.0
    cfg.override_joint_damping = 0.0
    return URDFImporter(cfg).import_urdf()


def finger_colliders(source, directory):
    """A single convex hull joins the proximal slider to the pad across the jaw opening."""
    from pxr import Usd, UsdPhysics

    stage = Usd.Stage.CreateNew(str(Path(directory) / "b601.usda"))
    root = stage.DefinePrim("/ReBot", "Xform")
    root.GetReferences().AddReference(str(source))
    root.GetVariantSet("Physics").SetVariantSelection("physx")
    stage.SetDefaultPrim(root)
    for prim in list(stage.Traverse()):
        if prim.IsInstance() and prim.GetName() in {"gripper_left", "gripper_right"}:
            prim.SetInstanceable(False)
            for mesh in Usd.PrimRange(prim):
                if mesh.HasAPI(UsdPhysics.MeshCollisionAPI):
                    UsdPhysics.MeshCollisionAPI(mesh).GetApproximationAttr().Set(
                        "convexDecomposition"
                    )
    stage.GetRootLayer().Save()
    return stage.GetRootLayer().identifier


def configure(cfg, usd):
    from isaaclab import sim
    from isaaclab.actuators import ImplicitActuatorCfg
    from isaaclab.assets import ArticulationCfg, AssetBaseCfg
    from isaaclab.envs.mdp import JointEffortActionCfg, joint_pos
    from isaaclab.managers import ObservationGroupCfg, ObservationTermCfg
    from isaaclab.sensors import CameraCfg
    from scipy.spatial.transform import Rotation

    # A fixed steel extension carries the mounting feet. Use static colliders
    # so it also supports dropped objects, without entering Arena's task graph.
    def support(name, size, pos):
        return AssetBaseCfg(
            prim_path="{ENV_REGEX_NS}/" + name,
            spawn=sim.CuboidCfg(
                size=size,
                collision_props=sim.CollisionPropertiesCfg(),
                visual_material=sim.PreviewSurfaceCfg(
                    diffuse_color=(0.17, 0.19, 0.21), metallic=0.45
                ),
            ),
            init_state=AssetBaseCfg.InitialStateCfg(pos=pos),
        )

    cfg.scene.mount = support(
        "Mount",
        (TABLE_JOIN - TABLE_FRONT, TABLE_WIDTH, 0.04),
        ((TABLE_JOIN + TABLE_FRONT) / 2, 0, TABLE_Z - 0.02),
    )
    for side, y in (("Left", 0.45), ("Right", -0.45)):
        leg = support(
            "Leg" + side, (0.05, 0.05, 0.66), (TABLE_FRONT + 0.05, y, TABLE_Z - 0.37)
        )
        setattr(cfg.scene, "leg_" + side, leg)

    cfg.sim.dt = DT
    cfg.decimation = DECIMATION
    cfg.episode_length_s = 3600
    cfg.recorders = None
    policy = ObservationGroupCfg()
    policy.joints = ObservationTermCfg(func=joint_pos)
    cfg.observations = {"policy": policy}
    cfg.actions = SimpleNamespace()
    for key in ("ee_frame", "external_camera", "external_camera_2", "wrist_camera"):
        setattr(cfg.scene, key, None)
    for key in vars(cfg.events):
        if "franka" in key:
            setattr(cfg.events, key, None)
    for b, name in enumerate(ARMS):
        spawn = sim.UsdFileCfg(
            usd_path=usd,
            variants={"Physics": "physx"},
            rigid_props=sim.RigidBodyPropertiesCfg(disable_gravity=False),
        )
        rest = dict(
            zip(JOINTS, [*LAYOUT.rest[:6], *[LAYOUT.rest[6] * TRAVEL] * 2], strict=True)
        )
        arm = ArticulationCfg(
            prim_path="{ENV_REGEX_NS}/" + ("Robot" if b == 0 else "Right"),
            spawn=spawn,
            init_state=ArticulationCfg.InitialStateCfg(
                pos=LAYOUT.bases[b],
                rot=tuple(quat_from_yaw(LAYOUT.yaw[b])),
                joint_pos=rest,
            ),
            actuators={
                "arm": ImplicitActuatorCfg(
                    joint_names_expr=[".*"], stiffness=0.0, damping=0.0, armature=ARMATURE
                )
            },
        )
        setattr(cfg.scene, name, arm)
        setattr(
            cfg.actions,
            name,
            JointEffortActionCfg(
                asset_name=name, joint_names=JOINTS, preserve_order=True
            ),
        )
    for name, (eye, center, up) in zip(VIEWS, CAMERAS):
        z = np.subtract(eye, center)
        z /= np.linalg.norm(z)
        x = np.cross(up, z)
        x /= np.linalg.norm(x)
        rot = tuple(
            Rotation.from_matrix(np.stack([x, np.cross(z, x), z], axis=1))
            .as_quat()
            .tolist()
        )
        cam = CameraCfg(
            prim_path="{ENV_REGEX_NS}/Rig_" + name,
            update_period=0.0,
            height=720,
            width=1280,
            data_types=["rgb"],
            spawn=sim.PinholeCameraCfg(
                focal_length=14.0, horizontal_aperture=12.8, clipping_range=(0.01, 10.0)
            ),
            offset=CameraCfg.OffsetCfg(pos=eye, rot=rot, convention="opengl"),
        )
        setattr(cfg.scene, "rig_" + name, cam)


class DroidScene(ArenaEmbodiment):
    """One 240 Hz physics scene for Inspect and the continuous Rigd backend."""

    def _close_env(self):
        if self._env is not None:
            self._env.close()
            self._env = None
            self._tmp.cleanup()
            self._local_points.clear()
            self._layout_template = None

    def close(self):
        self._close_env()
        super().close()

    def build(self, urdf):
        self._ensure_app()
        from isaaclab_arena_environments.cli import (
            get_arena_builder_from_cli,
            get_isaaclab_arena_environments_cli_parser,
        )

        argv = arena_argv(self.spec)
        saved, sys.argv = sys.argv, ["mrrobo", *argv]
        try:
            args = get_isaaclab_arena_environments_cli_parser().parse_args(argv)
        finally:
            sys.argv = saved
        builder = get_arena_builder_from_cli(args)
        cfg, kwargs = builder.build_env_cfg()
        self._tmp = tempfile.TemporaryDirectory()
        configure(
            cfg, finger_colliders(robot_usd(urdf, self._tmp.name), self._tmp.name)
        )
        self._env = builder.make_registered(env_cfg=cfg, env_kwargs=kwargs)
        self.env = self._env.unwrapped
        self.arms = [self.env.scene[name] for name in ARMS]
        self.ids = [[arm.joint_names.index(j) for j in JOINTS] for arm in self.arms]
        if "success" not in self.env.termination_manager.active_terms:
            raise RuntimeError("RoboLab scene has no success condition")

    def _root(self):
        return np.zeros(3), np.array([0.0, 0.0, 0.0, 1.0])

    def start(self, seed):
        self._table_z = TABLE_Z
        self._seed_layout(self._env, seed)
        self._env.reset(seed=seed)
        torch = self._torch
        for obj in self.env.scene.rigid_objects.values():
            pose = np.concatenate(
                [to_np(obj.data.root_pos_w), to_np(obj.data.root_quat_w)], axis=1
            )
            # As in the pilot, allow 12 mm for initial contact settling.
            pose[:, 2] += 0.012
            obj.write_root_pose_to_sim(
                torch.tensor(pose, dtype=torch.float32, device=self.device)
            )
            obj.write_root_velocity_to_sim(torch.zeros((1, 6), device=self.device))
        self.rest = torch.tensor(
            [[*LAYOUT.rest[:6], *[LAYOUT.rest[6] * TRAVEL] * 2]], device=self.device
        )
        self.zero = torch.zeros_like(self.rest)
        for arm, ids in zip(self.arms, self.ids):
            arm.write_joint_position_to_sim(self.rest, joint_ids=ids)
            arm.write_joint_velocity_to_sim(self.zero)
            arm.set_joint_effort_target(self.zero)
        self.steps = 0
        self.time = 0.0
        self.done = self.success = False
        self.supported = [True, True]
        self.jaws = [[(LAYOUT.rest[6], 0.0)] * 2 for _ in ARMS]

    def settle(self, seed, guard):
        self.start(seed)
        for _ in range(96):
            self.step_physics(guard)
        if self.done or guard.phase != "running":
            raise RuntimeError("invalid initial ReBot scene")

    def step_physics(self, guard):
        e = self.env
        efforts = []
        for b, arm in enumerate(self.arms):
            motors = [guard.motors[b, i] for i in range(1, 8)]
            if all(m.enabled for m in motors[:6]):
                self.supported[b] = False
            u = [
                m.target.effort(i, m.state.position, m.state.velocity)
                if m.enabled
                else 0.0
                for i, m in enumerate(motors, 1)
            ]
            efforts.append(u)
            if self.supported[b]:
                arm.write_joint_position_to_sim_index(
                    position=self.rest, joint_ids=self.ids[b]
                )
                arm.write_joint_velocity_to_sim_index(velocity=self.zero)
            else:
                # One command for the parallel jaws. Evaluate both slides against
                # it so an off-centre contact cannot drive the other finger shut.
                jaw = motors[-1]
                forces = [
                    finger_force(jaw.target, p, v) if jaw.enabled else 0.0
                    for p, v in self.jaws[b]
                ]
                u[6] = sum(forces) * TRAVEL
                tau = self._torch.tensor(
                    [[*u[:6], *forces]], device=self.device, dtype=self._torch.float32
                )
                arm.set_joint_effort_target(tau, joint_ids=self.ids[b])
        e.scene.write_data_to_sim()
        e.sim.step(render=False)
        e.scene.update(dt=DT)
        self.steps += 1
        self.time = self.steps * DT
        for b, arm in enumerate(self.arms):
            pos = to_np(arm.data.joint_pos)[0, self.ids[b]]
            vel = to_np(arm.data.joint_vel)[0, self.ids[b]]
            self.jaws[b] = list(zip(pos[6:] / TRAVEL, vel[6:] / TRAVEL))
            pos[6] = (pos[6] + pos[7]) / (2 * TRAVEL)
            vel[6] = (vel[6] + vel[7]) / (2 * TRAVEL)
            for j in range(7):
                key = b, j + 1
                guard.observe(
                    key,
                    Feedback(
                        float(pos[j]),
                        float(vel[j]),
                        efforts[b][j],
                        25,
                        2 if guard.motors[key].enabled else 0,
                    ),
                    self.time,
                )
        # Latch the first terminal outcome. The continuous device server
        # must still simulate motion and return live feedback after release.
        if not self.done and self.steps % DECIMATION == 0:
            e.episode_length_buf += 1
            e.common_step_counter += 1
            e.termination_manager.compute()
            self.success = bool(to_np(e.termination_manager.get_term("success"))[0])
            self.done = self.success or bool(to_np(e.termination_manager.terminated)[0])

    def images(self):
        for _ in range(2):
            self.env.sim.render()
        for name in VIEWS:
            pixels = self.env.scene["rig_" + name].data.output["rgb"][0]
            yield name, Image.fromarray(pixels.cpu().numpy()[:, :, :3])


class DroidBackend(DroidScene):
    """Rigd simulator child. Only CAN feedback and RGB leave the scene during play."""

    def __init__(self, scene, urdf, seed):
        super().__init__(scene)
        self.build(urdf)
        self.reset(seed)

    def reset(self, seed):
        from mrrobo.rigd.safety import Guard

        self.settle(seed, Guard(lambda *args, **kw: None, LAYOUT))
        list(self.images())  # warm the render products before the wall clock starts
        self.time = 0.0
        self.steps = 0

    def step(self, guard):
        self.step_physics(guard)

    def snapshot(self, guard):
        return self.images()

    @staticmethod
    def render(snapshot):
        return ((k, jpeg(image)) for k, image in snapshot)
