"""Isaac Sim 6.2 backend. All Kit calls stay on the process main thread."""

import math
import tempfile
from pathlib import Path

from PIL import Image

from .protocol import Feedback
from .scene import CAMERAS, DT, VIEWS, Scene, jpeg


class Isaac(Scene):
    def __init__(self, layout, task, seed, urdf, cameras=None):
        super().__init__(layout, task, seed)
        from isaacsim import SimulationApp

        self.app = SimulationApp(
            {
                "headless": True,
                "disable_viewport_updates": True,
                "width": 64,
                "height": 64,
                "multi_gpu": False,
                "renderer": "RaytracedLighting",
            }
        )
        import omni.replicator.core as rep
        import omni.usd
        from isaacsim.asset.importer.urdf import URDFImporter, URDFImporterConfig
        from isaacsim.core.experimental.prims import Articulation, RigidPrim
        from isaacsim.core.simulation_manager import SimulationManager
        from pxr import Gf, UsdGeom, UsdLux, UsdPhysics

        self.sim = SimulationManager
        self.rep = rep
        self.tmp = tempfile.TemporaryDirectory()
        cfg = URDFImporterConfig()
        cfg.urdf_path = str(Path(urdf).resolve(strict=True))
        cfg.usd_path = self.tmp.name
        cfg.fix_base = True
        cfg.merge_fixed_joints = False
        cfg.override_joint_stiffness = 0.0
        cfg.override_joint_damping = 0.0
        usd = URDFImporter(cfg).import_urdf()
        stage = omni.usd.get_context().get_stage()
        UsdGeom.SetStageMetersPerUnit(stage, 1.0)
        UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
        for b, base in enumerate(layout.bases):
            root = UsdGeom.Xform.Define(stage, f"/World/rebot{b}")
            root.GetPrim().GetReferences().AddReference(usd)
            variants = root.GetPrim().GetVariantSets()
            for variant in variants.GetNames():
                vs = variants.GetVariantSet(variant)
                for choice in vs.GetVariantNames():
                    if choice.lower() == "physx":
                        vs.SetVariantSelection(choice)
            if not any(
                p.HasAPI(UsdPhysics.ArticulationRootAPI)
                for p in stage.Traverse()
                if str(p.GetPath()).startswith(str(root.GetPath()))
            ):
                UsdPhysics.ArticulationRootAPI.Apply(root.GetPrim())
            root.ClearXformOpOrder()
            root.AddTranslateOp().Set(Gf.Vec3d(*base))
            root.AddRotateZOp().Set(math.degrees(layout.yaw[b]))

        def cube(name, center, size, color):
            obj = UsdGeom.Cube.Define(stage, "/World/" + name)
            obj.CreateSizeAttr(1.0)
            obj.AddTranslateOp().Set(Gf.Vec3d(*center))
            obj.AddScaleOp().Set(Gf.Vec3f(*size))
            obj.CreateDisplayColorAttr([color])
            UsdPhysics.CollisionAPI.Apply(obj.GetPrim())
            return obj.GetPrim()

        cube("table", (0.3, 0, -0.025), (1.0, 1.5, 0.05), (0.45, 0.32, 0.19))
        obj = cube("block", self.block, (0.05,) * 3, (0.9, 0.03, 0.02))
        if task == "touch":
            # The target marks a TCP region. It must not push the passive fingers away.
            obj.RemoveAPI(UsdPhysics.CollisionAPI)
        else:
            UsdPhysics.RigidBodyAPI.Apply(obj)
            UsdPhysics.MassAPI.Apply(obj).CreateMassAttr(0.06)
        x, y, _ = self.goal
        if task == "block_in_bin":
            for k, s in enumerate((-1, 1)):
                cube(f"x{k}", (x + 0.085 * s, y, 0.03), (0.01, 0.18, 0.06), (0, 0.2, 0.8))
                cube(f"y{k}", (x, y + 0.085 * s, 0.03), (0.16, 0.01, 0.06), (0, 0.2, 0.8))
        if task == "block_on_plate":
            cube("plate", (x, y, 0.004), (0.18, 0.18, 0.008), (0.02, 0.7, 0.1))
        UsdLux.DomeLight.Define(stage, "/World/light").CreateIntensityAttr(1300.0)
        self.views = []
        for j, (eye, center, up) in enumerate(CAMERAS):
            cal = cameras[j] if cameras else {}
            cam = UsdGeom.Camera.Define(stage, "/World/" + VIEWS[j])
            matrix = Gf.Matrix4d().SetLookAt(
                *[Gf.Vec3d(*cal.get(k, v)) for k, v in zip(("eye", "center", "up"), (eye, center, up))]
            )
            cam.AddTransformOp().Set(matrix.GetInverse())
            cam.CreateClippingRangeAttr((0.01, 10.0))
            cam.CreateHorizontalApertureAttr(12.8)
            cam.CreateVerticalApertureAttr(7.2)
            cam.CreateFocalLengthAttr(cal.get("fx", 1400.0) / 100)
            cam.CreateHorizontalApertureOffsetAttr((cal.get("cx", 640) - 640) / 100)
            cam.CreateVerticalApertureOffsetAttr((360 - cal.get("cy", 360)) / 100)
            product = rep.create.render_product(str(cam.GetPath()), (1280, 720))
            annotator = rep.AnnotatorRegistry.get_annotator("rgb")
            annotator.attach([product])
            self.views.append((product, annotator))
        self.app.update()
        self.sim.setup_simulation(dt=DT, device="cpu")
        self.arms = Articulation(["/World/rebot0", "/World/rebot1"])
        self.object = RigidPrim("/World/block") if task != "touch" else None
        self.sim.initialize_physics()
        names = [f"joint{i}" for i in range(1, 7)] + ["gripper_joint1", "gripper_joint2"]
        self.indices = [self.arms.dof_names.index(name) for name in names]
        self.arms.set_dof_gains(0.0, 0.0)
        self.arms.set_dof_armatures(0.025)
        self.arms.set_dof_velocities(0.0)
        self.arms.set_dof_positions(
            [list(layout.rest[:6]) + [layout.rest[6] * 0.05] * 2] * 2, dof_indices=self.indices
        )
        self.supported = [True, True]
        self.arms.set_link_enabled_gravities(False)
        self.app.update()

    def step(self, guard):
        efforts = []
        for b in range(2):
            # An initially supported arm is released once its six axes are enabled.
            if self.supported[b] and all(guard.motors[b, i].enabled for i in range(1, 7)):
                self.arms.set_link_enabled_gravities(True, indices=[b])
                self.supported[b] = False
            row = []
            for i in range(1, 8):
                m = guard.motors[b, i]
                s = m.state
                row.append(m.target.effort(i, s.position, s.velocity) if m.enabled else 0.0)
            # Two 50 mm prismatic fingers per radian of gripper travel.
            efforts.append(row[:6] + [row[6] * 10] * 2)
        self.arms.set_dof_efforts(efforts, dof_indices=self.indices)
        self.sim.step(update_fabric=self.sim.is_fabric_enabled())
        for b, supported in enumerate(self.supported):
            if supported and not any(guard.motors[b, i].enabled for i in range(1, 8)):
                self.arms.set_dof_positions(
                    [list(self.layout.rest[:6]) + [self.layout.rest[6] * 0.05] * 2],
                    indices=[b],
                    dof_indices=self.indices,
                )
                self.arms.set_dof_velocities(0.0, indices=[b])
        self.time += DT
        pos = self.arms.get_dof_positions().numpy()[:, self.indices]
        vel = self.arms.get_dof_velocities().numpy()[:, self.indices]
        for b in range(2):
            for j in range(7):
                key = (b, j + 1)
                scale = 20 if j == 6 else 1
                guard.observe(
                    key,
                    Feedback(
                        float(pos[b, j]) * scale,
                        float(vel[b, j]) * scale,
                        efforts[b][j] / (10 if j == 6 else 1),
                        25,
                        2 if guard.motors[key].enabled else 0,
                    ),
                    self.time,
                )
        if self.object:
            self.block = tuple(self.object.get_world_poses()[0].numpy()[0])
        tips = [self.layout.points(b, tuple(q))[-1] for b, q in enumerate(guard.measured)]
        self.success = bool(self.detect(tips, [q[6] for q in guard.measured]))

    def snapshot(self, guard):
        self.rep.orchestrator.step(rt_subframes=1, delta_time=0.0, pause_timeline=True)
        return [view.get_data() for _, view in self.views]

    def render(self, snapshot):
        for name, pixels in zip(VIEWS, snapshot):
            if pixels is not None and pixels.size:
                yield name, jpeg(Image.fromarray(pixels[:, :, :3]))

    def reset(self, seed):
        super().__init__(self.layout, self.task, seed)
        self.supported = [True, True]
        self.arms.set_link_enabled_gravities(False)
        self.arms.set_dof_positions(
            [list(self.layout.rest[:6]) + [self.layout.rest[6] * 0.05] * 2] * 2, dof_indices=self.indices
        )
        self.arms.set_dof_velocities(0.0)
        self.arms.set_dof_efforts(0.0)
        if self.object:
            self.object.set_world_poses(positions=[self.block], orientations=[[1.0, 0.0, 0.0, 0.0]])
            self.object.set_velocities([[0.0, 0.0, 0.0]], [[0.0, 0.0, 0.0]])

    def close(self):
        self.tmp.cleanup()
        self.app.close()


def _simulate(pipe, layout, task, seed, urdf, cameras, droid_scene=None):
    """Kit owns its main thread. No network-facing simulator API."""
    from .safety import Guard

    if droid_scene:
        from mrrobo.rebot.arena import DroidBackend

        sim = DroidBackend(droid_scene, urdf, seed)
    else:
        sim = Isaac(layout, task, seed, urdf, cameras)
    guard = Guard(lambda *a, **k: None, layout)
    pipe.send("ready")
    try:
        while (msg := pipe.recv()) is not None:
            if isinstance(msg, int):
                sim.reset(msg)
                guard = Guard(lambda *a, **k: None, layout)
                pipe.send("ready")
                continue
            commands, steps, render = msg
            for motor, command in zip(guard.motors.values(), commands, strict=True):
                motor.enabled, motor.target = command
            for _ in range(steps):
                sim.step(guard)
                # Return the triggering feedback before another step overwrites it.
                if guard.protective_hold:
                    guard.protective_hold = False
                    break
            images = list(sim.render(sim.snapshot(guard))) if render else []
            pipe.send((sim.time, sim.success, [m.state for m in guard.motors.values()], images, guard.termination))
    finally:
        sim.close()


class Simulator:
    """Keep CAN responsive while the GPU is rendering. Only one batch in flight."""

    def __init__(self, *args, droid_scene=None):
        import multiprocessing

        ctx = multiprocessing.get_context("spawn")
        self.pipe, child = ctx.Pipe()
        self.droid_scene = droid_scene
        self.process = ctx.Process(target=_simulate, args=(child, *args, droid_scene))
        self.process.start()
        child.close()
        self.ready()

    def ready(self):
        if not self.pipe.poll(300) or self.pipe.recv() != "ready":
            self.process.terminate()
            raise RuntimeError("simulator failed to start")
        self.busy = False
        self.success = False
        self.time = self.next_render = 0.0

    def reset(self, seed):
        self.pipe.send(seed)
        self.ready()

    def close(self):
        if self.process.is_alive():
            self.pipe.send(None)
            self.process.join(8)
            if self.process.is_alive():
                self.process.terminate()
                self.process.join()
        self.pipe.close()

    def receive(self, guard, cameras, now):
        if not self.pipe.poll(10):
            raise TimeoutError("Isaac failed to return the final physics state")
        self.time, self.success, states, images, termination = self.pipe.recv()
        if termination:
            details = dict(termination)
            details.pop("time")
            guard.trip(details.pop("reason"), now, **details)
        for key, state in zip(guard.motors, states, strict=True):
            # ENABLE/STOP can arrive while this physics batch is in flight.
            # The bus owner has already acknowledged the new drive mode.
            state.mode = 2 if guard.motors[key].enabled else 0
            guard.observe(key, state, self.time)
        if images:
            cameras.jobs.put_nowait(images)
        self.busy = False

    @staticmethod
    def render(images):
        return images

    def advance(self, guard, cameras, now):
        if self.busy:
            if not self.pipe.poll():
                return
            self.receive(guard, cameras, now)
            if guard.protective_hold:
                return
        if now >= self.time + DT:
            steps = min(8, int((now - self.time) / DT))
            # Preserve physics ticks. Drop render slots when falling behind.
            # A busy simulator can run below real time. Even then, ensure
            # the startup check and the controller continue receiving frames.
            due = self.time >= self.next_render and now - self.time < 0.05
            if self.time >= self.next_render + 0.20:
                due = True
            render = due and not cameras.jobs.full()
            if render:
                self.next_render = self.time + 1 / 30
            self.pipe.send(([(m.enabled, m.target) for m in guard.motors.values()], steps, render))
            self.busy = True
