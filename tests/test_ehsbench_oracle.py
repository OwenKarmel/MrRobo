"""The EHSBench scripted oracle (mrrobo.embodiments.ehsbench_oracle) through the EHSBench embodiment, as
inspect-robots runs them: the oracle's chunks go through the embodiment's IK layer into a kinematic stand-in for
EHSBenchEnv (no physics: arms go where they are told, a part follows a hand that has closed on it, a cap turns on
its thread until RELEASE_TURNS, then comes free). Each task's own success term ends the episode. Whether the grips
hold under PhysX is for Isaac Sim to show."""

from __future__ import annotations

import math
import types

import numpy as np
import pytest

ehsbench = pytest.importorskip("ehsbench")
pytest.importorskip("inspect_robots")

from scipy.spatial.transform import Rotation  # noqa: E402

from ehsbench import geometry as geo  # noqa: E402
from ehsbench import rig, robot  # noqa: E402
from ehsbench.tasks import TASKS, ArmState, BodyState, SceneState, sample_layout, success  # noqa: E402

from mrrobo.embodiments import ehsbench_plan as P  # noqa: E402
from mrrobo.embodiments.ehsbench import EHSBenchEmbodiment, scene_spec  # noqa: E402
from mrrobo.embodiments.ehsbench_oracle import EHSBenchOraclePolicy, motion, Waypoint  # noqa: E402

DT = 1.0 / rig.CONTROL_HZ


class KinematicEnv:
    """EHSBenchEnv's interface (spec, layout, ik, reset, step, images, close) without a simulator."""

    def __init__(self, task: str):
        self.spec = TASKS[task]
        self.ik = {arm: rig.arm_ik(arm) for arm in rig.ARMS}
        self.g = geo.VESSELS[self.spec.vessel]

    def reset(self, seed: int = 0):
        self.layout = sample_layout(self.spec, seed)
        yaw = Rotation.from_euler("z", self.layout.vessel_yaw)
        start = np.array(self.layout.vessel_pos, float)
        self.poses = {"vessel": [start, yaw], "cap": [start + (0, 0, self.g.seated_cap_z), yaw]}
        for name, r in self.layout.racks.items():
            self.poses["rack" if name == "rack" else f"{name}_rack"] = [np.array([r.x, r.y, 0.0]),
                                                                         Rotation.from_euler("z", r.yaw)]
        for name, sq in self.layout.squares.items():
            self.poses[f"{name}_square"] = [np.array([sq.x, sq.y, 0.0]), Rotation.from_euler("z", sq.yaw)]
        self.held = {}
        self.turned = 0.0
        self.t = 0.0
        self.q = {arm: np.asarray(rig.HOME_Q[arm], float) for arm in rig.ARMS}
        self.grip = {arm: robot.GRIPPER_CLOSED for arm in rig.ARMS}
        return self.state()

    def images(self, *_):
        return {}

    def close(self):
        pass

    def state(self) -> SceneState:
        arms = {}
        for arm in rig.ARMS:
            pos, rot = self.ik[arm].fk(self.q[arm])
            arms[arm] = ArmState(self.q[arm].copy(), self.grip[arm], self.grip[arm], pos, rot, {})
        return SceneState(self.t, arms, {n: BodyState(p.copy(), r.as_quat()) for n, (p, r) in self.poses.items()})

    def _radius(self, part):
        return self.g.cap_radius if part == "cap" else self.g.body_radius

    def step(self, action):
        speed = 0.008349 * DT
        for i, arm in enumerate(rig.ARMS):
            self.q[arm] = np.asarray(action[7 * i:7 * i + 6], float)
            self.grip[arm] += float(np.clip(action[7 * i + 6] - self.grip[arm], -speed, speed))
        self.t += DT
        for arm in rig.ARMS:
            pos, rot = self.ik[arm].fk(self.q[arm])
            R = Rotation.from_matrix(rot)
            for part in ("cap", "vessel"):
                holder = self.held.get(part)
                closed = self.grip[arm] < self._radius(part) - 0.002
                if holder and holder[0] == arm and not closed:
                    del self.held[part]
                elif not holder and closed:
                    p, r = self.poses[part]
                    if part == "vessel":
                        rel = pos - p
                        on = np.linalg.norm(rel[:2]) < 0.006 and 0.0 < rel[2] < self.g.body_top + 0.01
                    else:
                        on = np.linalg.norm(pos - (p + r.apply((0, 0, -0.0195 / 2)))) < 0.006
                    if on:
                        self.held[part] = (arm, R.inv() * r, R.inv().apply(p - pos))
        for part in ("vessel", "cap"):
            if part not in self.held:
                continue
            arm, r_rel, p_rel = self.held[part]
            pos, rot = self.ik[arm].fk(self.q[arm])
            R = Rotation.from_matrix(rot)
            new_p, new_r = pos + R.apply(p_rel), R * r_rel
            if part == "vessel":
                dr = new_r * self.poses["vessel"][1].inv()
                if "cap" not in self.held:
                    cp, cr = self.poses["cap"]
                    self.poses["cap"] = [new_p + dr.apply(cp - self.poses["vessel"][0]), dr * cr]
                self.poses["vessel"] = [new_p, new_r]
            elif self.turned >= 2 * math.pi * geo.RELEASE_TURNS:
                self.poses["cap"] = [new_p, new_r]
            else:   # on the thread: only the turn about the vessel's axis counts, and it walks the cap up
                vp, vr = self.poses["vessel"]
                old = (vr.inv() * self.poses["cap"][1]).as_euler("zyx")[0]
                turn = math.remainder((vr.inv() * new_r).as_euler("zyx")[0] - old, 2 * math.pi)
                self.turned = max(0.0, self.turned + turn)
                rise = geo.threads.PITCH * self.turned / (2 * math.pi)
                self.poses["cap"] = [vp + vr.apply((0, 0, self.g.seated_cap_z + rise)),
                                     vr * Rotation.from_euler("z", self.turned)]
                self.held["cap"] = (arm, R.inv() * self.poses["cap"][1], R.inv().apply(self.poses["cap"][0] - pos))
        state = self.state()
        won = success(state, self.layout, self.spec)
        truncated = self.t >= self.spec.episode_length_s
        return types.SimpleNamespace(state=state, success=won, terminated=won, truncated=truncated,
                                     done=won or truncated)


def rollout(task: str, seed: int):
    spec = scene_spec(task)
    env = KinematicEnv(task)
    embodiment = EHSBenchEmbodiment(spec, env=env, privileged=True, cameras=False)
    policy = EHSBenchOraclePolicy(spec)
    policy.reset(None)
    obs = embodiment.reset(types.SimpleNamespace(metadata={"seed": seed}, instruction=spec.instruction))
    phases, steps = [], 0
    while True:
        chunk = policy.act(obs)
        phases.append(policy.phase)
        for action in chunk.actions:
            result = embodiment.step(action)
            obs, steps = result.observation, steps + 1
            if result.terminated or result.truncated:
                return result.terminated, policy, embodiment, phases, steps
        if chunk.terminal is not None:
            return False, policy, embodiment, phases, steps


def test_snapshot_carries_what_the_oracle_plans_from():
    spec = scene_spec("pick_place_tube")
    env = KinematicEnv("pick_place_tube")
    embodiment = EHSBenchEmbodiment(spec, env=env, privileged=True, cameras=False)
    obs = embodiment.reset(types.SimpleNamespace(metadata={"seed": 3}, instruction=None))
    priv = obs.extra["privileged"]
    assert set(priv["objects"]) == {"vessel", "cap"}
    assert set(priv["racks"]) == {"source", "destination"}
    wells = np.array(priv["destinations"]["vessel"])
    assert np.allclose(wells[:, :2], env.layout.destination_wells())
    assert priv["completion"] == [False]
    assert "layout" not in priv and obs.state["eef_state"].shape == (12,)


def test_motion_holds_until_the_gripper_has_slewed():
    start = np.zeros(12)
    target = start.copy()
    target[5] = 1.0   # left gripper fully closed: 50 mm of travel at 8.35 mm/s
    steps = motion(start, Waypoint(target))
    assert len(steps) * DT >= 0.05 / 0.008349


@pytest.mark.parametrize("task", sorted(TASKS))
@pytest.mark.parametrize("seed", [0, 1, 2])
def test_oracle_succeeds_kinematically(task, seed):
    ok, policy, embodiment, phases, steps = rollout(task, seed)
    assert ok, (policy.phase, phases[-6:])
    assert steps * DT < TASKS[task].episode_length_s
    assert sum(embodiment._ik.failed.values()) == 0, embodiment._ik.failed


@pytest.mark.parametrize("seed", (21, 61, 83))
def test_close_tube_grasp_is_reachable_with_the_wrist_stop(seed):
    layout = sample_layout("lift_tube", seed)
    racks = [P.Rack(r.x, r.y, r.yaw) for r in layout.racks.values()]
    inp = P.PlanInput(TASKS["lift_tube"], np.asarray(layout.vessel_pos), racks=racks)
    iks = {arm: rig.arm_ik(arm) for arm in rig.ARMS}
    grip = P.plan_lift(inp, iks).grip
    q = grip.q
    assert q[2] >= robot.minimum_elbow(q[3], q[4])
    assert np.linalg.norm(iks[grip.arm].fk(q)[0] - grip.pos) < P.IK_TOL[0]


@pytest.mark.parametrize("task", sorted(TASKS))
def test_every_seed_plans(task):
    env = KinematicEnv(task)
    spec = scene_spec(task)
    embodiment = EHSBenchEmbodiment(spec, env=env, privileged=True, cameras=False)
    policy = EHSBenchOraclePolicy(spec)
    for seed in range(10):
        obs = embodiment.reset(types.SimpleNamespace(metadata={"seed": seed}, instruction=None))
        policy.reset(None)
        policy._obs = obs
        plan = P.plan(policy._plan_input(), policy.iks)
        if plan.place is not None:   # carried without turning the vessel over in the hand
            assert plan.place.tilt == plan.grip.tilt and plan.place.height == plan.grip.height


@pytest.mark.parametrize("dtype", (np.float32, np.float64))
def test_hand_box_hits_include_overlaps_once_and_preserve_strict_faces(dtype):
    rng = np.random.default_rng(507)
    gap = .031
    margin = .003
    boxes = P.hand_boxes(gap)
    faces = []
    for lo, hi in boxes:
        a = np.subtract(lo, margin).astype(dtype)
        b = np.add(hi, margin).astype(dtype)
        faces.extend([a, b, np.nextafter(a, np.inf), np.nextafter(b, -np.inf)])
    points = np.vstack([rng.uniform(-.1, .1, size=(4096, 3)).astype(dtype), faces])
    for rotation in (np.eye(3), Rotation.from_rotvec([.31, -.7, .9]).as_matrix()):
        rot = rotation.astype(dtype)
        pos = np.zeros(3, dtype=dtype)
        local = (points - pos) @ rot
        inside = np.zeros(len(points), bool)
        for lo, hi in boxes:
            inside |= np.all((local > np.subtract(lo, margin)) & (local < np.add(hi, margin)), axis=1)
        assert P.in_hand(points, pos, rot, gap, margin) == inside.sum()
    for xy in (points[:, :2], points[:300, :2].reshape(20, 15, 2)):
        np.testing.assert_array_equal(P._radius(xy), np.linalg.norm(xy, axis=-1))
