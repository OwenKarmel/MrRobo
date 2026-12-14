"""robotd: motion, sessions on the fake robot, HTTP + client + MCP, URDF IK, the reBot and Arena backends."""

from __future__ import annotations

import json
import math
import shutil
import subprocess
import sys
import threading
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from mrrobo.robotd import motion
from mrrobo.robotd.backends.fake import FakeBackend
from mrrobo.robotd.client import Robot
from mrrobo.robotd.kinematics import Chain
from mrrobo.robotd.server import RobotServer
from mrrobo.robotd.session import Session

ROOT = Path(__file__).resolve().parents[1]

# --------------------------------------------------------------------------- motion


def test_min_jerk_profile_ends_at_rest_and_keeps_the_peak_speed():
    start, goal, speed, hz = np.array([0.4, 0, 0.3, 0.0]), np.array([0.7, 0.2, 0.1, 0.0]), 0.2, 15.0
    labels = ("x", "y", "z", "yaw")
    n = motion.move_steps(motion.pose_duration(labels, start, goal, speed, 1.0), hz)
    path = np.array([start] + [motion.interpolate_pose(labels, start, goal, f) for f in motion.profile(n)])
    speeds = np.linalg.norm(np.diff(path[:, :3], axis=0), axis=1) * hz
    assert np.allclose(path[-1], goal)
    assert speeds.max() <= speed * 1.01
    assert speeds[0] < 0.2 * speed and speeds[-1] < 0.2 * speed  # gentle start and stop


def test_rotations_round_trip_and_slerp_takes_the_short_way():
    rng = np.random.default_rng(0)
    for _ in range(50):
        rpy = rng.uniform([-3, -1.5, -3], [3, 1.5, 3])
        m = motion.rpy_to_matrix(*rpy)
        assert np.allclose(motion.rpy_to_matrix(*motion.matrix_to_rpy(m)), m, atol=1e-9)
        assert np.allclose(motion.quat_to_matrix(motion.matrix_to_quat(m)), m, atol=1e-9)
    labels = ("x", "y", "z", "roll", "pitch", "yaw")
    a = np.array([0, 0, 0, 0, 0, 3.0])
    b = np.array([0, 0, 0, 0, 0, -3.0])  # 0.28 rad apart across +-pi
    mid = motion.interpolate_pose(labels, a, b, 0.5)
    assert motion.pose_distance(labels, a, mid)[1] == pytest.approx(math.pi - 3.0, abs=1e-6)


# --------------------------------------------------------------------------- sessions


def fake_session(**kw) -> tuple[Session, FakeBackend]:
    backend = FakeBackend(arms=kw.pop("arms", "single"), orientation=kw.pop("orientation", "yaw"))
    session = Session(backend, seed=kw.pop("seed", 3), **kw)
    session.start()
    return session, backend


def test_fake_task_solved_with_go_and_grip():
    session, backend = fake_session()
    x, y, z = backend.marker
    assert f"x={round(float(x), 3)}" in session.instruction
    out = session.handle({"op": "go", "x": x, "y": y, "z": z + 0.1})
    assert out["ok"] and not out["episode"]["over"] and out["arms"]["arm"]["error_mm"] < 5
    out = session.handle({"op": "run", "commands": [{"op": "go", "z": z}, {"op": "grip", "value": "close"}]})
    assert out["episode"] == {**out["episode"], "over": True, "reason": "success"}
    assert session.handle({"op": "go", "z": 0.3})["error"] == "the episode is over (success)"
    result = session.result()
    assert result["status"] == "ended" and result["outcome"]["success"] is True and result["commands"] == 4


def test_refusals_do_not_move_the_robot():
    session, _ = fake_session()
    for cmd, message in [
        ({"op": "go", "x": 5.0}, "outside the workspace"),
        ({"op": "go", "x": 0.8, "y": 0.5, "z": 0.6}, "out of reach"),
        ({"op": "go", "x": 0.5, "speed": 3}, "speed must be"),
        ({"op": "go", "pitch": 0.3}, "unknown field"),
        ({"op": "grip", "value": 2}, "gripper must be"),
        ({"op": "joints", "positions": {"a": 1}}, "Cartesian commands only"),
        ({"op": "fly"}, "unknown op"),
    ]:
        out = session.handle(cmd)
        assert not out["ok"] and message in out["error"], (cmd, out)
    assert session.steps == 0 and session.refused == 7


def test_step_budget_ends_the_episode():
    session, _ = fake_session(max_steps=10)
    out = session.handle({"op": "go", "x": 0.7, "y": 0.3, "z": 0.1})
    assert not out["ok"] and out["episode"]["reason"] == "step_budget" and session.steps == 10
    assert session.result()["outcome"]["success"] is False


def test_bimanual_moves_arms_together_and_needs_arm_names():
    session, _ = fake_session(arms="bimanual", orientation="rpy")
    assert "name the arm" in session.handle({"op": "go", "x": 0.5})["error"]
    out = session.handle({"op": "go", "arms": {"left": {"x": 0.5, "roll": 0.4}, "right": {"x": 0.55, "yaw": -1.0}}})
    assert out["ok"], out
    arms = session.handle({"op": "state"})["arms"]
    assert arms["left"]["pose"]["x"] == pytest.approx(0.5, abs=0.006) and arms["left"]["pose"]["roll"] == pytest.approx(0.4, abs=0.04)
    assert arms["right"]["pose"]["yaw"] == pytest.approx(-1.0, abs=0.04)
    assert session.handle({"op": "grip", "arm": "all", "value": "close"})["ok"]
    assert all(a["gripper"] > 0.9 for a in session.handle({"op": "state"})["arms"].values())


def test_batch_stops_at_the_first_refusal():
    session, _ = fake_session()
    out = session.handle({"op": "run", "commands": [{"op": "go", "z": 0.3}, {"op": "go", "z": 9}, {"op": "go", "z": 0.2}]})
    assert out["ok"] and out["completed"] == 1 and len(out["results"]) == 2
    assert out["arms"]["arm"]["commanded"]["z"] == pytest.approx(0.3)


def test_operator_judgement_fills_in_an_undetectable_success():
    session, backend = fake_session()
    backend.outcome = lambda: {"success": None}  # as on hardware
    session.handle({"op": "done"})
    assert session.result()["status"] == "awaiting_judgement"
    session.judge(True, "looks right")
    assert session.result()["outcome"] == {"success": True, "judged_by": "operator"}


# --------------------------------------------------------------------------- HTTP, client, MCP


@pytest.fixture
def server(tmp_path):
    session = Session(FakeBackend(), seed=5, log_path=tmp_path / "log.jsonl")
    srv = RobotServer(session, "127.0.0.1", 0, admin_token="secret")
    srv.start_episode().result()
    thread = threading.Thread(target=srv.serve_forever, daemon=True)
    thread.start()
    yield srv, f"http://127.0.0.1:{srv.server_address[1]}"
    srv.shutdown()
    srv.server_close()


def test_http_client_round_trip(server, tmp_path, capsys):
    srv, url = server
    robot = Robot(url)
    assert robot.info()["arms"]["arm"]["pose"] == ["x", "y", "z", "yaw"]
    paths = robot.look(directory=tmp_path)
    assert set(paths) == {"overhead", "side"} and Path(paths["side"]).read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"
    assert robot.result()["status"] == "running"
    from mrrobo.robotd.client import main

    assert main(["--url", url, "go", "x=0.5", "z=0.25", "--speed", "0.2"]) == 0
    assert json.loads(capsys.readouterr().out)["arms"]["arm"]["commanded"]["x"] == 0.5
    assert main(["--url", url, "go", "x=9"]) == 1
    capsys.readouterr()
    assert robot._request("POST", "/admin/judge", {"success": True})["ok"] is False  # no token
    robot.done()
    result = robot.result()
    assert result["status"] == "ended" and result["commands"] == 3 and result["refused"] == 1
    assert [json.loads(line).get("op") for line in robot.log().splitlines()][-3:] == ["go", None, "done"]  # the end event, then the done command


def _mcp(cmd: list[str], url: str, cwd: Path | None = None) -> list[dict]:
    msgs = [
        {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {"protocolVersion": "2025-03-26", "capabilities": {}}},
        {"jsonrpc": "2.0", "method": "notifications/initialized"},
        {"jsonrpc": "2.0", "id": 2, "method": "tools/list"},
        {"jsonrpc": "2.0", "id": 3, "method": "tools/call", "params": {"name": "robot_look", "arguments": {"cameras": ["side"]}}},
        {"jsonrpc": "2.0", "id": 4, "method": "tools/call", "params": {"name": "robot_go", "arguments": {"arms": {"arm": {"z": 0.2}}}}},
        {"jsonrpc": "2.0", "id": 5, "method": "tools/call", "params": {"name": "robot_go", "arguments": {"arms": {"arm": {"z": 7}}}}},
    ]
    proc = subprocess.run(cmd, input="\n".join(json.dumps(m) for m in msgs) + "\n", capture_output=True, text=True,
                          timeout=60, cwd=cwd, env={"MRROBO_ROBOT_URL": url, "PATH": "/usr/bin:/bin"})
    assert proc.returncode == 0, proc.stderr
    return [json.loads(line) for line in proc.stdout.splitlines()]


def _check_mcp(replies: list[dict]) -> None:
    assert [r["id"] for r in replies] == [1, 2, 3, 4, 5]
    assert replies[0]["result"]["protocolVersion"] == "2025-03-26"
    assert "robot_go" in {t["name"] for t in replies[1]["result"]["tools"]}
    image = replies[2]["result"]["content"][1]
    assert image["type"] == "image" and image["mimeType"] == "image/png"
    assert replies[3]["result"]["isError"] is False
    assert replies[4]["result"]["isError"] is True and "outside the workspace" in replies[4]["result"]["content"][0]["text"]


def test_mcp_server(server):
    _check_mcp(_mcp([sys.executable, "-m", "mrrobo.robotd.mcp"], server[1], cwd=ROOT))


def test_mcp_and_client_work_copied_on_their_own(server, tmp_path):
    """As in an agent container: the two files without mrrobo (-S keeps site-packages out)."""
    shutil.copy(ROOT / "mrrobo/robotd/client.py", tmp_path / "robot_client.py")
    shutil.copy(ROOT / "mrrobo/robotd/mcp.py", tmp_path / "robot_mcp.py")
    _check_mcp(_mcp([sys.executable, "-S", str(tmp_path / "robot_mcp.py")], server[1], cwd=tmp_path))


# --------------------------------------------------------------------------- kinematics and the reBot backend

URDF = """<robot name="arm6">
  <link name="base_link"/><link name="l1"/><link name="l2"/><link name="l3"/><link name="l4"/><link name="l5"/>
  <link name="l6"/><link name="tool"/>
  <joint name="j1" type="revolute"><parent link="base_link"/><child link="l1"/><origin xyz="0 0 0.1"/>
    <axis xyz="0 0 1"/><limit lower="-2.6" upper="2.6"/></joint>
  <joint name="j2" type="revolute"><parent link="l1"/><child link="l2"/><origin xyz="0 0 0.05"/>
    <axis xyz="0 1 0"/><limit lower="-3.1" upper="3.1"/></joint>
  <joint name="j3" type="revolute"><parent link="l2"/><child link="l3"/><origin xyz="0.25 0 0"/>
    <axis xyz="0 1 0"/><limit lower="-3.1" upper="3.1"/></joint>
  <joint name="j4" type="revolute"><parent link="l3"/><child link="l4"/><origin xyz="0.22 0 0"/>
    <axis xyz="0 1 0"/><limit lower="-3.1" upper="3.1"/></joint>
  <joint name="j5" type="revolute"><parent link="l4"/><child link="l5"/><origin xyz="0.05 0 0"/>
    <axis xyz="0 0 1"/><limit lower="-3.1" upper="3.1"/></joint>
  <joint name="j6" type="revolute"><parent link="l5"/><child link="l6"/><origin xyz="0.05 0 0"/>
    <axis xyz="1 0 0"/><limit lower="-3.1" upper="3.1"/></joint>
  <joint name="tool_fixed" type="fixed"><parent link="l6"/><child link="tool"/><origin xyz="0.04 0 0"/></joint>
</robot>"""


def test_urdf_ik_recovers_poses_from_fk():
    chain = Chain.from_urdf(URDF, "base_link", "tool", (0.02, 0, 0))
    assert chain.names == ["j1", "j2", "j3", "j4", "j5", "j6"]
    rng = np.random.default_rng(1)
    for _ in range(20):
        q = rng.uniform(-1.0, 1.0, 6)
        target = chain.fk(q)
        result = chain.ik(target, q + rng.normal(0, 0.3, 6))
        assert result.ok, result
        reached = chain.fk(result.q)
        assert np.linalg.norm(reached[:3, 3] - target[:3, 3]) <= 0.002
        assert motion.rotation_angle(reached[:3, :3], target[:3, :3]) <= math.radians(1.0) + 1e-9
    far = np.eye(4)
    far[:3, 3] = [2.0, 0, 0]
    assert not chain.ik(far, np.zeros(6)).ok


class FakeDriver:
    def __init__(self, prefixes=("left_", "right_")):
        self.joints = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_yaw", "wrist_roll", "gripper"]
        self.pos = {f"{p}{j}.pos": 0.0 for p in prefixes for j in self.joints}
        self.pos.update({f"{p}shoulder_lift.pos": -30.0 for p in prefixes})
        self.pos.update({f"{p}elbow_flex.pos": 60.0 for p in prefixes})
        self.writes = []

    def connect(self):
        pass

    def action_keys(self):
        return list(self.pos)

    def read(self):
        return {**self.pos, "top": np.zeros((48, 64, 3), dtype=np.uint8)}

    def write(self, action):
        self.writes.append(dict(action))
        self.pos.update(action)

    def disconnect(self):
        pass


def rebot_config(tmp_path, **over):
    import yaml

    (tmp_path / "arm.urdf").write_text(URDF)
    cfg = yaml.safe_load((ROOT / "configs/rebot_b601_rs_bimanual.yaml").read_text())
    cfg.update(urdf="arm.urdf", base_link="base_link", tip_link="tool", control_hz=200.0,
               workspace_low=[-0.8, -0.9, 0.0, -3.1416, -1.5708, -3.1416], workspace_high=[0.8, 0.9, 0.8, 3.1416, 1.5708, 3.1416])
    cfg.update(over)
    path = tmp_path / "rig.yaml"
    path.write_text(yaml.safe_dump(cfg))
    return path


def test_rebot_backend_moves_both_arms_through_ik(tmp_path):
    from mrrobo.robotd.backends.rebot import ReBotBackend

    driver = FakeDriver()
    backend = ReBotBackend.from_config(rebot_config(tmp_path), driver)
    session = Session(backend, seed=0, settle_s=0.05)
    session.start()
    info = session.handle({"op": "info"})
    assert set(info["arms"]) == {"left", "right"} and info["control_hz"] == 200.0
    start = session.handle({"op": "state"})["arms"]
    goal_left = {k: start["left"]["pose"][k] for k in ("x", "y", "z", "roll", "pitch", "yaw")}
    goal_left["x"] = goal_left["x"] - 0.05
    goal_left["z"] = goal_left["z"] + 0.04
    out = session.handle({"op": "go", "speed": 0.25, "arms": {"left": {**goal_left, "gripper": 1}}})
    assert out["ok"], out
    assert out["arms"]["left"]["error_mm"] < 4 and out["arms"]["left"]["gripper"] == pytest.approx(1.0)
    steps = [max(abs(a[k] - b[k]) for k in a) for a, b in zip(driver.writes[1:], driver.writes[:-1])]
    assert max(steps) <= 4.0 + 1e-6  # max_joint_step_deg (gripper included: 60 driver units over many steps)
    out = session.handle({"op": "go", "arms": {"right": {"x": 0.79, "y": -0.3, "z": 0.75}}})
    assert not out["ok"] and "no IK solution" in out["error"]
    out = session.handle({"op": "joints", "arm": "right", "positions": {"wrist_roll": 20}, "speed": 60})
    assert out["ok"] and driver.pos["right_wrist_roll.pos"] == pytest.approx(20.0)
    assert session.look(["top"])["top"][:4] == b"\x89PNG"
    session.handle({"op": "done"})
    assert session.result()["status"] == "awaiting_judgement"


def test_rebot_backend_checks_the_robot_keys(tmp_path):
    from mrrobo.robotd.backends.rebot import ReBotBackend

    backend = ReBotBackend.from_config(rebot_config(tmp_path), FakeDriver(prefixes=("l_", "r_")))
    with pytest.raises(RuntimeError, match="no action key"):
        backend.reset(0)


# --------------------------------------------------------------------------- Arena backend (stub embodiment)


class StubEmbodiment:
    def __init__(self, spec, device="cuda:0"):
        self.spec, self.pose, self.n = spec, np.array([0.5, 0.0, 0.3, 0.0, 0.0]), 0
        self.prelude = self.view = None

    def reset(self, scene, *, seed=None):
        self.seed, self.n = seed, 0

    def _eef_state(self):
        return self.pose.copy()

    def _read_cameras(self):
        return {c.name: np.zeros((8, 8, 3), np.uint8) for c in self.spec.cameras}

    def step(self, action):
        self.pose = np.asarray(action.data, dtype=float)
        self.n += 1
        lift = self.pose[2] > 0.35
        success = self.pose[4] >= 0.5 and lift
        info = {"subtasks": {"nearby": True, "grasp": self.pose[4] >= 0.5, "lift": lift, "transport": False},
                "progress": {"reach": 0.8, "carry": 0.1}, "success": success}
        return SimpleNamespace(terminated=success, truncated=False, termination_reason="success" if success else None, info=info)

    def close(self):
        pass


def test_arena_backend_scores_like_the_inspect_path(monkeypatch):
    import mrrobo.embodiments.embodiment as emb

    monkeypatch.setattr(emb, "ArenaEmbodiment", StubEmbodiment)
    from mrrobo.robotd.backends.arena import ArenaBackend

    backend = ArenaBackend(ROOT / "harbor/droid/banana_in_bowl")
    assert backend.info.control_hz == 15.0 and backend.info.cameras == ("external", "wrist")
    session = Session(backend, seed=4, max_steps=2000)
    session.start()
    assert session.instruction == "Pick up the banana and place it in the bowl"
    assert backend.emb.view["mode"] == "nominal" and backend.emb.seed == 4
    assert session.handle({"op": "grip", "value": "close"})["ok"]
    out = session.handle({"op": "go", "z": 0.45})
    assert out["episode"]["over"] and out["episode"]["reason"] == "success"
    outcome = session.result()["outcome"]
    assert outcome["success"] and outcome["grasp"] and outcome["lift"] and outcome["partial_score"] == 1.0


# --------------------------------------------------------------------------- the owner thread


class _ThreadCheckedFake(FakeBackend):
    """Records which threads touched the robot (Isaac Sim must only be touched from the main thread)."""

    def __init__(self) -> None:
        super().__init__()
        self.threads: set[int] = set()

    def _mark(self) -> None:
        self.threads.add(threading.get_ident())

    def reset(self, seed):  # noqa: ANN001, ANN201
        self._mark()
        return super().reset(seed)

    def state(self):  # noqa: ANN201
        self._mark()
        return super().state()

    def step(self, targets):  # noqa: ANN001, ANN201
        self._mark()
        return super().step(targets)

    def images(self):  # noqa: ANN201
        self._mark()
        return super().images()

    def outcome(self):  # noqa: ANN201
        self._mark()
        return super().outcome()


def test_every_robot_call_runs_on_the_owner_thread_whichever_thread_asks(tmp_path):
    import urllib.request

    from mrrobo.robotd.owner import OwnerThread

    owner = OwnerThread()  # this test's thread plays the main thread of `robotd serve`
    backend = _ThreadCheckedFake()
    session = Session(backend, seed=3, owner=owner, log_path=tmp_path / "log.jsonl")
    srv = RobotServer(session, "127.0.0.1", 0, admin_token="secret")
    srv.start_episode()  # queued until the owner serves
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    url = f"http://127.0.0.1:{srv.server_address[1]}"
    stop, seen = threading.Event(), {}

    def agent() -> None:
        try:
            robot = Robot(url)
            seen["go"] = robot.go(x=0.5, z=0.25)["ok"]
            seen["look"] = sorted(robot.look_png())
            seen["running"] = robot.result()["status"]
            req = urllib.request.Request(url + "/admin/reset", data=json.dumps({"seed": 4}).encode(), method="POST",
                                         headers={"Authorization": "Bearer secret", "Content-Type": "application/json"})
            with urllib.request.urlopen(req, timeout=60) as resp:
                seen["reset"] = json.loads(resp.read())
            robot.done()
            seen["ended"] = robot.result()["status"]
        except Exception as exc:  # surfaced by the asserts below
            seen["error"] = repr(exc)
        finally:
            stop.set()

    threading.Thread(target=agent, daemon=True).start()
    owner.serve(stop)
    srv.shutdown()
    srv.server_close()
    owner.close()
    assert "error" not in seen, seen["error"]
    assert seen == {"go": True, "look": ["overhead", "side"], "running": "running",
                    "reset": {"ok": True, "error": None, "seed": 4}, "ended": "ended"}
    assert backend.threads == {threading.get_ident()}


def test_owner_thread_runs_its_own_calls_directly_and_fails_queued_calls_on_close():
    from concurrent.futures import ThreadPoolExecutor

    from mrrobo.robotd.owner import OwnerClosed, OwnerThread

    owner = OwnerThread()
    assert owner.call(lambda a, b: a + b, 2, 3) == 5  # on the owner: no queue, no deadlock
    queued = owner.submit(lambda: "never")
    with ThreadPoolExecutor(1) as pool:
        with pytest.raises(RuntimeError, match="thread that created it"):
            pool.submit(owner.serve, threading.Event()).result()
    owner.close()
    with pytest.raises(OwnerClosed):
        queued.result(timeout=1)
    with pytest.raises(OwnerClosed):
        owner.submit(lambda: 1).result(timeout=1)


def test_serve_runs_the_robot_on_the_main_thread_and_stops_cleanly_on_sigterm(tmp_path):
    import signal
    import socket
    import time

    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    ready, log = tmp_path / "ready.json", tmp_path / "episode.jsonl"
    proc = subprocess.Popen([sys.executable, "-m", "mrrobo.robotd", "serve", "--backend", "fake", "--host", "127.0.0.1",
                             "--port", str(port), "--ready-file", str(ready), "--log", str(log)],
                            cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    try:
        deadline = time.time() + 60
        while not ready.exists():
            assert proc.poll() is None and time.time() < deadline, proc.stdout.read() if proc.poll() is not None else "timeout"
            time.sleep(0.1)
        robot = Robot(f"http://127.0.0.1:{port}")
        assert robot.go(z=0.2)["ok"]
        proc.send_signal(signal.SIGTERM)
        assert proc.wait(timeout=20) == 0
    finally:
        proc.kill()
    events = [json.loads(line) for line in log.read_text().splitlines()]
    assert events[0]["event"] == "start" and events[-1] == {**events[-1], "event": "end", "reason": "server_stopped"}
