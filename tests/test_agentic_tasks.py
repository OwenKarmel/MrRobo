"""Harbor tasks for agent harnesses (mrrobo.harbor.agentic_tasks)."""

from __future__ import annotations

import json
import tomllib
from pathlib import Path

import pytest
import yaml

from mrrobo.harbor.agentic_tasks import droid_task, fake_task, real_task

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "harbor/droid/banana_in_bowl"


def _config(task: Path):
    harbor = pytest.importorskip("harbor.models.task.config")
    return harbor.TaskConfig.model_validate(tomllib.loads((task / "task.toml").read_text()))


def test_droid_task_keeps_the_agent_away_from_the_simulator(tmp_path):
    task = droid_task(SRC, tmp_path / "banana_in_bowl", "localhost/mrrobo-worker:robotd")
    cfg = _config(task)
    assert cfg.environment.gpus == 0 and [m.command for m in cfg.environment.mcp_servers] == ["robot-mcp"]
    env = task / "environment"
    agent_files = {p.name for p in env.iterdir() if p.is_file()}
    assert agent_files == {"Dockerfile", "docker-compose.yaml", "robot_client.py", "robot_mcp.py"}
    assert "COPY robot_client.py robot_mcp.py" in (env / "Dockerfile").read_text()
    assert "scene.json" not in (env / "Dockerfile").read_text() and not (task / "solution").exists()
    assert "FROM localhost/mrrobo-worker:robotd" in (env / "robot" / "Dockerfile").read_text()
    assert (env / "robot" / "scene.json").read_bytes() == (SRC / "environment" / "scene.json").read_bytes()
    compose = yaml.safe_load((env / "docker-compose.yaml").read_text())
    robot = compose["services"]["robot"]
    assert compose["services"]["main"]["environment"]["MRROBO_ROBOT_URL"] == "http://robot:7311"
    assert robot["devices"] == ["nvidia.com/gpu=${MRROBO_GPU:?set MRROBO_GPU to the index of the GPU to run on}"]
    assert robot["environment"]["MRROBO_MAX_STEPS"] == "${MRROBO_MAX_STEPS:-2700}"  # 180 s at 15 Hz
    assert "--backend arena" in (env / "robot" / "serve.sh").read_text()
    instruction = (task / "instruction.md").read_text()
    assert instruction.startswith("Pick up the banana and place it in the bowl") and "180 s of motion" in instruction
    assert "import robot_client" not in (task / "tests" / "test.sh").read_text()  # the verifier talks HTTP itself


def test_fake_and_real_tasks(tmp_path):
    fake = fake_task(tmp_path / "touch", arms="bimanual", orientation="rpy")
    _config(fake)
    command = yaml.safe_load((fake / "environment" / "docker-compose.yaml").read_text())["services"]["robot"]["command"]
    assert "--fake-arms bimanual --fake-orientation rpy" in command[-1] and "$$MRROBO_SEED" in command[-1]
    assert (fake / "environment" / "robot" / "src" / "mrrobo" / "robotd" / "session.py").exists()
    assert (fake / "solution" / "solve.sh").stat().st_mode & 0o111
    real = real_task(tmp_path / "fold", "Fold the towel", "http://rig:7311")
    assert _config(real).verifier.timeout_sec == 900.0
    compose = yaml.safe_load((real / "environment" / "docker-compose.yaml").read_text())
    assert list(compose["services"]) == ["main"] and compose["services"]["main"]["network_mode"] == "host"
    assert (real / "instruction.md").read_text().startswith("Fold the towel")


@pytest.mark.parametrize("name", ["robot_client.py", "robot_mcp.py"])
def test_committed_tasks_carry_the_current_client(name):
    """Regenerate harbor/*-agentic after changing mrrobo/robotd/client.py or mcp.py."""
    source = (ROOT / "mrrobo/robotd" / {"robot_client.py": "client.py", "robot_mcp.py": "mcp.py"}[name]).read_bytes()
    copies = sorted(ROOT.glob(f"harbor/*-agentic/*/environment/{name}"))
    assert copies, "no committed agentic tasks"
    stale = [str(p.relative_to(ROOT)) for p in copies if p.read_bytes() != source]
    assert not stale, stale


def test_committed_droid_tasks_match_their_scenes():
    for task in sorted((ROOT / "harbor/droid-agentic").iterdir()):
        scene = json.loads((task / "environment/robot/scene.json").read_text())
        assert scene == json.loads((ROOT / "harbor/droid" / task.name / "environment/scene.json").read_text())


def test_committed_fake_tasks_carry_the_current_server():
    """Regenerate harbor/fake-agentic after changing mrrobo/robotd."""
    source = {p.relative_to(ROOT / "mrrobo/robotd"): p.read_bytes() for p in (ROOT / "mrrobo/robotd").rglob("*.py")}
    for task in sorted((ROOT / "harbor/fake-agentic").iterdir()):
        copy_root = task / "environment/robot/src/mrrobo/robotd"
        copy = {p.relative_to(copy_root): p.read_bytes() for p in copy_root.rglob("*.py")}
        assert copy == source, f"{task.name}: stale copy of mrrobo/robotd"


def test_host_network_variant_publishes_the_robot_on_loopback_only(tmp_path):
    for task in (droid_task(SRC, tmp_path / "droid", host_network=True), fake_task(tmp_path / "fake", host_network=True)):
        compose = yaml.safe_load((task / "environment" / "docker-compose.yaml").read_text())
        main, robot = compose["services"]["main"], compose["services"]["robot"]
        assert main["network_mode"] == "host"
        assert main["environment"]["MRROBO_ROBOT_URL"] == "http://127.0.0.1:${MRROBO_ROBOT_PORT:-7311}"
        assert robot["ports"] == ["127.0.0.1:${MRROBO_ROBOT_PORT:-7311}:7311"]
