import asyncio
import json
import shlex
import subprocess
from types import SimpleNamespace

import pytest

from mrrobo.harbor.droid_tasks import harborize


@pytest.fixture
def agent_task(tmp_path):
    from mrrobo.tasks.droid import CATALOG, generate_agent

    root = tmp_path / "arena"
    (root / CATALOG).mkdir(parents=True)
    (root / CATALOG / "robolab_defaults.yml").write_text(
        "embodiment:\n  id: droid\n  registry_name: droid_abs_joint_pos\n")
    (root / CATALOG / "fruit.yaml").write_text(
        "external_yaml: [robolab_defaults.yml]\n"
        "task:\n  composition: parallel\n  description: put the apple in the bowl\n  subtasks:\n"
        "  - kind: PickAndPlaceTask\n    params: {pick_up_object: apple, destination_location: bowl, episode_length_s: 30.0}\n")
    [task] = generate_agent(root, tmp_path / "agent")
    return task


def test_harborize_writes_a_harbor_task(agent_task, tmp_path):
    task = harborize(agent_task, tmp_path / "harbor" / "fruit", "mrrobo-worker:0.1.0")
    assert (task / "environment" / "scene.json").read_bytes() == (agent_task / "environment" / "scene.json").read_bytes()
    assert "FROM mrrobo-worker:0.1.0" in (task / "environment" / "Dockerfile").read_text()
    assert "gpus = 1" in (task / "task.toml").read_text()
    assert not (task / "environment" / "docker-compose.yaml").exists()
    solve = task / "solution" / "solve.sh"
    assert solve.stat().st_mode & 0o111 and "-m mrrobo.harbor.oracle_episode" in solve.read_text()
    podman = harborize(agent_task, tmp_path / "podman" / "fruit", "mrrobo-worker:latest", rootless_podman=True)
    compose = (podman / "environment" / "docker-compose.yaml").read_text()
    assert "nvidia.com/gpu=${MRROBO_GPU" in compose and "network_mode: host" in compose
    assert "/root/.cache/mrrobo/layouts" in compose  # the same object layouts as direct workers


@pytest.mark.parametrize("outcome, expected", [
    ({"success": True, "grasp": True, "lift": True, "transport": True, "llm_calls": 9, "malformed_calls": 0,
      "partial_score": 1.0}, {"reward": 1.0, "partial_score": 1.0, "grasp": 1.0}),
    ({"success": False, "grasp": True, "lift": False, "transport": False, "llm_calls": 15, "malformed_calls": 2,
      "partial_score": 0.2}, {"reward": 0.0, "partial_score": 0.2, "grasp": 1.0, "lift": 0.0, "malformed_calls": 2.0}),
    (None, {"reward": 0.0}),
])
def test_verifier_scores_the_episode_result(agent_task, tmp_path, outcome, expected):
    task = harborize(agent_task, tmp_path / "harbor" / "fruit", "mrrobo-worker:latest")
    logs = tmp_path / "logs"
    (logs / "agent" / "mrrobo").mkdir(parents=True)
    if outcome is not None:
        result = {"status": "scored", "outcome": outcome}
        (logs / "agent" / "mrrobo" / "result.json").write_text(json.dumps(result))
    script = (task / "tests" / "test.sh").read_text().replace("/logs", str(logs))
    subprocess.run(["bash", "-c", script], check=True, capture_output=True)
    rewards = json.loads((logs / "verifier" / "reward.json").read_text())
    assert rewards.items() >= expected.items()


def test_agent_runs_the_worker_episode_with_configured_settings(monkeypatch):
    pytest.importorskip("harbor")
    from mrrobo.harbor.agent import EPISODE_DIR, MrroboAgent

    agent = MrroboAgent.__new__(MrroboAgent)
    agent.native_droid = False
    env = {"MRROBO_SEED": "0", "MRROBO_IMAGE_HORIZON": "6", "MRROBO_BASE_URL": "http://127.0.0.1:8400/v1",
           "MRROBO_RUN_NAME": "qwen-base", "MRROBO_CALL_BUDGET": "50", "MRROBO_VIEW": "nominal"}
    monkeypatch.setattr(agent, "_get_env", env.get, raising=False)
    commands = []

    class Env:
        environment_name = "banana_in_bowl"

        async def exec(self, command, timeout_sec=None):
            commands.append(command)
            return SimpleNamespace(return_code=0, stdout="", stderr="")

    context = SimpleNamespace(metadata=None)
    asyncio.run(agent.run("", Env(), context))
    [command] = commands
    assert "command -v isaaclab.sh" in command  # Arena's image runs Python through isaaclab.sh -p
    argv = shlex.split(command[command.index("$PY -m "):].replace("$SEED", "0"))
    assert argv[:3] == ["$PY", "-m", "mrrobo.harbor.episode"]
    opts = dict(zip(argv[3::2], argv[4::2]))
    assert opts["--base-url"] == "http://127.0.0.1:8400/v1" and opts["--out"] == EPISODE_DIR
    assert json.loads(opts["--agent"]) == {"temperature": 1.0, "image_horizon": 6, "max_speed_frac": 0.3, "timeout_s": 600.0,
                                            "call_budget": 50, "view": "nominal"}
    assert opts["--episode-key"].startswith("harbor/qwen-base/banana_in_bowl-") and opts["--episode-key"].endswith("-s0")
    assert context.metadata["episode_exit_code"] == 0
