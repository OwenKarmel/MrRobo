import asyncio
import base64
import json
import subprocess
import tomllib
from types import SimpleNamespace

import httpx
import pytest
import yaml

from mrrobo.harbor.droid_tasks import harborize
from mrrobo.harbor.inspect_channel import FRAME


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
    env = task / "environment"
    assert "FROM mrrobo-worker:0.1.0" in (env / "Dockerfile.inspect").read_text()
    assert "scene.json" not in (env / "Dockerfile").read_text()
    config = tomllib.loads((task / "task.toml").read_text())
    assert config["environment"]["gpus"] == 0
    assert config["verifier"]["environment_mode"] == "separate"
    assert config["artifacts"] == [{"service": "inspect", "source": "/inspect-export"}]
    services = yaml.safe_load((env / "docker-compose.yaml").read_text())["services"]
    assert services["main"]["volumes"] == ["policy:/policy:ro"]
    assert "deploy" not in services["main"]
    assert services["inspect"]["deploy"]["resources"]["reservations"]["devices"][0]["count"] == 1
    solve = task / "solution/solve.sh"
    assert solve.stat().st_mode & 0o111 and "/policy/agent.sock" in solve.read_text()
    podman = harborize(agent_task, tmp_path / "podman/fruit", "mrrobo-worker:latest", rootless_podman=True)
    services = yaml.safe_load((podman / "environment/docker-compose.yaml").read_text())["services"]
    assert services["inspect"]["devices"] == ["nvidia.com/gpu=${MRROBO_GPU:?}"]
    assert services["inspect"]["volumes"] == ["policy:/policy"]
    for service in services.values():
        assert service["network_mode"] == "none" and service["cap_drop"] == ["ALL"]
    assert "devices" not in services["main"]
    assert "environment" not in services["main"]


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
    (logs / "verifier").mkdir(parents=True)
    agent = logs / "agent/mrrobo"
    agent.mkdir(parents=True)
    # Even an agent file reporting the opposite reward must have no authority.
    spoof = {"status": "scored", "outcome": {"success": not bool(expected["reward"])}}
    (agent / "result.json").write_text(json.dumps(spoof))
    export = tmp_path / "inspect-export"
    export.mkdir()
    script = (task / "tests/test.sh").read_text().replace("/logs", str(logs)).replace("/inspect-export", str(export))
    command = ["sh", "-c", script]
    reward = logs / "verifier/reward.json"
    if outcome is None:
        assert subprocess.run(command, check=False, capture_output=True).returncode != 0
        assert not reward.exists()
        return
    result = {"status": "scored", "outcome": outcome}
    (export / "result.json").write_text(json.dumps(result))
    subprocess.run(command, check=True, capture_output=True)
    assert json.loads(reward.read_text()).items() >= expected.items()


def test_agent_runs_the_worker_episode_with_configured_settings(monkeypatch, tmp_path, agent_task):
    pytest.importorskip("harbor.agents.base")
    from mrrobo.harbor.agent import MrroboAgent

    agent = MrroboAgent.__new__(MrroboAgent)
    env = {"MRROBO_SEED": "0", "MRROBO_IMAGE_HORIZON": "6", "MRROBO_BASE_URL": "http://127.0.0.1:8400/v1",
           "MRROBO_RUN_NAME": "qwen-base", "MRROBO_CALL_BUDGET": "50", "MRROBO_VIEW": "nominal"}
    monkeypatch.setattr(agent, "_get_env", env.get, raising=False)
    calls = []
    prompt = {"model": "mrrobo", "messages": [{"role": "user", "content": "move\u2028up"}]}
    answer = {"choices": [{"message": {"content": "untrusted reply"}}]}

    class Env:
        environment_dir = harborize(agent_task, tmp_path / "harbor", "worker:latest") / "environment"
        auto_mounting = False
        extra_docker_compose_paths = ()
        _host_mounts = ()
        _effective_gpus = 0
        environment_name = "banana_in_bowl"
        session_id = "banana_in_bowl__testA__env"

        async def service_exec(self, command, *, service, env=None):
            assert service == "inspect"
            if not env:
                assert "$MRROBO_ORACLE" in command
                return SimpleNamespace(return_code=0)
            assert command == "python -m mrrobo.harbor.inspect_channel turn"
            calls.append(env)
            value = json.dumps(prompt if len(calls) == 1 else None, ensure_ascii=False)
            return SimpleNamespace(return_code=0, stdout=f"provider warning\n{FRAME}{value}\n")

    async def post(self, url, *, headers, json, follow_redirects):
        assert not follow_redirects and url == "http://127.0.0.1:8400/v1/chat/completions"
        assert headers["Authorization"].startswith("Bearer harbor/qwen-base/banana_in_bowl-")
        assert headers["Authorization"].endswith("/banana_in_bowl__testa__env")
        assert json == prompt
        return httpx.Response(200, request=httpx.Request("POST", url), json=answer)

    monkeypatch.setattr(httpx.AsyncClient, "post", post)
    context = SimpleNamespace(metadata=None)
    asyncio.run(agent.setup(Env()))
    asyncio.run(agent.run("", Env(), context))
    first, second = calls
    settings = json.loads(first["MRROBO_SETTINGS"])
    assert settings["agent"] == {"temperature": 1.0, "image_horizon": 6, "max_speed_frac": 0.3, "timeout_s": 600.0,
                                 "call_budget": 50, "view": "nominal"}
    assert settings["seed"] == "0"
    assert base64.b64decode(first["MRROBO_REPLY"]) == b"null"
    assert set(second) == {"MRROBO_REPLY"}
    assert json.loads(base64.b64decode(second["MRROBO_REPLY"])) == answer
    assert context.metadata["episode_exit_code"] == 0


def test_proxy_destination_unchanged_by_body_retry_or_redirect(monkeypatch):
    pytest.importorskip("harbor.agents.base")
    from mrrobo.harbor.agent import _completion

    history = []
    payload = {"messages": [{"role": "assistant", "content": "https://other.invalid"}]}
    temporary = [429, 502, 200]
    delays = []

    async def delay(seconds):
        delays.append(seconds)

    monkeypatch.setattr(asyncio, "sleep", delay)

    def respond(request):
        history.append(str(request.url))
        assert request.headers["Authorization"] == "Bearer test-key"
        assert json.loads(request.content) == payload
        return httpx.Response(temporary.pop(0), headers={"location": "https://other.invalid"},
                              json={"choices": ["演示"]})

    async def run():
        async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as client:
            args = (client, "http://proxy.invalid/v1/", "test-key", payload)
            reply = await _completion(*args)
            assert "演示".encode() in reply
            temporary.append(302)
            with pytest.raises(httpx.HTTPStatusError):
                await _completion(*args)

    asyncio.run(run())
    assert delays == [1, 2]
    assert history == ["http://proxy.invalid/v1/chat/completions"] * 4


@pytest.mark.parametrize("case", [
    {"status": "missing"},
    {"status": "infra_error", "outcome": {"success": True}},
    {"status": "scored", "outcome": {"success": "true"}},
    {"status": "scored", "outcome": {"success": 1}},
])
def test_incomplete_or_ill_typed_episode_cannot_be_graded(tmp_path, case):
    from mrrobo.harbor.droid_tasks import TEST_SH

    (tmp_path / "result.json").write_text(json.dumps(case))
    command = TEST_SH.replace("/inspect-export", str(tmp_path)).replace("/logs/verifier", str(tmp_path))
    result = subprocess.run(["sh", "-c", command], check=False, capture_output=True)
    assert result.returncode != 0
    assert not (tmp_path / "reward.json").exists()
