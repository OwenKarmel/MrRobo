import asyncio
import base64
import io
import json
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import Mock

import httpx
import pytest
from PIL import Image

from mrrobo.harbor import account_models, model_bridge, model_ui, models


@pytest.fixture(autouse=True)
def private_config(monkeypatch, tmp_path):
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path))
    monkeypatch.setenv("LITELLM_LOCAL_MODEL_COST_MAP", "True")


def screen():
    value = Mock()
    value.getmaxyx.return_value = (30, 120)
    return value


def pick(keys, active=None):
    iterator = iter(keys)
    return model_ui.pick(screen(), lambda _: next(iterator), active, True)


def test_profiles_select_and_restore():
    p = pick(["j", "enter"])
    assert p.provider == "google"
    assert models.load()[1] == p
    assert models.config_file().stat().st_mode & 0o777 == 0o600
    assert pick(["0"], p) is None
    assert models.load()[1] is None


def test_key_is_masked_and_not_saved_to_profile(monkeypatch):
    vault = {}

    def secret(action, ref, value=""):
        if action == "save":
            vault[ref] = value
        elif action == "read":
            return vault[ref]
        else:
            del vault[ref]

    monkeypatch.setattr(models, "secret", secret)
    scr = screen()
    keys = iter(
        [
            "a",
            *"anthropic",
            "enter",
            *"some-model",
            "enter",
            "paste",
            *"private-token",
            "pasted",
            19,
        ]
    )
    p = model_ui.pick(scr, lambda _: next(keys), None, False)
    assert "private-token" not in models.config_file().read_text()
    assert "private-token" not in str(scr.addnstr.call_args_list)
    assert p.key() == "private-token"
    assert pick(["d", "y"], p) is None
    assert not vault


def test_browse_select_model(monkeypatch):
    monkeypatch.setattr(models.Profile, "catalog", lambda s, k: ["alpha", "beta"])
    assert pick(["e", 2, *"bet", "enter", 19]).model == "beta"


@pytest.mark.parametrize(
    "target",
    [
        "http://example.org",
        "https://name:password@example.org",
        "https://example.org/?key=secret",
    ],
)
def test_bad_base_url(target):
    with pytest.raises(ValueError):
        models.Profile("test", "custom", "model", target).validate()


@pytest.mark.parametrize(
    "mode", ["inspect-real", "inspect-robots", "rig-sim", "rig-real"]
)
def test_trial_bridge_is_private(mode, monkeypatch):
    key = "private-key"
    monkeypatch.setenv("OPENAI_API_KEY", key)
    p = models.Profile("test", "openai", "selected")

    def post(url, **kwargs):
        assert url == "https://api.openai.com/v1/chat/completions"
        assert kwargs["headers"]["Authorization"] == "Bearer " + key
        assert kwargs["json"] == {
            "model": "selected",
            "messages": [{"role": "user", "content": "hi"}],
        }
        return httpx.Response(
            200,
            json={
                "choices": [{"message": {"role": "assistant", "content": "hello"}}],
                "internal": key,
            },
            request=httpx.Request("POST", url),
        )

    bridge = model_bridge.Bridge(p, pytest.fail)
    try:
        env = {"OPENAI_API_KEY": key}
        args = bridge.configure(mode, env, [])
        assert key not in str((args, env))
        assert (
            env["MRROBO_BASE_URL" if mode.startswith("inspect") else "OPENAI_BASE_URL"]
            == bridge.url
        )
        with httpx.Client(trust_env=False) as client:
            monkeypatch.setattr(httpx, "post", post)
            assert (
                client.post(
                    bridge.url.replace(bridge.route, "") + "/chat/completions"
                ).status_code
                == 404
            )
            response = client.post(
                bridge.url + "/chat/completions",
                json={
                    "model": "ignored",
                    "api_base": "https://invalid",
                    "messages": [{"role": "user", "content": "hi"}],
                },
            )
            assert response.status_code == 200 and key not in response.text
            assert response.json()["choices"][0]["message"]["content"] == "hello"
    finally:
        bridge.close()


def test_harbor_terminus_local_transport(tmp_path, monkeypatch):
    from harbor.agents.terminus_2.terminus_2 import Terminus2

    p = models.Profile("test", "custom", "test", "http://localhost:8000/v1")
    bridge = model_bridge.Bridge(p, pytest.fail)
    try:
        env = {}
        args = bridge.configure("rig-sim", env, [])
        for name, value in env.items():
            monkeypatch.setenv(name, value)
        monkeypatch.delenv("OPENAI_API_BASE", raising=False)
        a = Terminus2(logs_dir=tmp_path, model_name=args[-1])
        assert a._llm._api_base == bridge.url
        monkeypatch.setattr(
            model_bridge,
            "completion",
            lambda *a: {
                "id": "chatcmpl-123",
                "object": "chat.completion",
                "model": "mrrobo",
                "created": 1787000000,
                "choices": [
                    {
                        "message": {"role": "assistant", "content": "hello"},
                        "index": 0,
                        "finish_reason": "stop",
                    }
                ],
            },
        )
        assert asyncio.run(a._llm.call("test")).content == "hello"
    finally:
        bridge.close()


def test_google_login_is_isolated_and_no_fallback(monkeypatch, tmp_path):
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("GEMINI_API_KEY", "secret")
    monkeypatch.setenv("RIG_ADMIN_TOKEN", "secret")
    env = account_models.account_env("google")
    assert "secret" not in str(env)
    assert Path(env["HOME"]).is_relative_to(tmp_path)
    assert (
        json.loads(
            (Path(env["HOME"]) / ".gemini/antigravity-cli/settings.json").read_text()
        )["toolPermission"]
        == "strict"
    )
    monkeypatch.setattr(models.shutil, "which", lambda _: None)
    with pytest.raises(ValueError, match="Install agy"):
        models.Profile("test", "google", "").key()


@pytest.mark.parametrize("provider", ["chatgpt", "google"])
def test_account_image_and_tools(provider, monkeypatch):
    monkeypatch.setattr(models.Profile, "key", lambda _: "")

    def answer(images):
        if not images:
            return "OK"
        image = Image.open(io.BytesIO(base64.b64decode(images[0]["data"])))
        name = {
            (255, 0, 0): "red",
            (0, 128, 0): "green",
            (0, 0, 255): "blue",
            (255, 255, 0): "yellow",
        }[image.getpixel((0, 0))]
        return json.dumps({"name": "report", "arguments": {"color": name}})

    @contextmanager
    def session():
        def rpc(method, **kwargs):
            if method == "session/set_config_option":
                assert kwargs["value"] == "test"
                return {}
            return answer(kwargs["prompt"][1:])

        yield rpc, "id", {"test": "model"}

    monkeypatch.setattr(account_models, "google_session", session)
    monkeypatch.setattr(account_models, "codex", lambda m, t, i, f: answer(i))
    assert "passed" in model_bridge.probe(models.Profile("test", provider, "test"))


def test_codex_runs_without_shell_or_provider_keys(monkeypatch):
    monkeypatch.setenv("RIG_ADMIN_TOKEN", "secret")
    monkeypatch.setenv("OPENAI_API_KEY", "secret")

    def run(cmd, **kwargs):
        assert "secret" not in str(kwargs["env"])
        assert (
            "read-only" in cmd and "shell_tool" in cmd and "--ignore-user-config" in cmd
        )
        assert "private" not in str(cmd)
        (kwargs["cwd"] / "reply").write_text("ok")
        return Mock(returncode=0)

    monkeypatch.setattr(account_models.subprocess, "run", run)
    assert (
        account_models.codex(
            models.Profile("ChatGPT", "chatgpt", ""), "private", [], []
        )
        == "ok"
    )


def test_inspect_account_episode(tmp_path, monkeypatch):
    import inspect_robots as ir

    from mrrobo.harbor.physical_tasks import initialize, inspect_scene
    from mrrobo.rebot.physical import (
        STATE,
        ConsoleTransport,
        OperatorGrade,
        PhysicalReBot,
    )
    from mrrobo.rigd.geometry import Layout
    from mrrobo.train.worker import make_agent

    calls = []

    @contextmanager
    def session():
        def rpc(method, **kwargs):
            assert method == "session/prompt"
            calls.append(kwargs["prompt"])
            return json.dumps({"content": "Finished", "name": "done", "arguments": {}})

        yield rpc, "test", {}

    monkeypatch.setattr(account_models, "google_session", session)
    monkeypatch.setattr(models.shutil, "which", lambda exe: exe)
    spec = inspect_scene(initialize(tmp_path / "physical"))
    (tmp_path / "frames").mkdir()
    for name in ("top", "left", "right"):
        Image.new("RGB", (1280, 720), "red").save(tmp_path / "frames" / f"{name}.jpg")
    channel = Mock()
    channel.recv.return_value = STATE.pack(*(Layout().rest * 2))
    robot = PhysicalReBot(spec, Layout(), channel, tmp_path)
    p = models.Profile("Gemini", "google", "")
    bridge = model_bridge.Bridge(p, pytest.fail)
    try:
        agent = make_agent(
            bridge.url.removesuffix("/v1"),
            "test",
            {},
            transport=ConsoleTransport("test", tmp_path),
        )
        scene = ir.Scene(id="test", instruction=spec.instruction)
        ir.eval(
            ir.Task("test", [scene], scorer=OperatorGrade(), max_steps=3),
            agent,
            robot,
            log_dir=str(tmp_path / "logs"),
            fail_on_error=True,
        )
        assert len(calls) == 1
        assert sum(item["type"] == "image" for item in calls[0]) == 3
        assert spec.instruction in calls[0][0]["text"]
        assert "Finished" in (tmp_path / "operator.json").read_text()
    finally:
        bridge.close()


def test_inspect_simulation_account(monkeypatch):
    from mrrobo.harbor.agent import _completion

    monkeypatch.setattr(models.Profile, "key", lambda _: "")
    monkeypatch.setattr(
        account_models,
        "codex",
        lambda *args: '{"content":"ok","name":"done","arguments":"{}"}',
    )
    bridge = model_bridge.Bridge(models.Profile("ChatGPT", "chatgpt", ""), pytest.fail)

    async def ask():
        async with httpx.AsyncClient(trust_env=False) as client:
            return await _completion(
                client,
                bridge.url,
                "episode",
                {
                    "messages": [{"role": "user", "content": "hello"}],
                    "tools": [{"type": "function", "function": {"name": "done"}}],
                },
            )

    try:
        reply = json.loads(asyncio.run(ask()))
        assert (
            reply["choices"][0]["message"]["tool_calls"][0]["function"]["name"]
            == "done"
        )
    finally:
        bridge.close()


@pytest.fixture
def codex_models(monkeypatch, tmp_path):
    monkeypatch.setenv("CODEX_HOME", str(tmp_path))
    cache = tmp_path / "models_cache.json"
    cache.write_text(
        json.dumps(
            {
                "models": [
                    {
                        "slug": "first",
                        "supported_reasoning_levels": [
                            {"effort": "low"},
                            {"effort": "medium"},
                        ],
                        "additional_speed_tiers": ["fast", "ultrafast"],
                    },
                    {
                        "slug": "second",
                        "supported_reasoning_levels": [{"effort": "low"}],
                        "service_tiers": [{"id": "priority"}],
                    },
                    {"slug": "hidden", "visibility": "hide"},
                ]
            }
        )
    )
    return cache


def test_chatgpt_settings_follow_model(codex_models):
    right = model_ui.curses.KEY_RIGHT
    p = pick(["e", right, "enter", right, right, "enter", right, right, 19])
    assert (p.model, p.effort, p.speed) == ("first", "medium", "ultrafast")
    assert models.load()[1] == p
    assert "ultrafast" in p.label
    assert p.catalog("") == ["first", "second"]
    changed = pick(["e", right, "enter", "enter", right, right, 19], p)
    assert (changed.model, changed.effort, changed.speed) == ("second", "", "")
    assert pick(["e", right, "esc", "esc"], changed) == changed
    assert models.load()[1] == changed


def test_missing_catalog_keeps_profile_editable(codex_models):
    p = models.Profile("Work", "chatgpt", "first", speed="ultrafast")
    models.store({p.name: p}, p)
    codex_models.unlink()
    assert models.load()[1] == p
    with pytest.raises(ValueError, match="unavailable"):
        p.key()
    assert pick(["e", 19], p).speed == ""


@pytest.mark.parametrize("with_tools", [True, False])
def test_codex_settings_reach_account_turn(codex_models, monkeypatch, with_tools):
    p = models.Profile("Work", "chatgpt", "first", effort="medium", speed="ultrafast")

    def run(cmd, **kwargs):
        for flag, value in (
            ("--model", "first"),
            ("--effort", "medium"),
            ("--service-tier", "ultrafast"),
        ):
            assert cmd[cmd.index(flag) + 1] == value
        (kwargs["cwd"] / "reply").write_text(
            '{"name":"done","arguments":"{}"}' if with_tools else "ok"
        )
        return Mock(returncode=0)

    monkeypatch.setattr(account_models.subprocess, "run", run)
    tools = [{"type": "function", "function": {"name": "done"}}] if with_tools else []
    result = model_bridge.completion(
        p, "", {"messages": [{"role": "user", "content": "test"}], "tools": tools}
    )
    assert result["choices"][0]["finish_reason"] == (
        "tool_calls" if with_tools else "stop"
    )
