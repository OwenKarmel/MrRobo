import asyncio
import json
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from mrrobo.harbor import console, harness, models
from mrrobo.harbor.agentic_tasks import generate


@pytest.mark.parametrize(
    "name,client",
    [
        ("astra", "codex"),
        ("openai/gpt-5", "codex"),
        ("anthropic/claude-opus", "claude"),
        ("claude-sonnet", "claude"),
        ("gemini/gemini-pro", "gemini"),
    ],
)
def test_route(name, client):
    assert harness.CLIENTS[harness.resolve(["-m", name], None).provider] == client


def test_harness_toggle(tmp_path, monkeypatch):
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path))
    task = tmp_path / "physical/lift-tube"
    generate(task, "rig-real", "lift-tube")
    screen = Mock()
    screen.getmaxyx.return_value = (24, 100)
    for attr in ("raw", "set_escdelay", "has_colors"):
        monkeypatch.setattr(console.curses, attr, lambda *a: False)
    assert harness.preference() == harness.NATIVE
    for choice in [harness.TERMINUS, harness.NATIVE]:
        args = ["-a", harness.preference(), "-m", "astra"]
        keys = iter(["H", "quit"])
        monkeypatch.setattr(console, "keypress", lambda _, keys=keys: next(keys))
        console.run(screen, task, args, args.copy())
        assert harness.selected(args) == harness.preference() == choice
    text = str(screen.addnstr.call_args_list)
    assert "Codex" in text and "terminus-2" in text


def test_no_fallback(monkeypatch):
    monkeypatch.setattr(harness.shutil, "which", lambda _: None)
    with pytest.raises(ValueError, match="Install claude"):
        harness.prepare(["-m", "claude-sonnet"], None)
    with pytest.raises(ValueError, match="No native"):
        harness.prepare([], models.Profile("test", "openrouter", "anthropic/claude"))


@pytest.mark.parametrize("mode", ["rig-real", "rig-sim"])
def test_native_bridge(tmp_path, monkeypatch, mode):
    pytest.importorskip("harbor")
    from harbor.models.task.task import Task

    from mrrobo.harbor import native_agent

    task = tmp_path / "trial"
    generate(task, mode)
    instruction = Task(task).instruction
    agent = native_agent.NativeAgent(tmp_path)
    monkeypatch.setenv(
        "MRROBO_NATIVE_PROFILE",
        json.dumps({"name": "demo", "provider": "chatgpt", "model": "astra"}),
    )
    commands = []

    async def execute(command, **kwargs):
        commands.append(command)
        output = (
            "guide"
            if command.startswith("cat")
            else "iVBORw0KGgo="
            if "base64" in command
            else "guest"
        )
        return SimpleNamespace(stdout=output, stderr="", return_code=0)

    async def launch(profile, root, server, prompt, log):
        if mode == "rig-real":
            assert prompt == (task / "instruction.md").read_text()
            assert prompt == (tmp_path / "prompt-v1.1.txt").read_text()
            assert harness.GUIDE not in prompt
        else:
            assert "guide" in prompt and instruction in prompt
        proc = await asyncio.create_subprocess_exec(
            server["command"],
            *server["args"],
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
        )

        async def send(method, params, ident=None):
            msg = {"jsonrpc": "2.0", "method": method, "params": params}
            if ident:
                msg["id"] = ident
            proc.stdin.write(json.dumps(msg).encode() + b"\n")
            if ident:
                return json.loads(await asyncio.wait_for(proc.stdout.readline(), 10))[
                    "result"
                ]

        try:
            await send(
                "initialize",
                {
                    "protocolVersion": "2025-06-18",
                    "clientInfo": {"name": "test", "version": "1"},
                    "capabilities": {},
                },
                1,
            )
            await send("notifications/initialized", {})
            result = await send(
                "tools/call", {"name": "shell", "arguments": {"command": "pwd"}}, 2
            )
            assert "guest" in result["content"][0]["text"]
            image = await send(
                "tools/call",
                {"name": "view_image", "arguments": {"path": "pic.png"}},
                3,
            )
            assert image["content"][0]["type"] == "image"
            return "done"
        finally:
            proc.stdin.close()
            await proc.wait()

    monkeypatch.setattr(native_agent, "launch", launch)

    async def run():
        env = SimpleNamespace(exec=execute, environment_dir=task / "environment")
        await agent.setup(env)
        await agent.run(instruction, env, None)

    asyncio.run(run())
    if mode == "rig-real":
        assert commands[0] == "pwd" and not any("AGENTS.md" in cmd for cmd in commands)
    else:
        assert commands[:2] == ["cat /workspace/AGENTS.md", "pwd"]
    assert "done" in (tmp_path / "trajectory-native.json").read_text()


def test_physical_stop_ends_waiting_host_client(tmp_path, monkeypatch):
    pytest.importorskip("harbor")
    from mrrobo.harbor import native_agent

    task = tmp_path / "trial"
    generate(task, "rig-real")
    agent = native_agent.NativeAgent(tmp_path)
    agent.physical = True
    agent.profile = Mock()
    monkeypatch.setenv("RIG_COLLECT_DIR", str(tmp_path))
    stopped = Mock()

    async def blocked(*args):
        try:
            (tmp_path / "agent-ended").touch()
            await asyncio.Event().wait()
        finally:
            stopped()

    monkeypatch.setattr(native_agent, "launch", blocked)
    instruction = (task / "instruction.md").read_text()
    asyncio.run(asyncio.wait_for(agent.run(instruction, None, None), 2))
    stopped.assert_called_once()
    assert "ended agent control" in (tmp_path / "native.log").read_text()
