"""Native provider clients on the host, with a per-trial MCP bridge into Harbor."""

import asyncio
import json
import os
import shlex
import signal
import sys
import tempfile
from contextlib import suppress
from pathlib import Path

from harbor.agents.base import BaseAgent

from . import account_models, backends, harness, models, physical_prompt
from .trace import record_turn


def command(p, root, server):
    client = harness.CLIENTS[p.provider]
    env = account_models.account_env(p.provider)
    if p.provider in models.KEYS:
        env[models.KEYS[p.provider]] = p.key()
    cmd = [client]
    if client == "codex":
        cmd.extend(
            [
                "exec",
                "--ephemeral",
                "--ignore-user-config",
                "--ignore-rules",
                "--skip-git-repo-check",
                "--sandbox",
                "read-only",
                "--web-search",
                "disabled",
                "--no-subagents",
                "--no-read-memories",
            ]
        )
        for feature in (
            "shell_tool",
            "unified_exec",
            "apps",
            "plugins",
            "hooks",
            "computer_use",
            "in_app_browser",
            "image_generation",
            "view_image",
            "goals",
        ):
            cmd.extend(["--disable", feature])
        for k, v in dict(
            server,
            required=True,
            tool_timeout_sec=120,
            default_tools_approval_mode="approve",
        ).items():
            cmd.extend(["-c", f"mcp_servers.rig.{k}={json.dumps(v)}"])
        if p.provider == "openai":
            env["CODEX_HOME"] = str(root)
            env["CODEX_API_KEY"] = env.pop("OPENAI_API_KEY")
        if p.effort:
            cmd.extend(["--effort", p.effort])
        if p.speed:
            cmd.extend(["--service-tier", p.speed])
    elif client == "claude":
        env["HOME"] = str(root)
        cmd.extend(
            [
                "-p",
                "--strict-mcp-config",
                "--mcp-config",
                json.dumps({"mcpServers": {"rig": server}}),
                "--tools",
                "",
                "--allowedTools",
                "mcp__rig__shell",
                "mcp__rig__view_image",
                "--disable-slash-commands",
                "--no-session-persistence",
                "--setting-sources",
                "",
            ]
        )
    elif client == "gemini":
        env["HOME"] = str(root)
        folder = root / ".gemini"
        folder.mkdir()
        (folder / "settings.json").write_text(
            json.dumps(
                {
                    "mcpServers": {"rig": dict(server, trust=True)},
                    "tools": {"core": ["mcp_rig_shell", "mcp_rig_view_image"]},
                }
            )
        )
        # Gemini CLI reads a piped prompt in non-interactive mode.
    else:
        raise ValueError("Expected a stdio client")
    if p.model:
        cmd.extend(["--model", p.model])
    return cmd, env


def google(p, server, prompt):
    with account_models.google_session([dict(server, name="rig", env=[])]) as (
        rpc,
        sid,
        choices,
    ):
        if p.model:
            if choices.get(p.model):
                rpc(
                    "session/set_config_option",
                    sessionId=sid,
                    configId=choices[p.model],
                    value=p.model,
                )
            else:
                rpc("session/set_model", sessionId=sid, modelId=p.model)
        return rpc(
            "session/prompt", sessionId=sid, prompt=[{"type": "text", "text": prompt}]
        )


async def launch(p, root, server, prompt, log):
    if p.provider == "google":
        clients = account_models.Clients()
        token = account_models.current_clients.set(clients)
        try:
            return await asyncio.to_thread(google, p, server, prompt)
        finally:
            clients.close()
            account_models.current_clients.reset(token)
    cmd, env = command(p, root, server)
    with log.open("wb") as err:
        proc = await asyncio.create_subprocess_exec(
            *cmd,
            env=env,
            cwd=root,
            start_new_session=True,
            stdout=asyncio.subprocess.PIPE,
            stderr=err,
            stdin=asyncio.subprocess.PIPE,
        )
        try:
            stdout, _ = await proc.communicate(prompt.encode())
        finally:
            with suppress(ProcessLookupError):
                os.killpg(proc.pid, signal.SIGKILL)
            await proc.wait()
        if proc.returncode:
            raise RuntimeError(f"{cmd[0]} exited with {proc.returncode}. See {log}")
        return stdout.decode(errors="replace")


async def run_until_stopped(client, marker):
    """End the host client on rigd lockout so Harbor can collect the grade."""
    task = asyncio.create_task(client)
    try:
        while not task.done():
            if marker.is_file():
                return None
            await asyncio.wait({task}, timeout=0.1)
        return task.result()
    finally:
        if not task.done():
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)


class NativeAgent(BaseAgent):
    @staticmethod
    def name():
        return "mrrobo-native"

    def version(self):
        return "1"

    async def setup(self, environment):
        self.profile = models.Profile(**json.loads(os.environ["MRROBO_NATIVE_PROFILE"]))
        self.profile.validate()
        self.physical = (
            backends.mode_of(environment.environment_dir.parent) == "rig-real"
        )

    async def run(self, instruction, environment, context):
        steps = []
        lock = asyncio.Lock()
        active = set()

        def record(message, calls=()):
            reply = {
                "choices": [{"message": {"content": message, "tool_calls": calls}}]
            }
            record_turn(
                self.logs_dir / "trajectory-native.json",
                steps,
                json.dumps(reply).encode(),
            )

        async def execute(reader):
            try:
                kind, value = json.loads(await reader.readline())
                if kind not in ("shell", "image") or not isinstance(value, str):
                    raise ValueError("Invalid tool call")
                async with lock:
                    cmd = (
                        value
                        if kind == "shell"
                        else "head -c 5242881 -- "
                        + shlex.quote(value)
                        + " | base64 -w0"
                    )
                    record(
                        "", [{"function": {"name": kind, "arguments": value[:8000]}}]
                    )
                    result = await environment.exec(
                        command=cmd, cwd="/workspace", timeout_sec=100
                    )
                    if kind == "shell":
                        output = f"exit {result.return_code}\n{result.stdout or ''}\n{result.stderr or ''}"[
                            :64000
                        ]
                        record(output[:4000])
                    else:
                        output = (result.stdout or "").strip()
                        if (
                            not output
                            or len(output) > 6990508
                            or not output.startswith(("iVBOR", "/9j/"))
                        ):
                            raise ValueError("Expected a PNG or JPEG up to 5 MiB")
                response = {"output": output}
            except (OSError, ValueError, TypeError, RuntimeError) as e:
                response = {"error": str(e)[:500]}
            return response

        async def handle(reader, writer):
            task = asyncio.current_task()
            active.add(task)
            try:
                response = await execute(reader)
                writer.write(json.dumps(response).encode() + b"\n")
                await writer.drain()
            finally:
                active.discard(task)
                writer.close()

        if self.physical:
            physical_prompt.task_text(instruction)
            prompt = instruction
            (self.logs_dir / f"prompt-v{physical_prompt.VERSION}.txt").write_text(
                prompt, encoding="utf-8"
            )
        else:
            guide = await environment.exec(
                command="cat /workspace/AGENTS.md", timeout_sec=10
            )
            if guide.return_code or not guide.stdout:
                raise ValueError("Missing robot instructions")
            prompt = harness.GUIDE + guide.stdout + "\n\nTask:\n" + instruction
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            socket = root / "rig.sock"
            server = {
                "command": sys.executable,
                "args": [
                    str(Path(__file__).with_name("rig_tools.py").resolve()),
                    str(socket),
                ],
            }
            async with await asyncio.start_unix_server(handle, socket, limit=256000):
                try:
                    client = launch(
                        self.profile, root, server, prompt, self.logs_dir / "native.log"
                    )
                    if self.physical and (directory := os.getenv("RIG_COLLECT_DIR")):
                        reply = await run_until_stopped(client, Path(directory) / "agent-ended")
                        if reply is None:
                            with (self.logs_dir / "native.log").open("a") as log:
                                log.write("\nRigd ended agent control before client completion.\n")
                            return
                    else:
                        reply = await client
                    record(reply)
                    if not any(step.get("tool_calls") for step in steps):
                        raise RuntimeError(
                            "Native client ended without using the rig tools"
                        )
                finally:
                    for task in active:
                        task.cancel()
                    await asyncio.gather(*active, return_exceptions=True)
