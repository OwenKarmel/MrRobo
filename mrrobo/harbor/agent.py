"""Trusted Harbor adapter for a network-isolated Inspect Robots worker.

Only this adapter contacts the operator-selected policy proxy. No proxy address,
episode key or launch settings are accepted from the agent container.

    harbor run -p harbor/droid -a mrrobo.harbor.agent:MrroboAgent \
        --ae MRROBO_BASE_URL=http://127.0.0.1:8400/v1

Agent settings (``--ae``): MRROBO_SEED (default: the scene's first seed), MRROBO_TEMPERATURE (1.0),
MRROBO_IMAGE_HORIZON (none), MRROBO_MAX_SPEED_FRAC (0.3), MRROBO_LLM_TIMEOUT_S (600) and
MRROBO_RUN_NAME (prefix of the proxy episode key). The tool-call budget is the scene's unless
MRROBO_CALL_BUDGET is set; MRROBO_MIN_ENV_STEPS raises the step limit to go with it, and MRROBO_VIEW
selects the Franka camera mode (nominal, random, mixed or held_out). ReBot has fixed cameras.
Keep the full image history with MrRobo's stateful proxy. Give a trained model the
values from its run config's ``agent`` section (``call_budget``, ``min_env_steps``, ``view``).

Harbor needs Python >= 3.12, the same as Isaac Sim 6.2's runtime, so this module can live in
the same environment as the worker; it imports harbor only when Harbor loads it.
"""

from __future__ import annotations

import asyncio
import base64
import json
import os
import shlex
import uuid
from pathlib import Path
from typing import Any

import httpx
from harbor.agents.base import BaseAgent
from harbor.environments.base import BaseEnvironment
from harbor.environments.docker.docker import _sanitize_docker_compose_project_name
from harbor.models.agent.context import AgentContext

from mrrobo.harbor.inspect_channel import FRAME, MAX_REPLY, chat_post, episode_key
from mrrobo.harbor.isolation import validate
from mrrobo.harbor.trace import record_turn as _record_turn


async def _completion(client: httpx.AsyncClient, base_url: str, key: str, request: dict) -> bytes:
    """Keep the same destination, headers and body through bounded retries."""
    params = chat_post(base_url.rstrip("/"), key, request)
    for attempt in range(3):
        try:
            response = await client.post(**params)
            response.raise_for_status()
        except httpx.HTTPStatusError as error:
            status = error.response.status_code
            if attempt == 2 or (status != 429 and status < 500):
                raise
        except httpx.TransportError:
            if attempt == 2:
                raise
        else:
            return json.dumps(response.json(), separators=(",", ":"), allow_nan=False, ensure_ascii=False).encode()
        await asyncio.sleep(2 ** attempt)
    raise RuntimeError("unreachable retry state")


class MrroboAgent(BaseAgent):
    @staticmethod
    def name() -> str:
        return "mrrobo"

    def version(self) -> str:
        from importlib.metadata import version

        return version("mrrobo")

    async def setup(self, environment: BaseEnvironment) -> None:
        # The OpenPI runner is a distinct trusted benchmark, with no Inspect service.
        scene = environment.environment_dir / "scene.json"
        self.native_droid = scene.is_file() and json.loads(scene.read_text()).get("backend") == "arena_droid"
        if not self.native_droid:
            if validate(scene.parents[1]) != "inspect-robots":
                raise ValueError("expected a generated Inspect Robots task")
            if (environment.auto_mounting or environment.extra_docker_compose_paths
                    or environment._host_mounts or environment._effective_gpus):
                raise ValueError("Inspect agent must have no host mounts, overlays or GPUs")
            result = await environment.service_exec(
                'test -S /policy/agent.sock && test "$MRROBO_ORACLE" = 0', service="inspect"
            )
            if result.return_code:
                raise RuntimeError("expected an isolated Inspect Robots service in model mode")

    def _setting(self, key: str, default: str) -> str:
        return self._get_env(key) or os.environ.get(key) or default

    async def run(self, instruction: str, environment: BaseEnvironment, context: AgentContext) -> None:
        if self.native_droid:
            settings = {
                "seed": self._setting("MRROBO_SEED", "42"),
                "host": self._setting("MRROBO_OPENPI_HOST", "host.docker.internal"),
                "port": self._setting("MRROBO_OPENPI_PORT", "8000"),
            }
            flags = " ".join(f"--{key} {shlex.quote(value)}" for key, value in settings.items())
            result = await environment.exec(
                f"mrrobo droid-rollout /task {flags} --out /logs/agent/droid",
                timeout_sec=None,
            )
            context.metadata = {**(context.metadata or {}), "arena_exit_code": result.return_code}
            return
        base_url = self._setting("MRROBO_BASE_URL", "http://127.0.0.1:8400/v1")
        seed = self._setting("MRROBO_SEED", "")
        horizon = self._setting("MRROBO_IMAGE_HORIZON", "none")
        agent: dict[str, Any] = {
            "temperature": float(self._setting("MRROBO_TEMPERATURE", "1.0")),
            "image_horizon": None if horizon.lower() == "none" else int(horizon),
            "max_speed_frac": float(self._setting("MRROBO_MAX_SPEED_FRAC", "0.3")),
            "timeout_s": float(self._setting("MRROBO_LLM_TIMEOUT_S", "600")),
        }
        for name in ("call_budget", "min_env_steps"):
            value = self._setting(f"MRROBO_{name.upper()}", "")
            if value:
                agent[name] = int(value)
        view = self._setting("MRROBO_VIEW", "")
        if view:
            agent["view"] = view
        # One proxy episode per trial: the key must be unique across concurrent trials.
        label = f"{self._setting('MRROBO_RUN_NAME', 'run')}/{environment.environment_name}-{uuid.uuid4().hex}"
        project = _sanitize_docker_compose_project_name(environment.session_id)
        if not project or "/" in project:
            raise ValueError("unexpected Compose project name")
        key = episode_key(label, project)
        settings = {"agent": agent, "seed": seed}
        reply = b"null"
        trace = os.getenv("MRROBO_CONSOLE_TRACE")
        steps = []
        async with httpx.AsyncClient(timeout=agent["timeout_s"], trust_env=False) as client:
            while True:
                if len(reply) >= MAX_REPLY:
                    raise ValueError("model response too large")
                env = {"MRROBO_REPLY": base64.b64encode(reply).decode("ascii")}
                if settings is not None:
                    env["MRROBO_SETTINGS"] = json.dumps(settings)
                    settings = None
                result = await environment.service_exec(
                    "python -m mrrobo.harbor.inspect_channel turn", service="inspect", env=env,
                )
                if result.return_code:
                    raise RuntimeError("Inspect Robots turn failed")
                # Compose can mix warnings into stdout. JSON may contain
                # Unicode line separators, so split only at ASCII LF.
                lines = (result.stdout or "").split("\n")
                frames = [line[len(FRAME):] for line in lines if line.startswith(FRAME)]
                if len(frames) != 1:
                    raise RuntimeError("expected one Inspect worker response")
                request = json.loads(frames[0])
                if request is None:
                    break
                reply = await _completion(client, base_url, key, request)
                if trace:
                    _record_turn(Path(trace), steps, reply)
        context.metadata = {**(context.metadata or {}), "episode_exit_code": 0, "episode_key": key}
