"""Custom Harbor agent: runs ``inspect-robots run`` with the agent policy inside the task container.

The model endpoint is the mrrobo policy proxy (``mrrobo proxy``), so a Harbor run renders and
parses tool calls exactly as training does. Use with::

    harbor run -p build/tasks -a mrrobo.harbor.agent:MrroboAgent \
        --ae MRROBO_BASE_URL=http://host.docker.internal:8400/v1

Harbor needs Python >= 3.12, the same as Isaac Sim 6.2's runtime, so this module can live in
the same environment as the worker; it imports harbor only when Harbor loads it.
"""

from __future__ import annotations

import os
import shlex
from typing import Any

from harbor.agents.base import BaseAgent
from harbor.environments.base import BaseEnvironment
from harbor.models.agent.context import AgentContext

INSPECT_LOG_DIR = "/logs/agent/inspect"


class MrroboAgent(BaseAgent):
    @staticmethod
    def name() -> str:
        return "mrrobo"

    def version(self) -> str:
        from importlib.metadata import version

        return version("mrrobo")

    async def setup(self, environment: BaseEnvironment) -> None:
        result = await environment.exec(
            "python -c \"import json; print(json.load(open('/task/environment/scene.json')).get('backend', 'legacy'))\""
        )
        self.native_droid = (result.stdout or "").strip() == "arena_droid"
        if self.native_droid:
            return
        result = await environment.exec("inspect-robots list embodiments")
        assert "mrrobo_franka" in (result.stdout or ""), "the task image does not have the mrrobo plugin installed"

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
        # The instruction is already the scene's; the task directory carries everything else.
        base_url = self._setting("MRROBO_BASE_URL", "http://host.docker.internal:8400/v1")
        seed = self._setting("MRROBO_SEED", "")
        params: dict[str, Any] = {
            "model": self.model_name or "mrrobo",
            "base_url": base_url,
            "api_key_env": "MRROBO_EPISODE_KEY",
            "max_llm_calls": self._setting("MRROBO_MAX_TOOL_CALLS", "15"),
            "temperature": self._setting("MRROBO_TEMPERATURE", "1.0"),
            "image_horizon": "none",
            "depth": "off",
        }
        p_args = " ".join(f"-P {k}={shlex.quote(str(v))}" for k, v in params.items())
        seed_expr = shlex.quote(seed) if seed else "$(python -c \"import json;print(json.load(open('/task/environment/scene.json'))['seed_range'][0])\")"
        command = (
            f"mkdir -p {INSPECT_LOG_DIR} && SEED={seed_expr} && "
            f"MRROBO_EPISODE_KEY=harbor/$(hostname)-$SEED "
            f"inspect-robots run --task mrrobo -T task_dir=/task -T seeds=$SEED --policy agent {p_args} "
            f"--embodiment mrrobo_franka -E scene=/task --seed $SEED --log-dir {INSPECT_LOG_DIR}"
        )
        result = await environment.exec(command, timeout_sec=None)
        context.metadata = {**(context.metadata or {}), "inspect_exit_code": result.return_code}
