"""Custom Harbor agent: runs one LLM-agent episode inside the task container.

The episode goes through the training worker's code path (:mod:`mrrobo.harbor.episode`) and the
model endpoint is the mrrobo policy proxy (``mrrobo proxy``), so a Harbor run renders, parses and
scores tool calls exactly as training does. Use with::

    harbor run -p build/tasks -a mrrobo.harbor.agent:MrroboAgent \
        --ae MRROBO_BASE_URL=http://host.docker.internal:8400/v1 --ae MRROBO_IMAGE_HORIZON=6

Agent settings (``--ae``): MRROBO_SEED (default: the scene's first seed), MRROBO_TEMPERATURE (1.0),
MRROBO_IMAGE_HORIZON (none), MRROBO_MAX_SPEED_FRAC (0.3), MRROBO_LLM_TIMEOUT_S (600) and
MRROBO_RUN_NAME (prefix of the proxy episode key). The tool-call budget is the scene's unless
MRROBO_CALL_BUDGET is set; MRROBO_MIN_ENV_STEPS raises the step limit to go with it, and MRROBO_VIEW
picks the scene camera (nominal, random, mixed or held_out; default nominal). Give a trained model the
values from its run config's ``agent`` section (``call_budget``, ``min_env_steps``, ``view``).

Harbor needs Python >= 3.12, the same as Isaac Sim 6.2's runtime, so this module can live in
the same environment as the worker; it imports harbor only when Harbor loads it.
"""

from __future__ import annotations

import json
import os
import shlex
import uuid
from typing import Any

from harbor.agents.base import BaseAgent
from harbor.environments.base import BaseEnvironment
from harbor.models.agent.context import AgentContext

EPISODE_DIR = "/logs/agent/mrrobo"
"""``result.json`` (status and outcome, read by the verifier) and the inspect log under ``inspect/``."""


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
        # The instruction is already the scene's; the task directory carries everything else. The
        # episode runs through the training worker's own code path (mrrobo.harbor.episode), so the
        # agent settings below are the ones the proxy hands a worker (RunConfig.agent/sampling).
        base_url = self._setting("MRROBO_BASE_URL", "http://host.docker.internal:8400/v1")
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
        key = f"harbor/{self._setting('MRROBO_RUN_NAME', 'run')}/{environment.environment_name}-{uuid.uuid4().hex[:8]}"
        seed_expr = shlex.quote(seed) if seed else "$(python -c \"import json;print(json.load(open('/task/environment/scene.json'))['seed_range'][0])\")"
        # Arena's image runs Python through isaaclab.sh -p, which activates Isaac Sim's environment
        # (its bashrc aliases python to it, but Harbor's exec shell is non-interactive).
        command = (
            f"SEED={seed_expr} && PY=$(command -v isaaclab.sh >/dev/null && echo 'isaaclab.sh -p' || echo python) && "
            f"$PY -m mrrobo.harbor.episode --task-dir /task --seed $SEED "
            f"--base-url {shlex.quote(base_url)} --episode-key {shlex.quote(key)}-s$SEED "
            f"--agent {shlex.quote(json.dumps(agent))} --out {EPISODE_DIR}"
        )
        result = await environment.exec(command, timeout_sec=None)
        context.metadata = {**(context.metadata or {}), "episode_exit_code": result.return_code, "episode_key": key}
