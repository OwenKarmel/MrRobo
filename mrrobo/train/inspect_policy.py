"""The model sees public observations and only Inspect Robots' four built-in tools."""

from __future__ import annotations

from dataclasses import replace
from typing import Any

from inspect_robots import ActionChunk, EmbodimentInfo, Observation, Termination
from inspect_robots.policy_adapter import ToolAdapter
from inspect_robots.tools import ToolLibrary
from inspect_robots_agent import LLMAgentPolicy

TOOLS = frozenset({"move_to", "sleep", "done", "give_up"})
KEY_ENV = "MRROBO_EPISODE_KEY"


def public_observation(obs: Observation, cameras: tuple[str, ...]) -> Observation:
    """Detach the camera mapping from the simulator and discard all private fields."""
    return Observation(
        images={name: obs.images[name] for name in cameras},
        state={"eef_state": obs.state["eef_state"]},
        instruction=obs.instruction,
        extra={"env_step": obs.extra["env_step"]},
    )


class ModelPolicy(LLMAgentPolicy):
    """Keep Inspect's conversation, validation and motion interpolation inside the worker."""

    accepts_operator_messages = False

    def __init__(self, **kwargs: Any) -> None:
        if not kwargs.get("base_url"):
            raise ValueError("mrrobo_agent requires an explicit chat base_url")
        # Avoid implicit provider credentials and extra sources of model context.
        if not kwargs.get("api_key_env"):
            kwargs["api_key_env"] = KEY_ENV
        for key, required in {
            "wire": "chat",
            "images": "always",
            "depth": "off",
            "prior_learnings": None,
            "eval_notes": None,
            "pre_check": None,
        }.items():
            if key in kwargs and kwargs[key] != required:
                raise ValueError(f"mrrobo_agent requires {key}={required!r}")
            kwargs[key] = required
        super().__init__(**kwargs)
        self._public_cameras: tuple[str, ...] | None = None

    def bind(self, embodiment_info: EmbodimentInfo) -> None:
        self._public_cameras = None
        if (embodiment_info.is_simulated, embodiment_info.name) not in {
            (True, "mrrobo_franka"),
            (True, "mrrobo_rebot"),
            (False, "mrrobo_rebot_real"),
        }:
            raise ValueError("expected a simulated MrRobo embodiment or the physical ReBot")
        super().bind(embodiment_info)
        if self._adapter is None or frozenset(self._adapter.tools.names) != TOOLS:
            raise ValueError("unexpected Inspect Robots tools")
        self.info = replace(self.info, name="mrrobo_agent")
        self._public_cameras = tuple(c.name for c in embodiment_info.observation_space.cameras)

    def bind_tools(self, tools: ToolLibrary) -> None:
        if tools:
            raise ValueError("mrrobo_agent does not accept contributed tools")

    def act(self, observation: Observation) -> ActionChunk:
        if self._public_cameras is None:
            raise RuntimeError("bind a MrRobo embodiment before calling act")
        self._budget_stop = False
        chunk = super().act(public_observation(observation, self._public_cameras))
        if chunk.terminal is not None and not self._budget_stop:
            # Keep model-authored text in the transcript only. The scorer
            # reserves termination_detail for Inspect's automatic budget stop.
            return replace(chunk, terminal=Termination(chunk.terminal.kind))
        return chunk

    def _forced_give_up(
        self, adapter: ToolAdapter, observation: Observation, why: str
    ) -> ActionChunk:
        self._budget_stop = why == "LLM call budget exhausted"
        return super()._forced_give_up(adapter, observation, why)


def agent_policy(**kwargs: Any) -> ModelPolicy:
    """Inspect Robots policy entry point for `--policy mrrobo_agent`."""
    return ModelPolicy(**kwargs)
