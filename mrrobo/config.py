"""Run configuration: one committed YAML file per run pins everything needed to reproduce it."""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

import yaml

PolicyBackend = Literal["local", "tinker"]
RewardMode = Literal["partial", "binary"]


@dataclass(frozen=True)
class ModelConfig:
    base_model: str = "Qwen/Qwen3.5-4B"
    revision: str = "851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a"
    lora_rank: int = 32
    lora_alpha: int = 32
    # Every linear layer of the language model (full-attention, linear-attention and MLP),
    # matching Tinker's LoRA; the vision tower and lm_head are excluded.
    lora_target: str = "all-linear-text"
    init_adapter: str | None = None
    """Adapter to start from (the SFT warm start, when Gate 1 fails)."""


@dataclass(frozen=True)
class SamplingConfig:
    temperature: float = 1.0
    max_output_tokens: int = 256
    enable_thinking: bool = False
    max_model_len: int = 16384
    gpu_memory_utilization: float = 0.55
    """Share of the learner GPU vLLM may claim (it must be free when the engine starts)."""
    max_num_seqs: int | None = None
    """vLLM's concurrent-sequence cap (None: vLLM's default); lower it with a small memory share."""


@dataclass(frozen=True)
class AgentConfig:
    """Parameters forwarded to the unmodified inspect-robots agent policy."""

    max_tool_calls: int = 15
    image_horizon: int | None = None
    """None keeps the full image history, so every turn's prompt prefixes the next."""
    max_speed_frac: float = 0.3
    camera_px: int = 256


@dataclass(frozen=True)
class RewardConfig:
    mode: RewardMode = "partial"
    malformed_penalty: float = 0.05


@dataclass(frozen=True)
class TrainConfig:
    learning_rate: float = 4e-5
    steps: int = 40
    groups_per_step: int = 16
    group_size: int = 8
    adam_betas: tuple[float, float] = (0.9, 0.95)
    weight_decay: float = 0.0
    max_grad_norm: float = 1.0
    micro_batch_tokens: int = 16384
    gradient_checkpointing: bool = True
    drop_zero_variance_groups: bool = True
    importance_ratio_clip: float | None = None
    """None = plain token-level importance sampling (Tinker's ``importance_sampling`` loss)."""


@dataclass(frozen=True)
class CurriculumConfig:
    levels: tuple[int, ...] = (0, 1, 2)
    promote_at_success: float = 0.6
    window_groups: int = 32
    """Success is measured over this many most recent groups of the current level."""


@dataclass(frozen=True)
class EvalConfig:
    dev_every_steps: int = 10
    dev_episodes: int = 96
    dev_seed_offset: int = 10_000
    """Dev seeds come from this held-out range of the train tasks."""
    final_seeds: tuple[int, ...] = tuple(range(20_000, 20_025))


@dataclass(frozen=True)
class WorkersConfig:
    """Simulator workers per GPU during the rollout phase (provisional; measure in week 1)."""

    per_gpu: dict[int, int] = field(default_factory=lambda: {0: 3, 1: 2})
    learner_gpu: int = 1
    """GPU that hosts vLLM during rollouts and the trainer between them."""
    worker_python: str = "/data/owen/IsaacLab-Arena/.venv/bin/python"
    worker_image_digest: str | None = None
    episode_timeout_s: float = 900.0


@dataclass(frozen=True)
class RunConfig:
    name: str
    policy_backend: PolicyBackend = "local"
    tasks_dir: str = "build/tasks"
    out_dir: str = "runs"
    seed: int = 0
    proxy_host: str = "127.0.0.1"
    proxy_port: int = 8400
    model: ModelConfig = field(default_factory=ModelConfig)
    sampling: SamplingConfig = field(default_factory=SamplingConfig)
    agent: AgentConfig = field(default_factory=AgentConfig)
    reward: RewardConfig = field(default_factory=RewardConfig)
    train: TrainConfig = field(default_factory=TrainConfig)
    curriculum: CurriculumConfig = field(default_factory=CurriculumConfig)
    eval: EvalConfig = field(default_factory=EvalConfig)
    workers: WorkersConfig = field(default_factory=WorkersConfig)
    pins: dict[str, str] = field(default_factory=dict)
    """Package versions recorded for reproducibility (checked at startup)."""

    @property
    def run_dir(self) -> Path:
        return Path(self.out_dir) / self.name

    @property
    def episodes_per_step(self) -> int:
        return self.train.groups_per_step * self.train.group_size

    def check_backend(self) -> None:
        if self.policy_backend != "local":
            raise NotImplementedError(
                f"policy_backend {self.policy_backend!r} is not implemented yet; only 'local' is"
            )


_SECTIONS = {
    "model": ModelConfig,
    "sampling": SamplingConfig,
    "agent": AgentConfig,
    "reward": RewardConfig,
    "train": TrainConfig,
    "curriculum": CurriculumConfig,
    "eval": EvalConfig,
    "workers": WorkersConfig,
}


def _build(cls: type, data: dict[str, Any]) -> Any:
    names = {f.name: f for f in dataclasses.fields(cls)}
    unknown = set(data) - set(names)
    assert not unknown, f"unknown keys for {cls.__name__}: {sorted(unknown)}"
    kwargs = {}
    for key, value in data.items():
        default = getattr(cls(), key) if key not in ("name",) else None
        if isinstance(default, tuple) and isinstance(value, list):
            value = tuple(value)
        if key == "per_gpu":
            value = {int(k): int(v) for k, v in value.items()}
        kwargs[key] = value
    return cls(**kwargs)


def load_config(path: str | Path) -> RunConfig:
    """Load a run config YAML; unknown keys are errors so typos cannot silently fall back."""
    data = yaml.safe_load(Path(path).read_text()) or {}
    top: dict[str, Any] = {}
    for key, value in data.items():
        if key in _SECTIONS:
            top[key] = _build(_SECTIONS[key], value or {})
        else:
            top[key] = value
    names = {f.name for f in dataclasses.fields(RunConfig)}
    unknown = set(top) - names
    assert not unknown, f"unknown top-level config keys: {sorted(unknown)}"
    cfg = RunConfig(**top)
    cfg.check_backend()
    return cfg


def dump_config(cfg: RunConfig) -> str:
    return yaml.safe_dump(dataclasses.asdict(cfg), sort_keys=False)
