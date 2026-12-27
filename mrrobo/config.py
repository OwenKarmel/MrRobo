"""Run configuration: one committed YAML file per run pins everything needed to reproduce it."""

from __future__ import annotations

import dataclasses
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

import yaml

PolicyBackend = Literal["local", "tinker"]
RewardMode = Literal["partial", "closer", "binary", "success_tiebreak"]
"""``partial`` is reward v1 (v0 before the strict grasp check), ``closer`` is reward v2 (README, Training)."""
LossKind = Literal["importance_sampling", "cispo"]
KeepRule = Literal["reward_spread", "success_spread"]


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
    prompt_lookup_tokens: int = 0
    """Number of n-gram draft tokens for exact rejection sampling by the policy. Zero disables it."""
    prompt_lookup_backend: Literal["ngram", "ngram_gpu", "table", "table_local"] = "ngram"
    """Search the active prompt or a table of continuations from earlier policy outputs."""
    prompt_lookup_table: str | None = None
    """Local JSONL file from benchmarks/build_draft_table.py for the table backend."""
    max_num_batched_tokens: int | None = None
    """Optional vLLM prefill and decode token budget per scheduler iteration."""
    kv_offload_gib: int = 0
    """Host storage for evicted vLLM prefix blocks in GiB. Zero keeps the cache on the GPU."""
    kv_prefix_tokens: int | None = None
    """Match partial prefix blocks with vLLM's simple CPU connector at this token interval."""
    image_profile_px: int | None = None
    """Fixed square camera size for the vLLM startup profile. Actual images must match."""
    image_encoder_graphs: bool = False
    """Capture vision encoder CUDA graphs for the fixed-size 256-pixel DROID sampler."""
    max_images: int = 40
    """vLLM's per-prompt image limit; with the full image history (``agent.image_horizon: null``) it
    must cover every observation's images over the task's whole tool-call budget."""

    def __post_init__(self):
        if self.image_profile_px is not None and (
            type(self.image_profile_px) is not int or self.image_profile_px < 1
        ):
            raise ValueError("sampling.image_profile_px must be a positive integer")
        if type(self.image_encoder_graphs) is not bool or (self.image_encoder_graphs and self.image_profile_px != 256):
            raise ValueError("sampling.image_encoder_graphs must be boolean and requires image_profile_px=256")
        if type(self.kv_offload_gib) is not int or self.kv_offload_gib < 0:
            raise ValueError("sampling.kv_offload_gib must be a nonnegative integer")
        if self.kv_prefix_tokens is not None and (
            type(self.kv_prefix_tokens) is not int or self.kv_prefix_tokens < 1 or not self.kv_offload_gib
        ):
            raise ValueError("sampling.kv_prefix_tokens requires a positive interval and kv_offload_gib > 0")
        if type(self.prompt_lookup_tokens) is not int or self.prompt_lookup_tokens < 0:
            raise ValueError("sampling.prompt_lookup_tokens must be a nonnegative integer")
        if self.prompt_lookup_backend not in ("ngram", "ngram_gpu", "table", "table_local"):
            raise ValueError("sampling.prompt_lookup_backend must be ngram, ngram_gpu, table or table_local")
        table = self.prompt_lookup_backend in ("table", "table_local")
        if self.prompt_lookup_tokens and table and not self.prompt_lookup_table:
            raise ValueError("sampling.prompt_lookup_table is required for table drafts")
        if self.max_num_batched_tokens is not None and (
            type(self.max_num_batched_tokens) is not int or self.max_num_batched_tokens < 1
        ):
            raise ValueError("sampling.max_num_batched_tokens must be a positive integer")


@dataclass(frozen=True)
class AgentConfig:
    """Parameters forwarded to the unmodified inspect-robots agent policy."""

    max_tool_calls: int = 15
    image_horizon: int | None = None
    """None keeps the full image history, so every turn's prompt prefixes the next."""
    max_speed_frac: float = 0.3
    camera_px: int = 256
    budget_scale: float = 1.0
    """Scales every task's tool-call budget (at most 45 calls) and step budget."""
    call_budget: int | None = None
    """Tool calls every task gets, in place of its own (scaled) budget."""
    min_env_steps: int | None = None
    """Raise every task's step budget to at least this, so the calls are the limit that binds."""
    view: str | None = None
    """Scene camera per episode: ``random`` (training views), ``held_out`` (azimuths never trained on),
    ``mixed`` (a quarter nominal, the rest random), ``nominal``; None never touches the camera."""


@dataclass(frozen=True)
class RewardConfig:
    mode: RewardMode = "partial"
    malformed_penalty: float = 0.05
    tiebreak_weight: float = 0.1
    """``success_tiebreak``: 1 on success, else this times the partial (nearby/grasp/lift/transport) credit."""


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
    torch_delta_scan: bool = False
    """Qwen3.5 training only. Use FP32 chunk math with linear-memory autograd for the scan."""
    fused_delta_inputs: bool = False
    """Prepare the normalized inputs of torch_delta_scan with Triton on Qwen3.5-4B CUDA BF16 episodes."""
    fused_delta_carry: bool = False
    """Keep the FP32 Qwen3.5-4B state in registers across chunks during the Ada forward and reverse scans."""
    max_logprob_gap: float | None = None
    """Optional on-policy check before GRPO updates. Bound the absolute log ratio for every sampled token."""
    inplace_lora: bool = False
    """Add a unit-scale FP32 LoRA branch directly to a fresh BF16 projection during GRPO."""
    fused_lora_output: bool = False
    fused_lora_input: bool = False
    """Fuse the FP32 rank-32 output projection with the BF16 residual write on NVIDIA GPUs."""
    fused_qwen_layers: bool = False
    """Fuse frozen Qwen3.5-4B norms and causal convolution in single-episode BF16 LoRA training."""
    offload_activations: bool = False
    """Store the long checkpointed hidden states in pinned host memory during GRPO."""
    offload_after_tokens: int = 0
    """Keep activation checkpoints on the GPU for episodes up to this full sequence length."""
    drop_zero_variance_groups: bool = True
    importance_ratio_clip: float | None = None
    """None = plain token-level importance sampling (Tinker's ``importance_sampling`` loss)."""
    loss: LossKind = "importance_sampling"
    """``cispo``: the clipped importance weight (``cispo_max_ratio``) is a constant multiplier on
    every token's log-probability gradient, averaged over the step's tokens."""
    cispo_max_ratio: float = 2.0
    keep: KeepRule = "reward_spread"
    """Which groups train: any reward spread (``drop_zero_variance_groups``), or only groups whose
    tries differ in success, so a malformed-call penalty or partial credit alone never makes a group
    count."""
    schedule: str | None = None
    """A fixed row file (``mrrobo droid plan``): every step's (task, seed) groups, then spares. None
    samples groups from the curriculum."""
    min_kept_groups: int = 0
    """With a schedule: if fewer groups than this are kept, run spare rows once to top up."""
    prestart_spares: bool = False
    """With a schedule and ``min_kept_groups``: queue the next ``min_kept_groups`` spare groups
    behind the planned ones, so idle workers run them while the slowest planned episodes finish.
    Once the planned groups are in, the same top-up rule applies (the first ``min_kept_groups - kept``
    spares are used, in order); unneeded spares still queued are cancelled, and ones already running
    are discarded. Only which wall-clock round the spares run in changes."""
    stop_after_hours: float | None = None
    """Stop after the step during which this much wall-clock time has passed (adapter saved)."""
    start_step: int = 0
    """Resume a stopped run: the first step index to run (steps ``start_step .. steps - 1``). Point
    ``model.init_adapter`` at the stopped run's ``adapters/step<start_step:03d>`` and give the new run
    its own ``name`` for a fresh AdamW. A matching optimizer/<adapter name>.pt in the same run is
    restored automatically. Schedule rows, episode tags and adapter names follow the step index."""
    start_spares_used: int = 0
    """Resume with a schedule: spare rows the stopped run already used (its last ``spares_used``)."""

    def __post_init__(self):
        if self.fused_delta_inputs and not self.torch_delta_scan:
            raise ValueError("train.fused_delta_inputs requires train.torch_delta_scan")
        if self.fused_delta_carry and not self.torch_delta_scan:
            raise ValueError("train.fused_delta_carry requires train.torch_delta_scan")
        if self.fused_lora_output and not self.inplace_lora:
            raise ValueError("train.fused_lora_output requires train.inplace_lora")
        if self.fused_lora_input and not self.inplace_lora:
            raise ValueError("train.fused_lora_input requires train.inplace_lora")
        if type(self.offload_after_tokens) is not int or self.offload_after_tokens < 0:
            raise ValueError("train.offload_after_tokens must be a nonnegative integer")
        if self.offload_after_tokens and not self.offload_activations:
            raise ValueError("train.offload_after_tokens requires train.offload_activations")
        if self.max_logprob_gap is not None and (
            type(self.max_logprob_gap) not in (int, float)
            or not math.isfinite(self.max_logprob_gap)
            or self.max_logprob_gap <= 0
        ):
            raise ValueError("train.max_logprob_gap must be a finite positive number")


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
class DemosConfig:
    """Teacher demonstrations (``mrrobo droid demos``): the scripted oracle driving the agent."""

    seeds_per_task: int = 20
    seed_start: int = 0
    """Seeds ``seed_start .. seed_start + seeds_per_task - 1`` of every train task."""
    # The teacher's options (mrrobo.train.teacher.TeacherOptions); the defaults reproduce the
    # original demonstrations.
    grounded_notes: bool = False
    """Approach notes give the target's pixel in the scene camera image and the resulting x, y."""
    note_first: bool = False
    """``note`` before ``targets``/``seconds`` in every call's arguments."""
    approach_error: tuple[float, float] = (0.0, 0.0)
    """Range (m) of the deliberate horizontal miss of the first approach over an object, which a
    wrist-camera correction then fixes; (0, 0) for none."""
    correct_place: bool = False
    """Also miss and correct the approach over the destination."""
    settle_s: float = 1.0
    """Pause after a deliberate miss, so the arm reaches it before the wrist image is read."""
    reserve_calls_per_goal: int = 10
    """A miss is injected only if this many calls stay free for every other unfinished goal."""
    relative_notes: bool = False
    """Look, move, look again: approach notes say where the target is from the gripper and how far to
    move, every approach is followed by a settling pause, and misses stay out of the loss."""
    look_only: bool = False
    """One-call episodes from a random hand pose around the grasp: only the first move is recorded."""

    def teacher_options(self) -> dict[str, Any]:
        """The non-default teacher options, as job parameters."""
        defaults = DemosConfig()
        keys = ("grounded_notes", "note_first", "approach_error", "correct_place", "settle_s", "reserve_calls_per_goal",
                "relative_notes", "look_only")
        out = {k: getattr(self, k) for k in keys if getattr(self, k) != getattr(defaults, k)}
        if "approach_error" in out:
            out["approach_error"] = list(out["approach_error"])
        return out


@dataclass(frozen=True)
class SFTConfig:
    """Supervised warm start on the successful demonstrations (``mrrobo droid sft``)."""

    epochs: int = 2
    learning_rate: float = 1e-4
    batch_episodes: int = 8
    holdout_frac: float = 0.1
    """Share of demonstration episodes held out for the validation loss."""
    manifests: tuple[str, ...] = ()
    """Demonstration manifests to train on; empty: the run's own ``demos/manifest.jsonl``."""
    init_adapter: str | None = None
    """Continue from this adapter (more passes) instead of a fresh LoRA. The same seed and manifests
    give the same validation split. Its ``optimizer.pt``, when there is one beside it, is loaded too."""


@dataclass(frozen=True)
class PlanConfig:
    """The fixed GRPO schedule (``mrrobo droid rates`` then ``mrrobo droid plan``)."""

    rate_seeds_per_task: int = 8
    rate_seed_offset: int = 10_000
    """Per-task success is measured on these held-out seeds (the dev range)."""
    weight_floor: float = 0.03
    """Weight of a task with measured success 0 or 1 (others: p * (1 - p))."""
    seed_start: int = 100
    """GRPO seeds start here (above the demonstration seeds)."""
    spare_frac: float = 0.25
    """Extra rows after the last step, for top-ups, as a share of all planned rows."""


@dataclass(frozen=True)
class WorkersConfig:
    """Simulator workers per GPU during the rollout phase (provisional; measure in week 1)."""

    per_gpu: dict[int, int] = field(default_factory=lambda: {0: 3, 1: 2})
    learner_gpu: int = 1
    """GPU that hosts vLLM during rollouts and the trainer between them."""
    worker_python: str | None = None
    """Simulator workers' Python; None: ``mrrobo.paths.arena_python()``, Arena's venv under the root."""
    worker_image_digest: str | None = None
    episode_timeout_s: float = 900.0
    gradient_gpu: int | None = None
    """Optional second GPU. Release its simulators during GRPO updates and sum LoRA gradients."""
    rollout_lanes: int = 1
    """Maximum same-seed DROID attempts per Isaac process. One preserves the scalar worker."""
    rollout_backend: Literal["stock", "graphs", "batched"] = "stock"
    """GPU PhysX path for grouped workers. Native options require a matching accelerator build."""
    longest_first: bool = False
    """Queue multi-object DROID jobs first, preserving the plan, group IDs and optimizer order."""
    sim_mps: bool = False
    """Use private NVIDIA MPS controllers for the policy's Isaac workers only."""
    compact_pairs: bool = False
    """Size the PhysX aggregate pair buffers for the eight-clone DROID task set."""

    def __post_init__(self):
        if self.gradient_gpu is not None and (
            type(self.gradient_gpu) is not int or self.gradient_gpu < 0 or self.gradient_gpu == self.learner_gpu
        ):
            raise ValueError("workers.gradient_gpu must be a GPU index different from learner_gpu")
        if type(self.rollout_lanes) is not int or self.rollout_lanes < 1:
            raise ValueError("workers.rollout_lanes must be a positive integer")
        if self.rollout_backend not in ("stock", "graphs", "batched"):
            raise ValueError("workers.rollout_backend must be stock, graphs or batched")
        if self.rollout_backend != "stock" and self.rollout_lanes == 1:
            raise ValueError("Native rollout backends require workers.rollout_lanes > 1")
        if type(self.sim_mps) is not bool:
            raise ValueError("workers.sim_mps must be a boolean")
        if type(self.compact_pairs) is not bool or (self.compact_pairs and self.rollout_lanes != 8):
            raise ValueError("workers.compact_pairs is a boolean for eight-lane DROID rollouts")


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
    demos: DemosConfig = field(default_factory=DemosConfig)
    sft: SFTConfig = field(default_factory=SFTConfig)
    plan: PlanConfig = field(default_factory=PlanConfig)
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
    "demos": DemosConfig,
    "sft": SFTConfig,
    "plan": PlanConfig,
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
