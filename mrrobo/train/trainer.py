"""Local learner: transformers + PEFT LoRA on the learner GPU (``policy_backend: local``).

Each training episode is one sequence (prompt and sampled tokens interleaved, full image
history), read from the proxy's token log. Logits are computed only at positions that predict a
sampled token, and the vocabulary projection runs in chunks of positions (``chunked_token_logprobs``):
full-vocabulary logits over ~11.5k positions would need ~11 GB.
"""

from __future__ import annotations

import json
import logging
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from mrrobo.train.loss import cispo_loss, importance_sampling_loss, sft_loss

logger = logging.getLogger(__name__)

_EXCLUDE = re.compile(r"(visual|vision|lm_head|embed|merger)")


@dataclass(frozen=True)
class TrainEpisode:
    path: Path
    advantage: float


def sampled_tokens(episodes: list[TrainEpisode]) -> int:
    """CISPO's denominator spans the entire step, even on a second gradient worker."""
    return sum(json.loads((ep.path / "episode.json").read_text())["num_sampled"] for ep in episodes)


def load_episode(path: Path) -> dict[str, Any]:
    from PIL import Image

    data = np.load(path / "tokens.npz")
    meta = json.loads((path / "episode.json").read_text())
    images = [Image.open(path / f"image_{i:03d}.png").convert("RGB") for i in range(meta["num_images"])]
    return {
        "token_ids": data["token_ids"].astype(np.int64),
        "loss_mask": data["loss_mask"].astype(np.int64),
        "sampler_logprobs": data["sampler_logprobs"].astype(np.float32),
        "images": images,
        "meta": meta,
    }


def text_lora_targets(model: Any) -> list[str]:
    """Leaf names of every Linear in the language model (attention, linear attention, MLP)."""
    import torch

    names = set()
    for name, module in model.named_modules():
        if isinstance(module, torch.nn.Linear) and not _EXCLUDE.search(name):
            names.add(name.rsplit(".", 1)[-1])
    assert names, "no Linear modules found for LoRA"
    return sorted(names)


class LocalTrainer:
    def __init__(
        self,
        base_model: str,
        revision: str,
        *,
        lora_rank: int,
        lora_alpha: int,
        learning_rate: float,
        betas: tuple[float, float],
        weight_decay: float,
        max_grad_norm: float,
        gradient_checkpointing: bool,
        device: str = "cuda",
        init_adapter: str | None = None,
        torch_delta_scan: bool = False,
        fused_delta_inputs: bool = False,
        fused_delta_carry: bool = False,
        max_logprob_gap: float | None = None,
        inplace_lora: bool = False,
        fused_lora_output: bool = False,
        fused_lora_input: bool = False,
        fused_qwen_layers: bool = False,
        offload_activations: bool = False,
        offload_after_tokens: int = 0,
    ):
        import torch
        from peft import LoraConfig, PeftModel, get_peft_model
        from transformers import AutoModelForImageTextToText, AutoProcessor

        self.torch = torch
        self.device = device
        self.torch_delta_scan = torch_delta_scan
        self.fused_delta_inputs = fused_delta_inputs
        self.fused_delta_carry = fused_delta_carry
        self.max_logprob_gap = max_logprob_gap
        self.inplace_lora = inplace_lora
        self.fused_lora_output = fused_lora_output
        self.fused_lora_input = fused_lora_input
        self.fused_qwen_layers = fused_qwen_layers
        self.offload_activations = offload_activations
        self.offload_after_tokens = offload_after_tokens
        self.processor = AutoProcessor.from_pretrained(base_model, revision=revision)
        model = AutoModelForImageTextToText.from_pretrained(base_model, revision=revision, dtype=torch.bfloat16)
        if init_adapter:
            model = PeftModel.from_pretrained(model, init_adapter, is_trainable=True)
        else:
            targets = text_lora_targets(model)
            logger.info("LoRA targets: %s", targets)
            exclude = r".*(visual|vision|merger).*"
            model = get_peft_model(
                model,
                LoraConfig(r=lora_rank, lora_alpha=lora_alpha, target_modules=targets, exclude_modules=exclude, lora_dropout=0.0),
            )
        if gradient_checkpointing:
            model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
            model.enable_input_require_grads()
        self.model = model
        params = [p for p in model.parameters() if p.requires_grad]
        self.optimizer = torch.optim.AdamW(params, lr=learning_rate, betas=betas, weight_decay=weight_decay)
        self.max_grad_norm = max_grad_norm
        self.on_device = False

    # Offload between steps so vLLM gets the GPU back during rollouts.
    def to_device(self) -> None:
        if not self.on_device:
            self.model.to(self.device)
            _optimizer_to(self.optimizer, self.device)
            self.on_device = True

    def offload(self) -> None:
        if self.on_device:
            self.model.to("cpu")
            _optimizer_to(self.optimizer, "cpu")
            self.torch.cuda.empty_cache()
            self.on_device = False

    def _token_logprobs(self, ep: dict[str, Any]) -> tuple[Any, Any, Any]:
        """Learner log-probs, sampler log-probs and mask at every position of a sampled token."""
        torch = self.torch
        ids = torch.as_tensor(ep["token_ids"], device=self.device)[None]
        mask = ep["loss_mask"]
        targets = np.nonzero(mask[1:])[0] + 1  # positions of sampled tokens (never the first)
        keep = torch.as_tensor(targets - 1, device=self.device)  # logits at p predict token p+1
        inputs: dict[str, Any] = {"input_ids": ids, "logits_to_keep": keep}
        if ep["images"]:
            vision = self.processor.image_processor(images=ep["images"], return_tensors="pt")
            inputs["pixel_values"] = vision["pixel_values"].to(self.device, torch.bfloat16)
            inputs["image_grid_thw"] = vision["image_grid_thw"].to(self.device)
            # Multimodal RoPE needs each position's modality (1 = image token), which the processor
            # returns alongside input_ids; the episode log has only the ids, so rebuild it.
            image_token = self.processor.tokenizer.convert_tokens_to_ids("<|image_pad|>")
            inputs["mm_token_type_ids"] = (ids == image_token).to(torch.int32)
        # The backbone's final hidden states at the kept positions; the vocabulary projection and
        # log-softmax run in chunks (chunked_token_logprobs) instead of over all positions at once.
        lm = self.model.get_base_model() if hasattr(self.model, "get_base_model") else self.model
        del inputs["logits_to_keep"]
        hidden = lm.model(**inputs, use_cache=False)[0][0, keep]
        target_ids = ids[0, torch.as_tensor(targets, device=self.device)]
        token_logp = chunked_token_logprobs(hidden, lm.lm_head, target_ids, fused=self.fused_qwen_layers)
        sampler = torch.as_tensor(ep["sampler_logprobs"][targets], device=self.device)
        ones = torch.ones_like(token_logp)
        return token_logp, sampler, ones

    def train_step(
        self,
        episodes: list[TrainEpisode],
        ratio_clip: float | None = None,
        loss_kind: str = "importance_sampling",
        cispo_max_ratio: float = 2.0,
    ) -> dict[str, float]:
        """One optimizer step over all episodes (gradient accumulation, one episode per micro-batch)."""
        totals = self.accumulate(episodes, sampled_tokens(episodes), ratio_clip, loss_kind, cispo_max_ratio)
        return self.apply_gradients(totals, len(episodes))

    def accumulate(
        self, episodes: list[TrainEpisode], step_tokens: int, ratio_clip: float | None,
        loss_kind: str, cispo_max_ratio: float,
    ) -> dict[str, float]:
        """Return sums and an optional maximum. Keep gradients unclipped until all shards finish."""
        from mrrobo.train.delta_scan import use_torch_scan
        from mrrobo.train.memory import frozen_qwen_layers, inplace_lora

        with (
            use_torch_scan(
                self.torch_delta_scan, self.model,
                fused_inputs=self.fused_delta_inputs, fused_carry=self.fused_delta_carry,
            ),
            inplace_lora(
                self.inplace_lora, self.model,
                fused_output=self.fused_lora_output, fused_input=self.fused_lora_input,
            ),
            frozen_qwen_layers(self.fused_qwen_layers, self.model),
        ):
            return self._accumulate(episodes, step_tokens, ratio_clip, loss_kind, cispo_max_ratio)

    def _accumulate(
        self, episodes: list[TrainEpisode], step_tokens: int, ratio_clip: float | None,
        loss_kind: str, cispo_max_ratio: float,
    ) -> dict[str, float]:
        from mrrobo.train.memory import offload_activations

        torch = self.torch
        self.to_device()
        self.model.train()
        self.optimizer.zero_grad(set_to_none=True)
        totals = {"loss": 0.0, "tokens": 0.0, "mean_ratio": 0.0, "kl_sampler_learner": 0.0, "clipped_frac": 0.0}
        for i, item in enumerate(episodes, start=1):
            ep = load_episode(item.path)
            # Use the actual sequence including every image token. Saved
            # tensors retain their unpack hooks after this context exits.
            host = self.offload_activations and len(ep["token_ids"]) > self.offload_after_tokens
            with offload_activations(host):
                logp, sampler, mask = self._token_logprobs(ep)
            if self.max_logprob_gap is not None:
                # A bad cached state can yield finite but grossly wrong
                # probabilities. Never clip the discrepancy away or discard a
                # single episode from a previously normalized GRPO group.
                gap = float((logp.detach() - sampler).abs().max())
                if not gap <= self.max_logprob_gap:
                    raise FloatingPointError(
                        f"Sampler and learner log probabilities differ by {gap} in {item.path} "
                        f"(limit {self.max_logprob_gap}). No optimizer step applied."
                    )
                totals["max_abs_log_ratio"] = max(totals.get("max_abs_log_ratio", 0.0), gap)
            adv = torch.full_like(logp, item.advantage)
            if loss_kind == "cispo":
                loss, stats = cispo_loss(logp, sampler, adv, mask, cispo_max_ratio, step_tokens)
            else:
                loss, stats = importance_sampling_loss(logp, sampler, adv, mask, ratio_clip)
            loss.backward()
            totals["loss"] += float(loss.detach())
            totals["tokens"] += stats["tokens"]
            totals["mean_ratio"] += stats["mean_ratio"] * stats["tokens"]
            totals["kl_sampler_learner"] += stats["kl_sampler_learner"] * stats["tokens"]
            totals["clipped_frac"] += stats.get("clipped_frac", 0.0) * stats["tokens"]
            if i % 4 == 0 or i == len(episodes):
                logger.info("Accumulated %d/%d local episodes, %d sampled tokens", i, len(episodes), totals["tokens"])
        return totals

    def apply_gradients(self, totals: dict[str, float], count: int) -> dict[str, float]:
        torch = self.torch
        n_tok = max(totals["tokens"], 1.0)
        grad_norm = torch.nn.utils.clip_grad_norm_(
            [p for p in self.model.parameters() if p.requires_grad], self.max_grad_norm, error_if_nonfinite=True
        )
        self.optimizer.step()
        return {
            "loss": totals["loss"],
            "tokens": totals["tokens"],
            "mean_ratio": totals["mean_ratio"] / n_tok,
            "kl_sampler_learner": totals["kl_sampler_learner"] / n_tok,
            "clipped_frac": totals["clipped_frac"] / n_tok,
            **({"max_abs_log_ratio": totals["max_abs_log_ratio"]} if "max_abs_log_ratio" in totals else {}),
            "grad_norm": float(grad_norm),
            "episodes": count,
        }

    def sft_epoch(self, paths: list[Path], batch_episodes: int = 8) -> float:
        """One supervised epoch over successful episodes (warm start); returns mean loss."""
        self.to_device()
        self.model.train()
        losses = []
        for start in range(0, len(paths), batch_episodes):
            self.optimizer.zero_grad(set_to_none=True)
            batch = paths[start : start + batch_episodes]
            for path in batch:
                logp, _, mask = self._token_logprobs(load_episode(path))
                loss = sft_loss(logp, mask) / len(batch)
                loss.backward()
                losses.append(float(loss) * len(batch))
            self.torch.nn.utils.clip_grad_norm_([p for p in self.model.parameters() if p.requires_grad], self.max_grad_norm)
            self.optimizer.step()
        return float(np.mean(losses)) if losses else 0.0

    def sft_loss_mean(self, paths: list[Path]) -> float:
        """Mean per-token SFT loss over ``paths`` without updating (held-out validation)."""
        self.to_device()
        self.model.eval()
        losses = []
        with self.torch.no_grad():
            for path in paths:
                logp, _, mask = self._token_logprobs(load_episode(path))
                losses.append(float(sft_loss(logp, mask)))
        return float(np.mean(losses)) if losses else 0.0

    def save_adapter(self, path: Path) -> Path:
        path.mkdir(parents=True, exist_ok=True)
        self.model.save_pretrained(path)
        return path

    def save_optimizer(self, path: Path) -> None:
        """Write the AdamW state to ``path`` and drop older steps' files beside it."""
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp")
        self.torch.save(self.optimizer.state_dict(), tmp)
        tmp.replace(path)
        for old in path.parent.glob("*.pt"):
            if old != path:
                old.unlink()

    def load_optimizer(self, path: Path) -> None:
        self.optimizer.load_state_dict(self.torch.load(path, map_location="cpu", weights_only=True))
        _optimizer_to(self.optimizer, self.device if self.on_device else "cpu")


LOGP_CHUNK = 512
"""Positions per chunk of chunked_token_logprobs: 512 x ~248k vocabulary x fp32 is ~0.5 GB."""


def chunked_token_logprobs(
    hidden: Any, head: Any, target_ids: Any, chunk: int = LOGP_CHUNK, *, fused: bool = False,
) -> Any:
    """``log_softmax(head(hidden).float())`` gathered at ``target_ids``, one chunk of positions at a time.

    Same values and gradients as the full computation, but the full-vocabulary logits (and their
    fp32 copy and log-softmax) exist for only ``chunk`` positions at once: each chunk is
    normally checkpointed. The optional frozen 4B head retains bounded BF16
    logits and computes their gradient in a single pass.
    """
    import torch
    from torch.utils.checkpoint import checkpoint

    if fused and hidden.is_cuda and torch.version.cuda:
        from mrrobo.train.frozen_head import project

        result = project(hidden, head, target_ids, chunk)
        if result is not None:
            return result

    def piece(h: Any, t: Any) -> Any:
        logits = head(h).float()
        return logits.gather(-1, t[:, None])[:, 0] - torch.logsumexp(logits, dim=-1)

    out = [checkpoint(piece, hidden[i : i + chunk], target_ids[i : i + chunk], use_reentrant=False)
           for i in range(0, hidden.shape[0], chunk)]
    return torch.cat(out) if out else hidden.new_zeros(0, dtype=torch.float32)


def _optimizer_to(optimizer: Any, device: str) -> None:
    for state in optimizer.state.values():
        for key, value in state.items():
            if hasattr(value, "to"):
                state[key] = value.to(device)


def make_trainer(cfg: Any, learning_rate: float | None = None, init_adapter: str | None = "config") -> LocalTrainer:
    cfg.check_backend()
    return LocalTrainer(
        cfg.model.base_model,
        cfg.model.revision,
        lora_rank=cfg.model.lora_rank,
        lora_alpha=cfg.model.lora_alpha,
        learning_rate=cfg.train.learning_rate if learning_rate is None else learning_rate,
        betas=tuple(cfg.train.adam_betas),
        weight_decay=cfg.train.weight_decay,
        max_grad_norm=cfg.train.max_grad_norm,
        gradient_checkpointing=cfg.train.gradient_checkpointing,
        torch_delta_scan=cfg.train.torch_delta_scan,
        fused_delta_inputs=cfg.train.fused_delta_inputs,
        fused_delta_carry=cfg.train.fused_delta_carry,
        max_logprob_gap=cfg.train.max_logprob_gap,
        inplace_lora=cfg.train.inplace_lora,
        fused_lora_output=cfg.train.fused_lora_output,
        fused_lora_input=cfg.train.fused_lora_input,
        fused_qwen_layers=cfg.train.fused_qwen_layers,
        offload_activations=cfg.train.offload_activations,
        offload_after_tokens=cfg.train.offload_after_tokens,
        device="cuda",
        init_adapter=cfg.model.init_adapter if init_adapter == "config" else init_adapter,
    )
