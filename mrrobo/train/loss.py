"""Token-level importance-sampling policy-gradient loss, defined as Tinker's ``importance_sampling``.

    loss = -sum_t mask_t * exp(logp_t - sampler_logp_t) * A

summed over sampled tokens (no length normalisation), so the local trainer and a Tinker run
optimise the same objective. The ratio corrects for the sampler (vLLM) and the learner
(transformers) computing slightly different probabilities for the same tokens.
"""

from __future__ import annotations

import torch


def importance_sampling_loss(
    logprobs: torch.Tensor,
    sampler_logprobs: torch.Tensor,
    advantages: torch.Tensor,
    mask: torch.Tensor,
    ratio_clip: float | None = None,
) -> tuple[torch.Tensor, dict[str, float]]:
    """All inputs are 1-D over the same token positions; ``advantages`` is per token."""
    mask = mask.to(logprobs.dtype)
    log_ratio = (logprobs - sampler_logprobs.to(logprobs.dtype)) * mask
    ratio = torch.exp(log_ratio)
    if ratio_clip is not None:
        ratio = torch.clamp(ratio, max=ratio_clip)
    loss = -(ratio * advantages.to(logprobs.dtype) * mask).sum()
    n = mask.sum().clamp(min=1)
    with torch.no_grad():
        stats = {
            "tokens": float(n),
            "mean_ratio": float((ratio * mask).sum() / n),
            # k3 estimator of KL(sampler || learner), a health check on sampler/learner drift.
            "kl_sampler_learner": float(((torch.exp(-log_ratio) - 1 + log_ratio) * mask).sum() / n),
        }
    return loss, stats


def cispo_loss(
    logprobs: torch.Tensor,
    sampler_logprobs: torch.Tensor,
    advantages: torch.Tensor,
    mask: torch.Tensor,
    max_ratio: float,
    normalizer: float,
) -> tuple[torch.Tensor, dict[str, float]]:
    """CISPO-style policy gradient: ``-sum_t sg(min(ratio_t, max_ratio)) * A_t * logp_t / normalizer``.

    The clipped importance weight is a constant, so every sampled token keeps a gradient (PPO-style
    clipping drops tokens whose ratio left the trust region). ``normalizer`` is the number of
    sampled tokens in the whole step, so the loss is a per-token mean across episodes."""
    mask = mask.to(logprobs.dtype)
    log_ratio = (logprobs - sampler_logprobs.to(logprobs.dtype)) * mask
    ratio = torch.exp(log_ratio)
    weight = torch.clamp(ratio, max=max_ratio).detach()
    loss = -(weight * advantages.to(logprobs.dtype) * logprobs * mask).sum() / max(normalizer, 1.0)
    n = mask.sum().clamp(min=1)
    with torch.no_grad():
        stats = {
            "tokens": float(n),
            "mean_ratio": float((ratio * mask).sum() / n),
            "clipped_frac": float(((ratio > max_ratio).to(logprobs.dtype) * mask).sum() / n),
            "kl_sampler_learner": float(((torch.exp(-log_ratio) - 1 + log_ratio) * mask).sum() / n),
        }
    return loss, stats


def sft_loss(logprobs: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Negative log-likelihood of the masked (sampled) tokens, for the supervised warm start."""
    mask = mask.to(logprobs.dtype)
    return -(logprobs * mask).sum() / mask.sum().clamp(min=1)
