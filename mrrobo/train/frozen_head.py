"""First-order log probabilities for the frozen Qwen3.5-4B vocabulary head.

For at most 4096 sampled positions the BF16 logits take less than 2 GiB.
Reuse them for the hidden-state gradient instead of projecting twice, and
write the BF16 logit gradient without full-vocabulary FP32 temporaries.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice


@triton.jit
def _score_grad(Z, NORM, TOKENS, GRAD, DZ, vocab: tl.constexpr, tile: tl.constexpr):
    i = tl.program_id(0)
    j = tl.program_id(1) * tile + tl.arange(0, tile)
    active = j < vocab
    idx = i * vocab + j
    x = tl.load(Z + idx, active, other=0.).to(tl.float32)
    target = tl.load(TOKENS + i)
    norm = tl.load(NORM + i)
    grad = tl.load(GRAD + i)
    # The negative log-normalizer contribution rounds before the gather
    # contribution is added. Only the final gradient is cast to BF16.
    dz = (-grad * libdevice.exp(x - norm)) + tl.where(j == target, grad, 0.0)
    tl.store(DZ + idx, dz, active)


class _FrozenHead(torch.autograd.Function):
    @staticmethod
    def forward(ctx, hidden, weight, targets, chunk):
        scores, normalizers, logits = [], [], []
        for h, token in zip(hidden.split(chunk), targets.split(chunk), strict=True):
            z = F.linear(h, weight)
            x = z.float()
            normal = torch.logsumexp(x, dim=-1)
            scores.append(x.gather(-1, token[:, None])[:, 0] - normal)
            normalizers.append(normal)
            logits.append(z)
            del x
        ctx.save_for_backward(weight, targets, *normalizers, *logits)
        ctx.chunk = chunk
        return torch.cat(scores)

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, grad):
        weight, targets, *saved = ctx.saved_tensors
        n = len(saved) // 2
        chunks = grad.contiguous().split(ctx.chunk)
        pieces = []
        for z, normal, t, g in zip(saved[n:], saved[:n], targets.split(ctx.chunk), chunks, strict=True):
            dz = torch.empty_like(z)
            _score_grad[(z.shape[0], triton.cdiv(z.shape[1], 1024))](
                z, normal, t, g, dz, z.shape[1], 1024, enable_fp_fusion=False,
            )
            pieces.append(dz @ weight)
            del dz
        return torch.cat(pieces), None, None, None


def project(hidden, head, targets, chunk):
    """Return None for layouts that require the ordinary checkpointed head."""
    if not (
        type(head) is torch.nn.Linear and head.bias is None
        and not head.weight.requires_grad and head.weight.shape == (248320, 2560)
        and head.weight.is_contiguous() and not head._forward_hooks and not head._forward_pre_hooks
        and not head._backward_hooks and not head._backward_pre_hooks and "forward" not in vars(head)
        and hidden.is_cuda and hidden.dtype == head.weight.dtype == torch.bfloat16
        and hidden.requires_grad and hidden.is_contiguous() and hidden.ndim == 2
        and hidden.shape[1] == 2560 and 0 < hidden.shape[0] <= 4096 and 0 < chunk <= 512
        and targets.shape == hidden.shape[:1] and targets.is_contiguous() and targets.dtype == torch.int64
        and hidden.device == head.weight.device == targets.device
        and torch.is_grad_enabled() and not torch.is_autocast_enabled("cuda")
        and torch.cuda.get_device_capability(hidden.device) == (8, 9)
    ):
        return None
    with torch.cuda.device(hidden.device):
        return _FrozenHead.apply(hidden, head.weight, targets, chunk)
