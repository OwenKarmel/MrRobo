"""FP32 chunked Gated DeltaNet for full-sequence Qwen3.5 GRPO training.

The Transformers reference scan indexes and writes a view of the entire sequence
for each chunk. Autograd scatters each view's gradient back into an entire sequence,
which is quadratic work. Unbind/stack collect the gradient once instead. The same
triangular solves and within-chunk/recurrent ordering keep reference log-probs.
"""

from __future__ import annotations

from contextlib import contextmanager

import torch
import torch.nn.functional as F


def torch_delta_scan(
    query,
    key,
    value,
    g,
    beta,
    chunk_size=64,
    initial_state=None,
    output_final_state=False,
    use_qk_l2norm_in_kernel=False,
    *,
    cu_seqlens=None,
    **kwargs,
):
    """Operate on a single unpadded sequence per batch element, as in LocalTrainer."""
    from transformers.models.qwen3_5.modeling_qwen3_5 import l2norm

    if cu_seqlens is not None:
        raise ValueError("The torch delta scan does not support packed sequences")
    batch, length, heads, dim = value.shape
    q, k, v, b, decay = (
        x.transpose(1, 2).to(torch.float32, memory_format=torch.contiguous_format)
        for x in (query, key, value, beta, g)
    )
    if use_qk_l2norm_in_kernel:
        q, k = (l2norm(x, dim=-1, eps=1e-6) for x in (q, k))
    q = q * (q.shape[-1] ** -0.5)
    padding = (-length) % chunk_size
    q, k, v = (F.pad(x, (0, 0, 0, padding)) for x in (q, k, v))
    b, decay = (F.pad(x, (0, padding)) for x in (b, decay))
    kb, vb = k * b[..., None], v * b[..., None]
    q, k, kb, vb = (x.reshape(*x.shape[:2], -1, chunk_size, x.shape[-1]) for x in (q, k, kb, vb))
    cumulative = decay.reshape(batch, heads, -1, chunk_size).cumsum(-1)
    upper = torch.ones(chunk_size, chunk_size, device=q.device, dtype=torch.bool).triu(1)
    scale = (cumulative[..., None] - cumulative.unsqueeze(-2)).masked_fill(upper, float("-inf")).exp()
    system = (kb @ k.mT) * scale
    attention = (q @ k.mT) * scale
    values = torch.linalg.solve_triangular(system, vb, upper=False, unitriangular=True)
    reads = torch.linalg.solve_triangular(system, kb * cumulative.exp().unsqueeze(-1), upper=False, unitriangular=True)
    state = values.new_zeros((batch, heads, k.shape[-1], dim)) if initial_state is None else initial_state.to(values)
    q = q * cumulative.exp().unsqueeze(-1)
    k = k * (cumulative[..., -1:] - cumulative).exp().unsqueeze(-1)
    factor = cumulative[..., -1].exp()[..., None, None]

    outputs = []
    chunks = (x.unbind(2) for x in (values, reads, q, attention, factor, k))
    for u, w, qi, attn, d, ki in zip(*chunks, strict=True):
        update = u - w @ state
        outputs.append(qi @ state + attn @ update)
        state = state * d + ki.mT @ update
    out = torch.stack(outputs, dim=2).reshape(batch, heads, -1, dim)[:, :, :length]
    out = out.transpose(1, 2).to(query.dtype, memory_format=torch.contiguous_format)
    return out, state if output_final_state else None


@contextmanager
def use_torch_scan(enabled, model):
    """Scope the Transformers function override to the synchronous accumulation phase.

    Activation checkpointing recomputes layers during backward. Both passes need
    the same implementation. The sampler runs in its own process and is asleep.
    """
    if not enabled:
        yield
        return
    from transformers.models.qwen3_5 import modeling_qwen3_5

    if model.config.model_type != "qwen3_5":
        raise ValueError("train.torch_delta_scan requires Qwen3.5")
    original = modeling_qwen3_5.torch_chunk_gated_delta_rule
    modeling_qwen3_5.torch_chunk_gated_delta_rule = torch_delta_scan
    try:
        yield
    finally:
        modeling_qwen3_5.torch_chunk_gated_delta_rule = original
