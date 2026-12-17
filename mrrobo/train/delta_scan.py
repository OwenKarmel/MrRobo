"""FP32 chunked Gated DeltaNet for full-sequence Qwen3.5 GRPO training.

The Transformers reference scan indexes and writes a view of the entire sequence
for each chunk. Autograd scatters each view's gradient back into an entire sequence,
which is quadratic work. Here only the state updates are sequential. All readout
products and their gradients run in batches. The triangular solves remain in PyTorch.
"""

from __future__ import annotations

from contextlib import contextmanager
from functools import partial

import torch
import torch.nn.functional as F


class _ChunkRecurrence(torch.autograd.Function):
    """First-order scan of FP32 chunks, with one stored state and update per chunk.

    For each chunk, U = V - W @ H, Y = Q @ H + A @ U, H_next = g * H + K.T @ U.
    H starts at the supplied initial state. Order matters for floating-point parity.
    """

    @staticmethod
    def forward(ctx, values, reads, query, attention, factor, key, initial, fused_carry=False):
        batch, heads, chunks, rows, dim = values.shape
        first = initial.flatten(0, 1)
        states = first.new_empty((batch * heads, chunks, first.shape[1], dim))
        updates = first.new_empty((batch * heads, chunks, rows, dim))
        last = torch.empty_like(first)
        ctx.propagate = None
        if fused_carry and values.is_cuda and torch.version.cuda:
            from mrrobo.train.delta_carry import propagate, supports

            if supports(values, reads, key, factor, initial):
                ctx.propagate = propagate
        if ctx.propagate is not None:
            ctx.propagate(reads, key, factor, first, states, updates, last, values=values)
        else:
            h, u = states.unbind(1), updates.unbind(1)
            v, w, g, k = (x.flatten(0, 1).unbind(1) for x in (values, reads, factor, key))
            h[0].copy_(first)
            for i in range(chunks):
                torch.baddbmm(v[i], w[i], h[i], alpha=-1, out=u[i])
                dest = h[i + 1] if i + 1 < chunks else last
                torch.mul(h[i], g[i], out=dest)
                torch.baddbmm(dest, k[i].mT, u[i], out=dest)
        out = torch.bmm(query.flatten(0, 2), states.flatten(0, 1))
        torch.baddbmm(out, attention.flatten(0, 2), updates.flatten(0, 1), out=out)
        states, updates = (x.unflatten(0, (batch, heads)) for x in (states, updates))
        ctx.save_for_backward(states, updates, query, attention, reads, factor, key)
        ctx.set_materialize_grads(False)
        return out.unflatten(0, (batch, heads, chunks)), last.unflatten(0, (batch, heads))

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, dy, dlast):
        states, updates, query, attention, reads, factor, key = ctx.saved_tensors
        if dy is None:
            dy = torch.zeros_like(updates)
        if dlast is None:
            dlast = torch.zeros_like(states[:, :, 0])
        batch, heads, chunks = states.shape[:3]
        # These two tensors start with the contributions of Y alone.
        dv = attention.mT @ dy
        dh = query.mT @ dy
        # Reverse H_next, then U. Reuse the consumed local gradient
        # slot to store dH_next for the batched K and g products.
        if ctx.propagate is not None:
            carry = dlast.new_empty((batch * heads, *dlast.shape[-2:]))
            ctx.propagate(reads, key, factor, dlast.contiguous(), dh, dv, carry)
        else:
            du, local, w, g, k = (x.flatten(0, 1).unbind(1) for x in (dv, dh, reads, factor, key))
            carry = dlast.flatten(0, 1)
            for i in reversed(range(chunks)):
                torch.baddbmm(du[i], k[i], carry, out=du[i])
                prev = carry * g[i]
                prev.add_(local[i])
                torch.baddbmm(prev, w[i].mT, du[i], alpha=-1, out=prev)
                local[i].copy_(carry)
                carry = prev
            del local
        # Bound the temporary for the factor reduction on 20k+ token sequences.
        dg = torch.cat(
            [(a * b).sum((-1, -2), keepdim=True) for a, b in zip(dh.split(32, 2), states.split(32, 2), strict=True)],
            dim=2,
        )
        dk = updates @ dh.mT
        del dh
        dw = (dv @ states.mT).neg_()
        dq = dy @ states.mT
        da = dy @ updates.mT
        grads = dv, dw, dq, da, dg, dk, carry.unflatten(0, (batch, heads))
        return (*grads, None) if len(ctx.needs_input_grad) == 8 else grads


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
    fused_inputs=False,
    fused_carry=False,
    **kwargs,
):
    """Operate on a single unpadded sequence per batch element, as in LocalTrainer."""
    from transformers.models.qwen3_5.modeling_qwen3_5 import l2norm

    if cu_seqlens is not None:
        raise ValueError("The torch delta scan does not support packed sequences")
    batch, length, heads, dim = value.shape
    padding = (-length) % chunk_size
    decay = F.pad(g.transpose(1, 2).to(torch.float32, memory_format=torch.contiguous_format), (0, padding))
    if fused_inputs:
        from mrrobo.train.delta_inputs import prepare

        if not use_qk_l2norm_in_kernel or chunk_size != 64:
            raise ValueError("Fused inputs require normalized queries and keys and 64-token chunks")
        q, k, kb, vb = prepare(query, key, value, beta)
    else:
        q, k, v, b = (
            x.transpose(1, 2).to(torch.float32, memory_format=torch.contiguous_format)
            for x in (query, key, value, beta)
        )
        if use_qk_l2norm_in_kernel:
            q, k = (l2norm(x, dim=-1, eps=1e-6) for x in (q, k))
        q = q * (q.shape[-1] ** -0.5)
        q, k, v = (F.pad(x, (0, 0, 0, padding)) for x in (q, k, v))
        b = F.pad(b, (0, padding))
        kb, vb = k * b[..., None], v * b[..., None]
    q, k, kb, vb = (x.reshape(*x.shape[:2], -1, chunk_size, x.shape[-1]) for x in (q, k, kb, vb))
    cumulative = decay.reshape(batch, heads, -1, chunk_size).cumsum(-1)
    if fused_inputs and torch.cuda.get_device_capability(q.device) == (8, 9):
        from mrrobo.train.delta_weights import apply_decay

        system, attention = apply_decay(cumulative, kb @ k.mT, q @ k.mT)
    else:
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

    out, state = _ChunkRecurrence.apply(values, reads, q, attention, factor, k, state, fused_carry)
    out = out.reshape(batch, heads, -1, dim)[:, :, :length]
    out = out.transpose(1, 2).to(query.dtype, memory_format=torch.contiguous_format)
    return out, state if output_final_state else None


@contextmanager
def use_torch_scan(enabled, model, *, fused_inputs=False, fused_carry=False):
    """Scope the Transformers function override to the synchronous accumulation phase.

    Activation checkpointing recomputes layers during backward. Both passes need
    the same implementation. The sampler runs in its own process and is asleep.
    """
    if not enabled:
        if fused_inputs:
            raise ValueError("train.fused_delta_inputs requires train.torch_delta_scan")
        if fused_carry:
            raise ValueError("train.fused_delta_carry requires train.torch_delta_scan")
        yield
        return
    from transformers.models.qwen3_5 import modeling_qwen3_5

    if model.config.model_type != "qwen3_5":
        raise ValueError("train.torch_delta_scan requires Qwen3.5")
    original = modeling_qwen3_5.torch_chunk_gated_delta_rule
    modeling_qwen3_5.torch_chunk_gated_delta_rule = (
        partial(torch_delta_scan, fused_inputs=fused_inputs, fused_carry=fused_carry)
        if fused_inputs or fused_carry else torch_delta_scan
    )
    try:
        yield
    finally:
        modeling_qwen3_5.torch_chunk_gated_delta_rule = original
