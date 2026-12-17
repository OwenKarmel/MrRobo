"""Apply the shared FP32 causal decay to both DeltaNet Gram matrices.

Keep the original PyTorch inner products, cumulative sums and triangular solves.
Recompute the decay from the 64 cumulative values in the backward pass.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice


@triton.jit
def _weighted_pairs(C, G, A, OG, OA, R, DG, DA, backward: tl.constexpr, rows: tl.constexpr):
    tile = tl.program_id(0)
    chunk = tile // (64 // rows)
    i = (tile % (64 // rows)) * rows + tl.arange(0, rows)
    j = tl.arange(0, 64)
    k = (chunk * 64 + i[:, None]) * 64 + j[None, :]
    ci = tl.load(C + chunk * 64 + i)
    cj = tl.load(C + chunk * 64 + j)
    mask = i[:, None] >= j[None, :]
    scale = libdevice.exp(tl.where(mask, ci[:, None] - cj[None, :], -float("inf")))
    left = tl.load(G + k)
    right = tl.load(A + k)
    if backward:
        gl = tl.load(DG + k)
        gr = tl.load(DA + k)
        tl.store(OG + k, gl * scale)
        tl.store(OA + k, gr * scale)
        tl.store(R + k, tl.where(mask, (gl * left + gr * right) * scale, 0.0))
    else:
        tl.store(OG + k, left * scale)
        tl.store(OA + k, right * scale)


class _WeightedPairs(torch.autograd.Function):
    @staticmethod
    def forward(ctx, row, column, gram, attention):
        # Both views come from the same contiguous cumulative sum. Passing
        # them separately preserves the original two edges into its backward.
        cumulative = row.squeeze(-1)
        left, right = torch.empty_like(gram), torch.empty_like(attention)
        ctx.grid = (gram.numel() // 1024,)
        _weighted_pairs[ctx.grid](
            cumulative, gram, attention, left, right, None, None, None, False, 16, enable_fp_fusion=False,
        )
        ctx.save_for_backward(cumulative, gram, attention)
        return left, right

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, dleft, dright):
        cumulative, gram, attention = ctx.saved_tensors
        dg, da, diff = (torch.empty_like(gram) for _ in range(3))
        _weighted_pairs[ctx.grid](
            cumulative, gram, attention, dg, da, diff, dleft.contiguous(), dright.contiguous(),
            True, 16, enable_fp_fusion=False,
        )
        # Other paths through cumulative already contribute gradients here.
        # Prematurely combining the row and column sums changes FP32 rounding.
        return diff.sum(-1, keepdim=True), -diff.sum(-2, keepdim=True), dg, da


def apply_decay(cumulative, gram, attention):
    if not (
        cumulative.is_cuda
        and cumulative.shape[-1] == 64
        and gram.shape == attention.shape == cumulative.shape + (64,)
        and 0 < gram.numel() < 2**31
        and all(
            t.device == cumulative.device and t.is_contiguous() and t.dtype == torch.float32
            for t in (cumulative, gram, attention)
        )
    ):
        raise ValueError("Expected contiguous FP32 64-token chunks on one GPU")
    with torch.cuda.device(cumulative.device):
        return _WeightedPairs.apply(cumulative[..., None], cumulative.unsqueeze(-2), gram, attention)
