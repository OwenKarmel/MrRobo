"""Fuse the FP32 rank-32 adapter's second matmul and the BF16 residual write."""

from __future__ import annotations

import torch
import triton
import triton.language as tl


@triton.jit
def _residual(x, a, b, rows, cols: tl.constexpr, bm: tl.constexpr, bn: tl.constexpr):
    tile = tl.program_id(0)
    i = tile // (cols // bn) * bm + tl.arange(0, bm)
    j = tile % (cols // bn) * bn + tl.arange(0, bn)
    k = tl.arange(0, 32)
    offsets = i[:, None] * cols + j[None, :]
    valid = i[:, None] < rows
    hidden = tl.load(a + i[:, None] * 32 + k[None, :], valid, 0.)
    weight = tl.load(b + k[:, None] + j[None, :] * 32)
    base = tl.load(x + offsets, valid, 0.).to(tl.float32)
    product = tl.dot(hidden, weight, input_precision="ieee")
    # Keep dot accumulation independent of the base. Triton otherwise
    # initializes the FP32 accumulator with base, changing the reduction.
    rounded = tl.inline_asm_elementwise(
        "mov.b32 $0, $1;", constraints="=r,r", args=[product], dtype=tl.float32, is_pure=True, pack=1,
    )
    tl.store(x + offsets, base + rounded, valid)


class _AddAdapter(torch.autograd.Function):
    @staticmethod
    def forward(ctx, base, hidden, weight):
        n = base.shape[-1]
        m = base.numel() // n
        ctx.mark_dirty(base)
        ctx.save_for_backward(hidden, weight)
        # A single warp per tile keeps the live FP32 accumulators in registers.
        _residual[(triton.cdiv(m, 16) * (n // 64),)](
            base, hidden, weight, m, n, 16, 64, num_warps=1,
        )
        return base

    @staticmethod
    def backward(ctx, grad):
        hidden, weight = ctx.saved_tensors
        # Preserve the two FP32 GEMMs of nn.Linear backward.
        g = grad.reshape(-1, grad.shape[-1]).float()
        return grad, (g @ weight).reshape_as(hidden), g.mT @ hidden.reshape(-1, 32)


def add_adapter(base, hidden, module):
    """Retain ordinary PyTorch for other ranks, shapes, precision settings or hooks."""
    if type(module) is not torch.nn.Linear:
        return base.add_(module(hidden))
    w = module.weight
    if (
        not base.is_cuda or base.dtype != torch.bfloat16 or hidden.dtype != torch.float32
        or base.numel() == 0 or base.numel() >= 2**31 or not base.is_contiguous()
        or hidden.shape[:-1] != base.shape[:-1] or hidden.shape[-1] != 32 or not hidden.is_contiguous()
        or base.shape[-1] not in (1024, 2560, 4096, 8192, 9216)
        # cuBLAS can select a different reduction order for short matrices.
        or not 256 <= base.numel() // base.shape[-1] <= 32768
        or w.shape != (base.shape[-1], 32) or w.dtype != torch.float32 or not w.is_contiguous()
        or w.device != base.device or hidden.device != base.device
        or module.bias is not None
        or module._forward_hooks or module._forward_pre_hooks or module._backward_hooks
        or module._backward_pre_hooks or "forward" in vars(module)
        or torch.get_float32_matmul_precision() != "highest"
    ):
        return base.add_(module(hidden))
    return _AddAdapter.apply(base, hidden, w)
