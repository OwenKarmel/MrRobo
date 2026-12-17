"""FP32 input preparation for the single-episode Qwen3.5 DeltaNet scan.

Fuse normalization, scaling, padding, layout conversion and the two beta
products. The recurrent state, triangular solves and loss are unchanged.
This file is loaded only for the optional CUDA path.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl


@triton.jit
def _sum128(x):
    # Match torch.sum on a contiguous row of 128 floats. Each thread
    # accumulates four adjacent floats before a warp reduction. Changing
    # the reduction tree changes the normalized vectors and their gradients.
    even, odd = tl.split(tl.reshape(x, (4, 64, 2)))
    v0, v2 = tl.split(tl.reshape(even, (4, 32, 2)))
    v1, v3 = tl.split(tl.reshape(odd, (4, 32, 2)))
    return tl.sum(((v0 + v1) + v2) + v3, 1)


@triton.jit
def _prepare(
    Q, K, V, B, Q_OUT, K_OUT, KB, VB,
    length, padded, heads: tl.constexpr,
    DQ, DK, DV, DB, DQ_OUT, DK_OUT, DKB, DVB,
    backward: tl.constexpr,
):
    # One warp per row. Input is [1, length, heads, 128], output is
    # [1, heads, padded, 128]. Padding is to a multiple of 64.
    i = tl.program_id(0) * 4 + tl.arange(0, 4)
    h = tl.program_id(1)
    t = tl.arange(0, 128)
    valid = i < length
    src = (i[:, None] * heads + h) * 128 + t[None, :]
    dst = (h * padded + i[:, None]) * 128 + t[None, :]
    q = tl.load(Q + src, valid[:, None], 0.0).to(tl.float32)
    k = tl.load(K + src, valid[:, None], 0.0).to(tl.float32)
    v = tl.load(V + src, valid[:, None], 0.0).to(tl.float32)
    b = tl.load(B + i * heads + h, valid, 0.0).to(tl.float32)
    qn = tl.rsqrt(_sum128(q * q) + 1e-6)
    kn = tl.rsqrt(_sum128(k * k) + 1e-6)
    scale: tl.constexpr = 0.08838834764831845  # 128 ** -0.5
    nk = k * kn[:, None]
    if backward:
        dq = tl.load(DQ_OUT + dst) * scale
        dkb = tl.load(DKB + dst)
        dko = tl.load(DK_OUT + dst)
        dvb = tl.load(DVB + dst)
        dk = dko + dkb * b[:, None]
        qdot = _sum128(q * dq)
        kdot = _sum128(k * dk)
        db = _sum128(dkb * nk) + _sum128(dvb * v)
        # Separate contributions from both occurrences of x in x * x,
        # in the same order as PyTorch's gradient accumulation.
        drq = (qdot * -0.5) * (qn * qn * qn)
        drk = (kdot * -0.5) * (kn * kn * kn)
        aq = q * drq[:, None]
        ak = k * drk[:, None]
        tl.store(DQ + src, (dq * qn[:, None] + aq) + aq, valid[:, None])
        tl.store(DK + src, (dk * kn[:, None] + ak) + ak, valid[:, None])
        tl.store(DV + src, dvb * b[:, None], valid[:, None])
        tl.store(DB + i * heads + h, db, valid)
    else:
        tl.store(Q_OUT + dst, q * qn[:, None] * scale)
        tl.store(K_OUT + dst, nk)
        tl.store(KB + dst, nk * b[:, None])
        tl.store(VB + dst, v * b[:, None])


class _Prepare(torch.autograd.Function):
    @staticmethod
    def forward(ctx, query, key, value, beta):
        _, length, heads, dim = query.shape
        padded = triton.cdiv(length, 64) * 64
        inputs = tuple(x.contiguous() for x in (query, key, value, beta))
        out = tuple(query.new_empty((1, heads, padded, dim), dtype=torch.float32) for _ in range(4))
        ctx.save_for_backward(*inputs)
        ctx.grid = (padded // 4, heads)
        ctx.shape = (length, padded, heads)
        _prepare[ctx.grid](*inputs, *out, *ctx.shape, *(None,) * 8, False, num_warps=4, enable_fp_fusion=False)
        return out

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, *grad):
        inputs = ctx.saved_tensors
        out = tuple(torch.empty_like(x) for x in inputs)
        _prepare[ctx.grid](
            *inputs, *(None,) * 4, *ctx.shape, *out, *(x.contiguous() for x in grad),
            True, num_warps=4, enable_fp_fusion=False,
        )
        return out


def prepare(query, key, value, beta):
    """Check all pointer, dtype and indexing assumptions before entering Triton."""
    if (
        query.ndim != 4
        or query.shape[0] != 1
        or not 1 <= query.shape[1] <= 32768
        or query.shape[2:] != (32, 128)
        or query.shape != key.shape
        or key.shape != value.shape
        or beta.shape != query.shape[:-1]
        or query.device.type != "cuda"
        or any(x.dtype != torch.bfloat16 or x.device != query.device for x in (query, key, value, beta))
    ):
        raise ValueError("Expected one CUDA BF16 episode with 32 heads of width 128")
    with torch.cuda.device(query.device):
        return _Prepare.apply(query, key, value, beta)
