"""Keep independent columns of the FP32 DeltaNet state on the GPU across chunks.

One program owns a head and a disjoint set of output columns. Forward and
reverse use the same two products, with the order of chunks and the roles
of the row-major key and column-major read matrices exchanged. The state
has four strips of 32 rows so the compiler can schedule the two products
without spilling a complete 128-row operand to local memory.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl


@triton.jit
def _scale(x, gain):
    # torch.mul writes a rounded product before the next addition. A plain
    # multiply can be contracted even across an inline mov by the assembler.
    a = tl.full(x.shape, 1.0, tl.float32) * gain
    return tl.inline_asm_elementwise(
        "mul.rn.f32 $0, $1, $2;", constraints="=f,f,f", args=[x, a], dtype=tl.float32, is_pure=True, pack=1,
    )


@triton.jit
def _dot_result(x):
    # Keep tl.dot's accumulation separate from the following residual.
    return tl.inline_asm_elementwise(
        "mov.b32 $0, $1;", constraints="=r,r", args=[x], dtype=tl.float32, is_pure=True, pack=1,
    )


@triton.jit
def _read(W, K, mat, t, r, state, partial, reverse: tl.constexpr):
    if reverse:
        a = tl.load(K + mat + t[:, None] * 128 + r[None, :])
    else:
        a = tl.load(W + mat + t[:, None] + r[None, :] * 64)
    return tl.dot(a, state, acc=partial, input_precision="ieee")


@triton.jit
def _advance(W, K, H, mat, address, t, r, state, gain, delta, reverse: tl.constexpr):
    if reverse:
        a = tl.load(W + mat + r[:, None] * 64 + t[None, :])
        local = tl.load(H + address)
    else:
        a = tl.load(K + mat + r[:, None] + t[None, :] * 128)
    tl.store(H + address, state)
    update = _dot_result(tl.dot(a, delta, input_precision="ieee"))
    if reverse:
        return (_scale(state, gain) + local) - update
    else:
        return _scale(state, gain) + update


@triton.jit
def _scan(W, K, G, INITIAL, H, U, V, LAST, chunks, width: tl.constexpr, reverse: tl.constexpr):
    head = tl.program_id(0) // (128 // width)
    cols = tl.program_id(0) % (128 // width) * width + tl.arange(0, width)
    t = tl.arange(0, 64)
    u = t[:, None] * 128 + cols[None, :]
    v = t[:, None] + cols[None, :] * 64
    r0 = tl.arange(0, 32)
    r1, r2, r3 = r0 + 32, r0 + 64, r0 + 96
    c0 = r0[:, None] * 128 + cols[None, :]
    c1, c2, c3 = c0 + 4096, c0 + 8192, c0 + 12288
    h0 = tl.load(INITIAL + head * 16384 + c0)
    h1 = tl.load(INITIAL + head * 16384 + c1)
    h2 = tl.load(INITIAL + head * 16384 + c2)
    h3 = tl.load(INITIAL + head * 16384 + c3)
    for i in range(chunks):
        j = chunks - 1 - i if reverse else i
        slot = head * chunks + j
        mat = slot * 8192
        gain = tl.load(G + slot)
        if reverse:
            value = tl.load(U + mat + u)
        else:
            value = tl.load(V + mat + v)
        acc = tl.full((64, width), 0.0, tl.float32)
        acc = _read(W, K, mat, t, r0, h0, acc, reverse)
        acc = _read(W, K, mat, t, r1, h1, acc, reverse)
        acc = _read(W, K, mat, t, r2, h2, acc, reverse)
        acc = _read(W, K, mat, t, r3, h3, acc, reverse)
        if reverse:
            delta = value + _dot_result(acc)
        else:
            delta = value - _dot_result(acc)
        tl.store(U + mat + u, delta)
        h0 = _advance(W, K, H, mat, mat * 2 + c0, t, r0, h0, gain, delta, reverse)
        h1 = _advance(W, K, H, mat, mat * 2 + c1, t, r1, h1, gain, delta, reverse)
        h2 = _advance(W, K, H, mat, mat * 2 + c2, t, r2, h2, gain, delta, reverse)
        h3 = _advance(W, K, H, mat, mat * 2 + c3, t, r3, h3, gain, delta, reverse)
    tl.store(LAST + head * 16384 + c0, h0)
    tl.store(LAST + head * 16384 + c1, h1)
    tl.store(LAST + head * 16384 + c2, h2)
    tl.store(LAST + head * 16384 + c3, h3)


def supports(values, reads, key, factor, initial):
    """Limit specialization to the tested full-sequence layout of the Ada learner."""
    return (
        values.ndim == 5 and values.is_cuda and values.shape[:2] == (1, 32)
        and 1 <= values.shape[2] <= 512 and values.shape[-2:] == (64, 128)
        and reads.shape == key.shape == values.shape and factor.shape == (*values.shape[:3], 1, 1)
        and initial.shape == (1, 32, 128, 128)
        and all(x.device == values.device and x.dtype == torch.float32 for x in (values, reads, key, factor, initial))
        and values.mT.is_contiguous() and reads.mT.is_contiguous() and key.is_contiguous()
        and initial.is_contiguous() and factor.is_contiguous()
        and torch.get_float32_matmul_precision() == "highest"
        and torch.cuda.get_device_capability(values.device) == (8, 9)
    )


def propagate(reads, key, factor, initial, states, updates, last, *, values=None):
    """Write H, U and the outgoing state in place. Reverse consumes local dH and dU first."""
    reverse = values is None
    width, warps = (32, 8) if reverse else (16, 4)
    chunks = reads.shape[2]
    if (
        not all(
            x.device == reads.device and x.is_contiguous() and x.dtype == torch.float32
            for x in (initial, states, updates, last)
        )
        or states.numel() != 32 * chunks * 128 * 128 or updates.numel() != reads.numel()
        or initial.numel() != 32 * 128 * 128 or last.numel() != initial.numel()
    ):
        raise ValueError("Incompatible FP32 recurrence buffers")
    _scan[(32 * 128 // width,)](
        reads, key, factor, initial, states, updates, values, last, chunks, width, reverse,
        num_warps=warps, num_stages=2,
    )
