"""First-order CUDA kernels for the frozen layers of Qwen3.5-4B.

Preserve the BF16 round trips in Transformers, including the rounding
*between* normalization and gating. All sums, statistics and activations
run in FP32. Only the input gradients are needed in LoRA training.
"""

from __future__ import annotations

from functools import wraps

import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice

from mrrobo.train.delta_inputs import _sum128


@triton.jit
def _silu(x):
    return libdevice.div_rn(x, 1.0 + libdevice.exp(-x))


@triton.jit
def _silu_grad(x, grad):
    ones = tl.full(x.shape, 1.0, tl.float32)
    s = libdevice.div_rn(ones, 1.0 + libdevice.exp(-x))
    # CUDA's SiLU contracts this multiply-add even though the RMS
    # reductions below require separate multiply and add instructions.
    return (grad * s) * libdevice.fma_rn(x, 1.0 - s, ones)


@triton.jit
def _gate(X, W, A, Y, DY, DX, DA, rows, eps: tl.constexpr, backward: tl.constexpr):
    i = tl.program_id(0) * 4 + tl.arange(0, 4)
    c = tl.arange(0, 128)
    loc = i[:, None] * 128 + c[None, :]
    valid = i[:, None] < rows
    x = tl.load(X + loc, valid, 0.0).to(tl.float32)
    w = tl.load(W + c).to(tl.float32)
    a = tl.load(A + loc, valid, 0.0).to(tl.float32)
    inv = tl.rsqrt(_sum128(x * x) * (1.0 / 128) + eps)
    unit = (x * inv[:, None]).to(tl.bfloat16).to(tl.float32)
    scaled = (unit * w[None, :]).to(tl.bfloat16).to(tl.float32)
    act = _silu(a)
    if backward:
        dy = tl.load(DY + loc, valid, 0.0).to(tl.float32)
        tl.store(DA + loc, _silu_grad(a, dy * scaled), valid)
        dz = (dy * act).to(tl.bfloat16).to(tl.float32)
        dz = (dz * w[None, :]).to(tl.bfloat16).to(tl.float32)
        dot = _sum128(x * dz)
        r = ((dot * -0.5) * (inv * inv * inv)) * (1.0 / 128)
        tl.store(DX + loc, dz * inv[:, None] + (x * 2.0) * r[:, None], valid)
    else:
        tl.store(Y + loc, scaled * act, valid)


@triton.jit
def _reduce(partials):
    # PyTorch vectorizes contiguous groups of four and accumulates
    # twenty such groups per thread for hidden size 2560.
    p, q = tl.split(tl.reshape(partials, (64, 2)))
    p0, p2 = tl.split(tl.reshape(p, (32, 2)))
    p1, p3 = tl.split(tl.reshape(q, (32, 2)))
    return tl.sum(((p0 + p1) + p2) + p3, 0)


@triton.jit
def _rms(X, W, Y, DY, DX, eps: tl.constexpr, backward: tl.constexpr):
    start = tl.program_id(0) * 2560
    c = tl.arange(0, 128)
    terms = tl.full((128,), 0.0, tl.float32)
    if backward:
        dots = tl.full((128,), 0.0, tl.float32)
    for k in tl.static_range(20):
        col = c + k * 128
        x = tl.load(X + start + col).to(tl.float32)
        terms += x * x
        if backward:
            dy = tl.load(DY + start + col).to(tl.float32)
            w = 1.0 + tl.load(W + col).to(tl.float32)
            dots += x * (dy * w)
    inv = tl.rsqrt(_reduce(terms) * (1.0 / 2560) + eps)
    if backward:
        r = ((_reduce(dots) * -0.5) * (inv * inv * inv)) * (1.0 / 2560)
    for k in tl.static_range(20):
        col = c + k * 128
        x = tl.load(X + start + col).to(tl.float32)
        w = 1.0 + tl.load(W + col).to(tl.float32)
        if backward:
            dy = tl.load(DY + start + col).to(tl.float32)
            tl.store(DX + start + col, (dy * w) * inv + (x * 2.0) * r)
        else:
            tl.store(Y + start + col, (x * inv) * w)


class _Gate(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, w, a, eps):
        out = torch.empty_like(x)
        ctx.rows = x.numel() // 128
        ctx.eps = eps
        ctx.grid = (triton.cdiv(ctx.rows, 4),)
        ctx.save_for_backward(x, w, a)
        _gate[ctx.grid](x, w, a, out, None, None, None, ctx.rows, eps, False, num_warps=4, enable_fp_fusion=False)
        return out

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, grad):
        x, w, a = ctx.saved_tensors
        dx, da = torch.empty_like(x), torch.empty_like(a)
        _gate[ctx.grid](
            x, w, a, None, grad.contiguous(), dx, da, ctx.rows, ctx.eps, True, num_warps=4, enable_fp_fusion=False
        )
        return dx, None, da, None


class _RMS(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, w, eps):
        out = torch.empty_like(x)
        ctx.grid = (x.numel() // 2560,)
        ctx.eps = eps
        ctx.save_for_backward(x, w)
        _rms[ctx.grid](x, w, out, None, None, eps, False, num_warps=1, enable_fp_fusion=False)
        return out

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, grad):
        x, w = ctx.saved_tensors
        dx = torch.empty_like(x)
        _rms[ctx.grid](x, w, None, grad.contiguous(), dx, ctx.eps, True, num_warps=1, enable_fp_fusion=False)
        return dx, None, None


@triton.jit
def _conv(X, W, Y, Z, n, backward: tl.constexpr):
    # Storage order [time, channel]. For y[t] tap k reads x[t+k-3].
    # For dx[t] the same tap reads dy[t+3-k]. Keep k increasing in both.
    t = tl.program_id(0) * 8 + tl.arange(0, 8)
    c = tl.program_id(1) * 128 + tl.arange(0, 128)
    base = t[:, None] * 8192 + c[None, :]
    acc = tl.full((8, 128), 0.0, tl.float32)
    for k in tl.static_range(4):
        shift = 3 - k if backward else k - 3
        loc = base + shift * 8192
        mask = (t + shift >= 0) & (t + shift < n)
        w = tl.load(W + 4 * c + k).to(tl.float32)
        x = tl.load(X + loc, mask[:, None], 0.0).to(tl.float32)
        if backward:
            z = tl.load(Z + loc, mask[:, None], 0.0).to(tl.float32)
            x = _silu_grad(z, x).to(tl.bfloat16).to(tl.float32)
        acc += x * w[None, :]
    valid = t[:, None] < n
    if not backward:
        z = acc.to(tl.bfloat16).to(tl.float32)
        tl.store(Z + base, z, valid)
        acc = _silu(z)
    tl.store(Y + base, acc, valid)


class _CausalConv(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, w):
        ctx.n = x.shape[-1]
        ctx.grid = (triton.cdiv(ctx.n, 8), 64)
        out = torch.empty_like(x)
        z = torch.empty_like(x)
        _conv[ctx.grid](x, w, out, z, ctx.n, False, num_warps=4)
        ctx.save_for_backward(z, w)
        return out

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, grad):
        z, w = ctx.saved_tensors
        dy = grad.transpose(1, 2).contiguous()
        dx = torch.empty_like(dy)
        _conv[ctx.grid](dy, w, dx, z, ctx.n, True, num_warps=4)
        return dx.transpose(1, 2), None


def _supported(x, w):
    return (
        x.is_cuda and x.dtype == torch.bfloat16 and x.device == w.device and w.dtype == x.dtype
        and not w.requires_grad and w.is_contiguous() and not torch.is_autocast_enabled("cuda")
        and torch.cuda.get_device_capability(x.device) == (8, 9)
    )


def norm_forward(module, gated):
    original = module.forward
    width = 128 if gated else 2560

    @wraps(original)
    def forward(*args, **kwargs):
        if kwargs or len(args) != (2 if gated else 1):
            return original(*args, **kwargs)
        x = args[0]
        w = module.weight
        if (
            x.ndim > 0 and x.shape[-1] == width and x.is_contiguous()
            and 0 < x.numel() < 2**31 and w.shape == (width,) and _supported(x, w)
        ):
            if not gated:
                return _RMS.apply(x, w, module.eps)
            if module.activation == "silu":
                a = args[1]
                if a.shape == x.shape and a.device == x.device and a.dtype == x.dtype and a.is_contiguous():
                    return _Gate.apply(x, w, a, module.variance_epsilon)
        return original(*args, **kwargs)

    return forward


def conv_forward(original):
    @wraps(original)
    def forward(hidden_states, weight, bias=None, activation=None, **kwargs):
        x, w = hidden_states, weight
        if (
            bias is None and activation == "silu" and x.ndim == 3 and x.shape[:2] == (1, 8192)
            and 256 <= x.shape[2] <= 32768 and x.transpose(1, 2).is_contiguous()
            and w.shape == (8192, 4) and _supported(x, w)
            and kwargs.get("use_cache", False) is False
            and not any(value is not None for key, value in kwargs.items() if key != "use_cache")
        ):
            return _CausalConv.apply(x, w)
        return original(hidden_states, weight, bias, activation=activation, **kwargs)

    return forward
