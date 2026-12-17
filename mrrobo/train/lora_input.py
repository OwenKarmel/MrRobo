"""Share exact input casts between adjacent LoRA projections of the same activation.

The rank-32 input gradient is an FP32 product rounded to BF16. Write that
result directly, saving one full-sized FP32 temporary per projection.
"""

from __future__ import annotations

import weakref

import torch
import triton
import triton.language as tl


@triton.jit
def _input_grad(grad, weight, out, rows, cols: tl.constexpr, bm: tl.constexpr, bn: tl.constexpr):
    tile = tl.program_id(0)
    i = tile // (cols // bn) * bm + tl.arange(0, bm)
    j = tile % (cols // bn) * bn + tl.arange(0, bn)
    k = tl.arange(0, 32)
    valid = i[:, None] < rows
    dy = tl.load(grad + i[:, None] * 32 + k[None, :], valid, 0.)
    w = tl.load(weight + k[:, None] * cols + j[None, :])
    tl.store(out + i[:, None] * cols + j[None, :], tl.dot(dy, w, input_precision="ieee"), valid)


class _InputProjection(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, weight, converted):
        ctx.save_for_backward(converted, weight)
        return torch.nn.functional.linear(converted, weight)

    @staticmethod
    def backward(ctx, grad):
        converted, weight = ctx.saved_tensors
        cols = weight.shape[1]
        g = grad.reshape(-1, 32)
        dw = g.mT @ converted.reshape(-1, cols) if ctx.needs_input_grad[1] else None
        dx = None
        if ctx.needs_input_grad[0]:
            dx = torch.empty_like(converted, dtype=torch.bfloat16)
            _input_grad[(triton.cdiv(g.shape[0], 16) * (cols // 64),)](
                g.contiguous(), weight, dx, g.shape[0], cols, 16, 64, num_warps=1,
            )
        return dx, dw, None


class AdapterInput:
    """One entry per synchronous trainer context. Never share autograd edges."""

    def __init__(self):
        self.source = self.converted = None

    def _float(self, x):
        # Gate/up and Q/K/V consume the same normalized tensor. Its storage
        # address can be reused, so compare identity, version and CUDA stream.
        stream = torch.cuda.current_stream(x.device)
        if (
            self.source is not None and self.source() is x
            and self.version == x._version and self.stream == stream
        ):
            return self.converted
        self.source = self.converted = None
        converted = x.detach().float()
        if x.shape[-1] == 2560:
            self.source = weakref.ref(x)
            self.version = x._version
            self.stream = stream
            self.converted = converted
        return converted

    def __call__(self, x, module):
        if type(module) is not torch.nn.Linear:
            return module(x.float())
        w = module.weight
        if (
            not x.is_cuda or x.dtype != torch.bfloat16 or x.is_inference()
            or not x.is_contiguous() or x.ndim < 2 or x.shape[-1] not in (2560, 4096, 9216)
            or not 256 <= x.numel() // x.shape[-1] <= 32768
            or w.shape != (32, x.shape[-1]) or w.dtype != torch.float32 or not w.is_contiguous()
            or w.device != x.device or module.bias is not None
            or module._forward_hooks or module._forward_pre_hooks or module._backward_hooks
            or module._backward_pre_hooks or "forward" in vars(module)
            or torch.get_float32_matmul_precision() != "highest" or torch.is_autocast_enabled("cuda")
            or torch.is_inference_mode_enabled()
        ):
            return module(x.float())
        return _InputProjection.apply(x, w, self._float(x))
