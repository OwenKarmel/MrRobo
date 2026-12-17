"""Limit temporary tensors in long-context LoRA training."""

from __future__ import annotations

from contextlib import contextmanager
from functools import wraps

import torch
from torch import nn


@contextmanager
def frozen_qwen_layers(enabled, model):
    """Use the same kernels in the forward pass and checkpoint recomputation.

    This context belongs to a single synchronous trainer. The global convolution
    function is restored before another model can run in the same process.
    """
    if not enabled or not torch.version.cuda or not torch.cuda.is_available():
        yield
        return
    if model.config.model_type != "qwen3_5":
        raise ValueError("train.fused_qwen_layers requires Qwen3.5")
    from transformers.models.qwen3_5 import modeling_qwen3_5 as qwen

    from mrrobo.train.qwen_layers import conv_forward, mlp_forward, norm_forward

    original = qwen.causal_conv1d_fn
    changed = []
    try:
        qwen.causal_conv1d_fn = conv_forward(original)
        for layer in model.modules():
            if "forward" in vars(layer):
                continue
            if type(layer) is qwen.Qwen3_5MLP and layer.intermediate_size == 9216:
                layer.forward = mlp_forward(layer)
                changed.append(layer)
                continue
            gated = type(layer) is qwen.Qwen3_5RMSNormGated
            if not gated and type(layer) is not qwen.Qwen3_5RMSNorm:
                continue
            widths = (128,) if gated else (256, 2560)
            if layer.weight.numel() in widths and not layer.weight.requires_grad:
                layer.forward = norm_forward(layer, gated)
                changed.append(layer)
        yield
    finally:
        qwen.causal_conv1d_fn = original
        for layer in changed:
            del layer.forward


def _projection(layer, name, original, fused_output, inputs=None):
    """Keep both LoRA matmuls in FP32. Round the sum once when writing the BF16 output."""

    @wraps(original)
    def forward(x, *args, **kwargs):
        if (
            args
            or kwargs
            or x.dtype != torch.bfloat16
            or torch.is_autocast_enabled(x.device.type)
            or layer.disable_adapters
            or layer.merged
            or layer.active_adapters != [name]
        ):
            return original(x, *args, **kwargs)
        projection = layer.base_layer(x)
        first = layer.lora_A[name]
        hidden = first(x.float()) if inputs is None else inputs(x, first)
        if fused_output and projection.is_cuda and torch.version.cuda:
            from mrrobo.train.lora_output import add_adapter

            return add_adapter(projection, hidden, layer.lora_B[name])
        residual = layer.lora_B[name](hidden)
        # nn.Linear returns fresh storage. add_ promotes the operands to float
        # for arithmetic and writes directly into that storage.
        return projection.add_(residual)

    return forward


@contextmanager
def inplace_lora(enabled, model, *, fused_output=False, fused_input=False):
    """Scope the optimization to plain, unit-scale projections of this particular model."""
    if not enabled:
        if fused_output:
            raise ValueError("train.fused_lora_output requires train.inplace_lora")
        if fused_input:
            raise ValueError("train.fused_lora_input requires train.inplace_lora")
        yield
        return
    from peft.tuners.lora.layer import Linear

    inputs = None
    if fused_input and torch.version.cuda and torch.cuda.is_available():
        from mrrobo.train.lora_input import AdapterInput

        inputs = AdapterInput()
    changed = []
    try:
        for layer in model.modules():
            if type(layer) is not Linear or "forward" in vars(layer) or len(layer.active_adapters) != 1:
                continue
            name = layer.active_adapters[0]
            if (
                name not in layer.lora_A
                or name in layer.lora_variant
                or layer.scaling[name] != 1.0
                or not isinstance(layer.lora_dropout[name], nn.Identity)
                or type(layer.base_layer) is not nn.Linear
                or layer.base_layer.weight.dtype != torch.bfloat16
                or layer.base_layer._forward_hooks
                or layer.base_layer._backward_hooks
                or layer.lora_A[name].weight.dtype != torch.float32
                or layer.lora_B[name].weight.dtype != torch.float32
            ):
                continue
            layer.forward = _projection(layer, name, layer.forward, fused_output, inputs)
            changed.append(layer)
        yield
    finally:
        for layer in changed:
            del layer.forward


@contextmanager
def offload_activations(enabled):
    """Keep large single-episode checkpoints in host memory. No compression or dtype conversions."""
    if not enabled:
        yield
        return

    def pack(tensor):
        if (
            tensor.is_cuda
            and tensor.requires_grad
            and tensor.ndim == 3
            and tensor.shape[0] == 1
            and tensor.shape[-1] >= 1024
            and tensor.nbytes >= 16 * 1024**2
            and tensor.is_contiguous()
        ):
            host = torch.empty_like(tensor, device="cpu", pin_memory=True)
            host.copy_(tensor, non_blocking=True)
            return tensor.device, host
        return tensor.detach()

    def unpack(saved):
        if isinstance(saved, tuple):
            device, host = saved
            return host.to(device, non_blocking=True)
        return saved

    with torch.autograd.graph.saved_tensors_hooks(pack, unpack):
        yield
