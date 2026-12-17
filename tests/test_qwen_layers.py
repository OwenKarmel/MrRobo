"""Exact forward and input-gradient checks for the optional Qwen3.5 training kernels."""

from types import SimpleNamespace

import pytest
import torch

from mrrobo.config import TrainConfig
from mrrobo.train.memory import frozen_qwen_layers


def test_frozen_layers_are_opt_in():
    assert not TrainConfig().fused_qwen_layers
    with frozen_qwen_layers(False, None):
        pass


ada = pytest.mark.skipif(
    not torch.version.cuda or not torch.cuda.is_available() or torch.cuda.get_device_capability() != (8, 9),
    reason="requires Ada CUDA",
)


def compare(original, fused, inputs, grad, kind):
    result = original(*inputs)
    expected = torch.autograd.grad(result, inputs, grad)
    actual = fused(*inputs)
    # Do not silently test a pair of identical fallback calls.
    assert kind in type(actual.grad_fn).__name__
    backward = torch.autograd.grad(actual, inputs, grad)
    for ref, got in zip((result, *expected), (actual, *backward), strict=True):
        torch.testing.assert_close(ref, got, rtol=0, atol=0)


@ada
@pytest.mark.parametrize("length", [256, 259, 4097, 21889])
@pytest.mark.parametrize("gated", [True, False])
def test_frozen_norms_and_gate(gated, length):
    from transformers.models.qwen3_5 import modeling_qwen3_5 as q

    from mrrobo.train.qwen_layers import norm_forward

    rand = torch.Generator(device="cuda").manual_seed(43 + length)
    d = 128 if gated else 2560
    shape = (length * 32 - 1, d) if gated else (1, length, d)
    cls = q.Qwen3_5RMSNormGated if gated else q.Qwen3_5RMSNorm
    layer = cls(d, eps=1e-6).to("cuda", torch.bfloat16).requires_grad_(False)
    layer.weight.normal_(std=0.5, generator=rand)
    x = torch.randn(shape, device="cuda", dtype=torch.bfloat16, generator=rand)
    rows = x.view(-1, d)
    rows[:4].zero_()
    rows[5::7] *= 0.0001
    rows[7::11] *= 100
    grad = torch.randn(shape, device="cuda", dtype=torch.bfloat16, generator=rand)
    inputs = (x.requires_grad_(),)
    if gated:
        a = torch.randn(shape, device="cuda", dtype=torch.bfloat16, generator=rand)
        a[::4] *= 6.0
        inputs += (a.requires_grad_(),)
    compare(layer, norm_forward(layer, gated), inputs, grad, "_Gate" if gated else "_RMS")


@ada
@pytest.mark.parametrize("length", [1, 256, 257, 8851, 21889])
@pytest.mark.parametrize("heads,stride", [(4, 256), (16, 512)])
def test_keys_and_strided_queries(heads, stride, length):
    from transformers.models.qwen3_5 import modeling_qwen3_5 as q

    from mrrobo.train.qwen_layers import norm_forward

    gen = torch.Generator(device="cuda").manual_seed(65 + length)
    layer = q.Qwen3_5RMSNorm(256, eps=1e-6).to("cuda", torch.bfloat16).requires_grad_(False)
    layer.weight.normal_(std=0.3, generator=gen)
    source = torch.randn((1, length, heads, stride), device="cuda", dtype=torch.bfloat16, generator=gen)
    source[:, ::9, 0].zero_()
    source[:, ::7, 1].mul_(0.001)
    x = source[..., :256].requires_grad_()
    grad = torch.randn((1, heads, length, 256), device="cuda", dtype=torch.bfloat16, generator=gen)
    compare(layer, norm_forward(layer, False), (x,), grad.transpose(1, 2), "_HeadNorm")


@ada
@pytest.mark.parametrize("length", [1, 259, 4097, 21889])
def test_mlp_keeps_bfloat_rounding_and_both_gradients(length):
    from torch.nn import functional as F

    from mrrobo.train.qwen_layers import _SwiGLU

    rng = torch.Generator(device="cuda").manual_seed(59 + length)
    shape = (1, length, 9216)
    gate, up, grad = [torch.randn(shape, device="cuda", dtype=torch.bfloat16, generator=rng) for _ in range(3)]
    gate[:, ::3].mul_(12.)
    up[:, ::5].mul_(0.002)
    inputs = (gate.requires_grad_(), up.requires_grad_())
    compare(lambda g, u: F.silu(g) * u, _SwiGLU.apply, inputs, grad, "_SwiGLU")


@ada
def test_mlp_preserves_activation_hooks_and_trainable_projections():
    from transformers.models.qwen3_5 import modeling_qwen3_5 as q

    from mrrobo.train.qwen_layers import mlp_forward

    cfg = SimpleNamespace(hidden_size=256, hidden_act="silu")
    module = q.Qwen3_5MLP(cfg, 9216).to("cuda", torch.bfloat16)
    x = torch.randn((1, 34, 256), device="cuda", dtype=torch.bfloat16, requires_grad=True)
    grad = torch.randn_like(x)
    fused = mlp_forward(module)
    a, b = module(x), fused(x)
    inputs = (x, *module.parameters())
    torch.testing.assert_close(a, b, rtol=0, atol=0)
    da, db = (torch.autograd.grad(y, inputs, grad) for y in (a, b))
    for actual, expected in zip(da, db, strict=True):
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    with module.act_fn.register_forward_hook(lambda *args: torch.zeros_like(args[-1])):
        assert fused(x).count_nonzero() == 0


@ada
@pytest.mark.parametrize("n", [256, 263, 4097, 21889])
def test_causal_conv_and_silu(n):
    from transformers.models.qwen3_5.modeling_qwen3_5 import causal_conv1d_fn

    from mrrobo.train.qwen_layers import conv_forward

    rng = torch.Generator(device="cuda").manual_seed(83 + n)

    def draw(*shape):
        return torch.randn(*shape, dtype=torch.bfloat16, generator=rng, device="cuda")

    w = draw(8192, 4)
    x = draw(1, n, 8192).transpose(1, 2).requires_grad_()
    # Upstream gradients can have a different physical order.
    grad = draw(1, 8192, n)
    compare(
        lambda z: causal_conv1d_fn(z, w, None, activation="silu"),
        lambda z: conv_forward(causal_conv1d_fn)(z, w, None, activation="silu", use_cache=False),
        (x,), grad, "_CausalConv",
    )


@ada
def test_fallback_and_restoration():
    from transformers.models.qwen3_5 import modeling_qwen3_5 as q

    from mrrobo.train.qwen_layers import conv_forward, norm_forward

    trainable = q.Qwen3_5RMSNorm(2560, eps=1e-6)
    frozen = q.Qwen3_5RMSNormGated(128, eps=1e-6).requires_grad_(False)
    model = torch.nn.ModuleList([trainable, frozen]).to("cuda", torch.bfloat16)
    model.config = SimpleNamespace(model_type="qwen3_5")
    original = q.causal_conv1d_fn
    with pytest.raises(RuntimeError, match="interrupted"), frozen_qwen_layers(True, model):
        assert q.causal_conv1d_fn is not original
        assert "forward" in vars(frozen) and "forward" not in vars(trainable)
        raise RuntimeError("interrupted")
    assert q.causal_conv1d_fn is original and "forward" not in vars(frozen)
    x = torch.ones(1, 256, 2560, device="cuda", dtype=torch.bfloat16)
    norm_forward(trainable, False)(x).sum().backward()
    assert trainable.weight.grad is not None
    sentinel = object()
    invoke = conv_forward(lambda *args, **kwargs: sentinel)
    x = torch.ones(1, 256, 8192, device="cuda", dtype=torch.bfloat16).transpose(1, 2)
    w = torch.ones(8192, 4, device="cuda", dtype=x.dtype)
    assert invoke(x, w, activation="silu", seq_idx=1) is sentinel
    assert invoke(x, w, activation="silu", use_cache=True) is sentinel
    assert invoke(x, w, activation="relu") is sentinel
    assert invoke(x.contiguous(), w, activation="silu") is sentinel
    assert invoke(x, w.requires_grad_(), activation="silu") is sentinel
