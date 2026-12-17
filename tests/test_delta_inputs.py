"""Differential tests for optional Triton input fusion on an Ada learner."""

import pytest
import torch

from mrrobo.config import TrainConfig
from mrrobo.train.delta_scan import torch_delta_scan, use_torch_scan


def test_fused_inputs_require_the_fp32_scan():
    with pytest.raises(ValueError, match="requires train.torch_delta_scan"):
        TrainConfig(fused_delta_inputs=True)
    with pytest.raises(ValueError, match="requires train.torch_delta_scan"), use_torch_scan(
        False, None, fused_inputs=True
    ):
        pass


@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (8, 9),
    reason="requires an Ada GPU",
)
@pytest.mark.parametrize("decay", [0.0, 0.001, 1.0, 128.0])
def test_weighted_gram_matrices_and_decay_gradient(decay):
    from mrrobo.train.delta_weights import apply_decay

    gen = torch.Generator(device="cuda").manual_seed(772)
    c = (-torch.rand(1, 32, 7, 64, generator=gen, device="cuda") * decay).cumsum(-1).requires_grad_()
    left, right = (torch.randn(*c.shape, 64, device="cuda", generator=gen, requires_grad=True) for _ in range(2))
    incoming = (torch.randn_like(left).mT, torch.randn_like(right))
    upper = torch.ones(64, 64, device="cuda", dtype=torch.bool).triu(1)
    scale = (c[..., None] - c.unsqueeze(-2)).masked_fill(upper, float("-inf")).exp()
    ref = (left * scale, right * scale)
    got = apply_decay(c, left, right)
    for a, b in zip(ref, got, strict=True):
        torch.testing.assert_close(a, b, rtol=0, atol=0)
    ref_grad, got_grad = (torch.autograd.grad(pair, (c, left, right), incoming) for pair in (ref, got))
    for a, b in zip(ref_grad, got_grad, strict=True):
        torch.testing.assert_close(a, b, rtol=0, atol=0)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("length", [1, 63, 64, 65, 317, 2189])
def test_fused_inputs_and_backward(length):
    from mrrobo.train.delta_inputs import prepare

    gen = torch.Generator(device="cuda").manual_seed(length)
    shape = (1, length, 32)

    def rand(*dims, dtype=torch.bfloat16):
        return torch.randn(*dims, device="cuda", dtype=dtype, generator=gen)

    q = rand(*shape, 128)
    k = rand(*shape, 128)
    # The conv1d fallback transposes the value projection.
    v = rand(1, 32 * 128, length).transpose(1, 2).reshape(*shape, 128)
    q[:, 0, 0] = 0.0
    k[:, 0, 1] *= 1e-4
    beta = rand(*shape).sigmoid()
    g = -rand(*shape, dtype=torch.float32).sigmoid()
    args = tuple(x.requires_grad_() for x in (q, k, v, g, beta))
    grad = rand(*shape, 128)
    dlast = rand(1, 32, 128, 128, dtype=torch.float32)

    def evaluate(fused):
        result = torch_delta_scan(
            *args, use_qk_l2norm_in_kernel=True, output_final_state=True, fused_inputs=fused
        )
        return *result, *torch.autograd.grad(result, args, (grad, dlast))

    for ref, got in zip(evaluate(False), evaluate(True), strict=True):
        torch.testing.assert_close(ref, got, rtol=0, atol=0)
    with pytest.raises(ValueError, match="BF16"):
        prepare(q, k, v, beta.float())
    with pytest.raises(ValueError, match="32 heads"):
        prepare(q[:, :, :1], k, v, beta)
