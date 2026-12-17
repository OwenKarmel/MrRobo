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
