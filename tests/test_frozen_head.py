"""The frozen projection must reproduce the checkpointed loss and its input gradient."""

import pytest
import torch

from mrrobo.train.trainer import chunked_token_logprobs


def test_optional_head_keeps_trainable_cpu_weights():
    x = torch.randn(7, 8, requires_grad=True)
    w = torch.nn.Linear(8, 32)
    t = torch.arange(7)
    grad = torch.randn(7)

    def run(fused):
        y = chunked_token_logprobs(x, w, t, chunk=3, fused=fused)
        return y, *torch.autograd.grad(y, (x, w.weight, w.bias), grad)

    for ref, actual in zip(run(False), run(True), strict=True):
        torch.testing.assert_close(ref, actual, rtol=0, atol=0)


@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (8, 9),
    reason="requires an Ada GPU",
)
def test_qwen_head_exact_gradients_and_guards():
    from mrrobo.train.frozen_head import project

    gen = torch.Generator(device="cuda").manual_seed(195)
    x = torch.randn(513, 2560, device="cuda", dtype=torch.bfloat16, generator=gen)
    x[0] = 0
    x[1] *= 50
    x.requires_grad_()
    t = torch.randint(248320, (513,), device="cuda", generator=gen)
    t[0], t[-1] = 0, 248319
    w = torch.nn.Linear(2560, 248320, bias=False, device="cuda", dtype=torch.bfloat16).requires_grad_(False)
    grad = torch.randn(513, 2, device="cuda", generator=gen)[:, 1]
    ref = chunked_token_logprobs(x, w, t)
    got = project(x, w, t, 512)
    assert got is not None
    torch.testing.assert_close(ref, got, rtol=0, atol=0)
    torch.testing.assert_close(
        torch.autograd.grad(ref, x, grad)[0], torch.autograd.grad(got, x, grad)[0], rtol=0, atol=0,
    )
    with torch.no_grad():
        assert project(x, w, t, 512) is None
    with w.register_forward_hook(lambda *_: None):
        assert project(x, w, t, 512) is None
    assert project(x, w, t, 513) is None
    assert project(x, w, t.int(), 512) is None
    w.requires_grad_(True)
    assert project(x, w, t, 512) is None
