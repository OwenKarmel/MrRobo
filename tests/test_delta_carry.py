"""Check the FP32 chunk recurrence and its first derivative with no tolerance."""

import pytest
import torch

from mrrobo.config import TrainConfig
from mrrobo.train.delta_scan import _ChunkRecurrence, torch_delta_scan, use_torch_scan


def test_carry_requires_scan():
    with pytest.raises(ValueError, match="requires train.torch_delta_scan"):
        TrainConfig(fused_delta_carry=True)
    with pytest.raises(ValueError, match="requires train.torch_delta_scan"), use_torch_scan(
        False, None, fused_carry=True,
    ):
        pass


def test_cpu_carry_falls_back():
    shape = (1, 1, 2, 4, 3)
    args = [torch.randn(shape) for _ in range(3)] + [
        torch.randn(1, 1, 2, 4, 4), torch.rand(1, 1, 2, 1, 1), torch.randn(shape), torch.randn(1, 1, 3, 3),
    ]
    for x in args:
        x.requires_grad_()

    def run(enabled):
        out, state = _ChunkRecurrence.apply(*args, enabled)
        return out, state, *torch.autograd.grad(out.sum() + state.sum(), args)

    for a, b in zip(run(True), run(False), strict=True):
        torch.testing.assert_close(a, b, atol=0, rtol=0)


ada = pytest.mark.skipif(
    not torch.version.cuda or not torch.cuda.is_available() or torch.cuda.get_device_capability() != (8, 9),
    reason="requires Ada CUDA",
)


@ada
@pytest.mark.parametrize(("n", "mode"), [(1, "both"), (63, "state"), (64, "readout"), (65, "both"),
                                         (313, "state"), (2189, "both"), (21889, "readout")])
def test_fused_forward_and_reverse_carry(n, mode, monkeypatch):
    from mrrobo.train import delta_carry

    generator = torch.Generator(device="cuda").manual_seed(92 + n)

    def draw(*shape, dtype=torch.bfloat16):
        return torch.randn(*shape, dtype=dtype, device="cuda", generator=generator)

    shape = (1, n, 32)
    q, k, v = (draw(*shape, 128) for _ in range(3))
    initial = draw(1, 32, 128, 128, dtype=torch.float32)
    g = -draw(*shape, dtype=torch.float32).sigmoid()
    inputs = tuple(x.requires_grad_() for x in (q, k, v, g, draw(*shape).sigmoid(), initial))
    grad = draw(*shape, 128)
    dlast = draw(1, 32, 128, 128, dtype=torch.float32).mT
    calls = []
    kernel = delta_carry.propagate

    def record(*a, **kw):
        calls.append("forward" if kw.get("values") is not None else "reverse")
        return kernel(*a, **kw)

    monkeypatch.setattr(delta_carry, "propagate", record)

    def run(enabled):
        out, last = torch_delta_scan(
            *inputs[:-1], initial_state=initial, output_final_state=True, use_qk_l2norm_in_kernel=True,
            fused_inputs=True, fused_carry=enabled,
        )
        if mode == "state":
            grads = torch.autograd.grad(last, inputs, dlast)
        elif mode == "readout":
            grads = torch.autograd.grad(out, inputs, grad)
        else:
            grads = torch.autograd.grad((out, last), inputs, (grad, dlast))
        return out.detach(), last.detach(), *grads

    ref = run(False)
    assert calls == []
    candidate = run(True)
    assert calls == ["forward", "reverse"]
    for a, b in zip(ref, candidate, strict=True):
        torch.testing.assert_close(a, b, atol=0, rtol=0)


@ada
def test_carry_requires_column_major_solver_outputs():
    from mrrobo.train.delta_carry import supports

    def buf(*shape):
        return torch.empty(shape, dtype=torch.float32, device="cuda")

    v = buf(1, 32, 5, 128, 64).mT
    k, g, state = buf(1, 32, 5, 64, 128), buf(1, 32, 5, 1, 1), buf(1, 32, 128, 128)
    assert supports(v, v, k, g, state)
    assert not supports(v.contiguous(), v, k, g, state)
    assert not supports(v, v, k, g.half(), state)
    assert not supports(v, v, k, g, state.mT)
