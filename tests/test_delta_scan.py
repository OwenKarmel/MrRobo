import inspect
from types import SimpleNamespace

import pytest
import torch

from mrrobo.train.delta_scan import _ChunkRecurrence, torch_delta_scan, use_torch_scan


@pytest.mark.parametrize("mode", ["readout", "state", "both"])
def test_chunk_backward_finite_differences(mode):
    generator = torch.Generator().manual_seed(417)

    def sample(*shape):
        return torch.randn(*shape, generator=generator, dtype=torch.float64).requires_grad_()

    leading = (1, 2, 3)
    inputs = (
        sample(*leading, 2, 3),
        sample(*leading, 2, 4),
        sample(*leading, 2, 4),
        sample(*leading, 2, 2),
        sample(*leading, 1, 1),
        sample(*leading, 2, 4),
        sample(1, 2, 4, 3),
    )

    def evaluate(*args):
        y, final = _ChunkRecurrence.apply(*args)
        if mode == "readout":
            return y
        if mode == "state":
            return final
        return y, final

    assert torch.autograd.gradcheck(evaluate, inputs, fast_mode=True)


@pytest.mark.parametrize("length", [1, 64, 179])
@pytest.mark.parametrize("normalize", [True, False])
def test_scan_matches_transformers_reference(length, normalize):
    from transformers.models.qwen3_5 import modeling_qwen3_5 as qwen

    generator = torch.Generator().manual_seed(30)

    def normal(*shape):
        return torch.randn(*shape, generator=generator)

    common = (2, length, 3)
    data = [
        normal(*common, 8) * 0.1,
        normal(*common, 8) * 0.1,
        normal(*common, 12),
        -torch.sigmoid(normal(*common)),
        torch.sigmoid(normal(*common)),
        normal(2, 3, 8, 12),
    ]
    dout, dstate = normal(*common, 12), normal(2, 3, 8, 12)

    def evaluate(fn):
        args = [x.clone().requires_grad_(True) for x in data]
        y, state = fn(*args[:-1], initial_state=args[-1], output_final_state=True, use_qk_l2norm_in_kernel=normalize)
        return y, state, torch.autograd.grad((y, state), args, (dout, dstate))

    # Exercise Transformers' Python implementation even when FLA is installed.
    ref = inspect.unwrap(qwen.torch_chunk_gated_delta_rule)
    expected, final, grads = evaluate(ref)
    out, state, actual = evaluate(torch_delta_scan)
    torch.testing.assert_close(out, expected, atol=0, rtol=0)
    torch.testing.assert_close(state, final, atol=0, rtol=0)
    for a, b in zip(actual, grads, strict=True):
        torch.testing.assert_close(a, b)


def test_scan_is_scoped_and_rejects_packed_inputs():
    from transformers.models.qwen3_5 import modeling_qwen3_5 as qwen

    original = qwen.torch_chunk_gated_delta_rule
    model = SimpleNamespace(config=SimpleNamespace(model_type="qwen3_5"))
    with pytest.raises(ValueError, match="packed"), use_torch_scan(True, model):
        assert qwen.torch_chunk_gated_delta_rule is torch_delta_scan
        torch_delta_scan(None, None, None, None, None, cu_seqlens=torch.tensor([0, 1]))
    assert qwen.torch_chunk_gated_delta_rule is original
