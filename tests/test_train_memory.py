import pytest
import torch
from torch import nn

from mrrobo.train.memory import inplace_lora, offload_activations


def test_inplace_adapter_values_gradients_and_restoration():
    lora = pytest.importorskip("peft.tuners.lora.layer")
    from peft import LoraConfig, get_peft_model

    model = get_peft_model(
        nn.Sequential(nn.Linear(19, 12, bias=False, dtype=torch.bfloat16)),
        LoraConfig(r=4, lora_alpha=4, target_modules=["0"], lora_dropout=0.0),
    )
    layer = next(m for m in model.modules() if type(m) is lora.Linear)
    generator = torch.Generator().manual_seed(5)
    with torch.no_grad():
        layer.lora_B["default"].weight.normal_(generator=generator)
    x = torch.randn(2, 83, 19, dtype=torch.bfloat16, generator=generator)
    dy = torch.randn(2, 83, 12, dtype=torch.bfloat16, generator=generator)

    def run():
        hidden = x.clone().requires_grad_(True)
        out = model(hidden)
        grad = torch.autograd.grad(out, (hidden, *(p for p in model.parameters() if p.requires_grad)), dy)
        return out, *grad

    original = run()
    with inplace_lora(True, model), offload_activations(True):
        assert "forward" in vars(layer)
        actual = run()
    assert "forward" not in vars(layer)
    for a, b in zip(actual, original, strict=True):
        torch.testing.assert_close(a, b, rtol=0, atol=0)
    layer.scaling["default"] = 2.0
    with inplace_lora(True, model):
        assert "forward" not in vars(layer)


def test_no_cuda_required_when_offload_disabled():
    with offload_activations(False):
        x = torch.tensor([1.0, 2.0], requires_grad=True)
        x.square().sum().backward()
    assert x.grad.tolist() == [2.0, 4.0]
