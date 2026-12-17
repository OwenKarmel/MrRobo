"""The adapter correction must be accumulated before adding the base."""

import pytest
import torch
from torch import nn

from mrrobo.config import TrainConfig
from mrrobo.train.memory import inplace_lora, offload_activations


def test_fused_projection_requires_inplace_lora():
    with pytest.raises(ValueError, match="requires train.inplace_lora"):
        TrainConfig(fused_lora_output=True)
    with pytest.raises(ValueError, match="requires train.inplace_lora"), inplace_lora(
        False, None, fused_output=True
    ):
        pass
    with pytest.raises(ValueError, match="requires train.inplace_lora"):
        TrainConfig(fused_lora_input=True)
    with pytest.raises(ValueError, match="requires train.inplace_lora"), inplace_lora(
        False, None, fused_input=True
    ):
        pass


cuda = pytest.mark.skipif(not torch.cuda.is_available() or not torch.version.cuda, reason="requires NVIDIA CUDA")


@cuda
@pytest.mark.parametrize("width", [32, 1024, 2560, 4096, 8192, 9216])
@pytest.mark.parametrize("length", [65, 255, 256, 4352])
def test_fused_rank32_matches_separate_projection(length, width):
    from mrrobo.train.lora_output import add_adapter

    gen = torch.Generator(device="cuda").manual_seed(937)
    projection = nn.Linear(32, width, device="cuda", bias=False, dtype=torch.float32)
    with torch.no_grad():
        projection.weight.normal_(0, 0.021, generator=gen)
    x = torch.randn(length, width, device="cuda", dtype=torch.bfloat16, generator=gen, requires_grad=True)
    a = torch.randn(1, length, 32, device="cuda", generator=gen, requires_grad=True)
    grad = torch.randn(1, length, width, device="cuda", dtype=torch.bfloat16, generator=gen)

    def run(fuse):
        base = x.clone().view(1, length, width)
        result = add_adapter(base, a, projection) if fuse else base.add_(projection(a))
        assert result.data_ptr() == base.data_ptr()
        return result.detach(), *torch.autograd.grad(result, (x, a, projection.weight), grad)

    for actual, expected in zip(run(True), run(False), strict=True):
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)


@cuda
@pytest.mark.parametrize("width", [2560, 4096, 9216])
@pytest.mark.parametrize("length", [255, 256, 511, 4352])
def test_adapter_input_and_both_gradients(length, width):
    from mrrobo.train.lora_input import AdapterInput

    gen = torch.Generator(device="cuda").manual_seed(973)
    layer = nn.Linear(width, 32, bias=False, device="cuda")
    x = torch.randn(1, length, width, device="cuda", dtype=torch.bfloat16, generator=gen, requires_grad=True)
    grad = torch.randn(1, length, 64, device="cuda", generator=gen)[..., ::2]

    def run(fused):
        result = AdapterInput()(x, layer) if fused else layer(x.float())
        return result.detach(), *torch.autograd.grad(result, (x, layer.weight), grad)

    for a, b in zip(run(True), run(False), strict=True):
        torch.testing.assert_close(a, b, rtol=0, atol=0)


@cuda
def test_adapter_input_invalidates_modified_sources_and_preserves_hooks():
    from mrrobo.train.lora_input import AdapterInput

    inputs = AdapterInput()
    layer = nn.Linear(2560, 32, bias=False, device="cuda")
    x = torch.zeros(1, 256, 2560, device="cuda", dtype=torch.bfloat16)
    assert inputs(x, layer).count_nonzero() == 0
    first = inputs.converted
    inputs(x, layer)
    assert first is not None and inputs.converted is first
    x.fill_(1)
    torch.testing.assert_close(inputs(x, layer), layer(x.float()), rtol=0, atol=0)
    assert inputs.converted is not first
    with layer.register_forward_hook(lambda *args: torch.ones_like(args[-1])):
        assert torch.all(inputs(x, layer) == 1)


@cuda
def test_fused_projection_keeps_lora_hooks():
    from mrrobo.train.lora_output import add_adapter

    layer = nn.Linear(32, 1024, device="cuda", bias=False)
    hook = layer.register_forward_hook(lambda *args: torch.ones_like(args[-1]))
    try:
        x = torch.zeros(1, 41, 1024, device="cuda", dtype=torch.bfloat16)
        a = torch.zeros(1, 41, 32, device="cuda")
        result = add_adapter(x, a, layer)
        torch.testing.assert_close(result, torch.ones_like(result), rtol=0, atol=0)
    finally:
        hook.remove()


@cuda
def test_checkpointed_adapter_recomputes_with_the_same_kernel(monkeypatch):
    pytest.importorskip("peft")
    from peft import LoraConfig, get_peft_model
    from torch.utils.checkpoint import checkpoint

    import mrrobo.train.lora_output as outputs

    model = get_peft_model(
        nn.Sequential(nn.Linear(2560, 8192, bias=False, device="cuda", dtype=torch.bfloat16)),
        LoraConfig(r=32, lora_alpha=32, target_modules=["0"], lora_dropout=0.0),
    )
    gen = torch.Generator(device="cuda").manual_seed(392)
    params = [p for p in model.parameters() if p.requires_grad]
    assert len(params) == 2
    with torch.no_grad():
        for p in params:
            p.normal_(0, 0.02, generator=gen)
    x = torch.randn(1, 4171, 2560, device="cuda", dtype=torch.bfloat16, requires_grad=True, generator=gen)
    g = torch.randn(1, 4171, 8192, device="cuda", dtype=torch.bfloat16, generator=gen)
    calls = []
    kernel = outputs._residual

    class Track:
        def __getitem__(self, grid):
            calls.append(grid)
            return kernel[grid]

    monkeypatch.setattr(outputs, "_residual", Track())

    def run(fused):
        with inplace_lora(True, model, fused_output=fused, fused_input=fused), offload_activations(True):
            out = checkpoint(model, x, use_reentrant=False)
            return out.detach(), *torch.autograd.grad(out, (x, *params), g)

    ref = run(False)
    assert not calls
    actual = run(True)
    assert len(calls) == 2
    for a, b in zip(actual, ref, strict=True):
        torch.testing.assert_close(a, b, rtol=0, atol=0)
