"""Exercise the rollout configuration without importing a CUDA backend."""

import asyncio
import sys
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from mrrobo.config import RunConfig, SamplingConfig, WorkersConfig
from mrrobo.proxy.sampler import make_sampler


@pytest.mark.parametrize("tokens", [-1, True, 1.5])
def test_invalid_lookup_tokens(tokens):
    with pytest.raises(ValueError, match="prompt_lookup_tokens"):
        SamplingConfig(prompt_lookup_tokens=tokens)


@pytest.mark.parametrize("backend", ["ngram", "ngram_gpu"])
def test_lookup_sampling_only_when_requested(monkeypatch, backend):
    fake_engine = SimpleNamespace(from_engine_args=lambda args: args)
    monkeypatch.setitem(sys.modules, "vllm", SimpleNamespace(AsyncEngineArgs=lambda **kw: kw))
    monkeypatch.setitem(sys.modules, "vllm.v1.engine.async_llm", SimpleNamespace(AsyncLLM=fake_engine))
    renderer = SimpleNamespace(image_pad_id=1, im_end_id=2)
    plain = make_sampler(RunConfig("test"), renderer)
    assert not plain.reuse_images
    assert "speculative_config" not in plain.engine
    assert "max_num_batched_tokens" not in plain.engine
    assert "kv_offloading_size" not in plain.engine
    cfg = RunConfig(
        "test",
        workers=WorkersConfig(rollout_lanes=4),
        sampling=SamplingConfig(
            prompt_lookup_tokens=4, max_num_seqs=16, max_num_batched_tokens=2048, prompt_lookup_backend=backend,
            kv_offload_gib=32,
        ),
    )
    lookup = make_sampler(cfg, renderer)
    assert lookup.reuse_images
    assert lookup.engine["enable_lora"] and lookup.engine["enable_sleep_mode"]
    assert lookup.engine["max_num_batched_tokens"] == 2048
    assert lookup.engine["max_num_seqs"] == 16
    assert lookup.engine["kv_offloading_size"] == 32
    assert lookup.engine["kv_offloading_backend"] == "native"
    assert lookup.engine["speculative_config"] == {
        "method": backend,
        "num_speculative_tokens": 4,
        "prompt_lookup_min": 2,
        "prompt_lookup_max": 8,
    }
    engine = SimpleNamespace(sleep=AsyncMock(), reset_prefix_cache=AsyncMock(return_value=False))
    lookup.engine = engine
    with pytest.raises(RuntimeError, match="prefix caches"):
        asyncio.run(lookup.sleep())
    engine.sleep.assert_not_awaited()
    engine.reset_prefix_cache.assert_awaited_once_with(reset_connector=True)
    engine.reset_prefix_cache.return_value = True
    asyncio.run(lookup.sleep())
    engine.sleep.assert_awaited_once_with(level=1)


@pytest.mark.parametrize("size", [-1, False, 0.1])
def test_invalid_host_cache_size(size):
    with pytest.raises(ValueError, match="kv_offload_gib"):
        SamplingConfig(kv_offload_gib=size)
