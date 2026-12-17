"""Exercise the rollout configuration without importing a CUDA backend."""

import asyncio
import json
import sys
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest

from mrrobo.config import RunConfig, SamplingConfig, WorkersConfig
from mrrobo.proxy.sampler import make_sampler


@pytest.mark.parametrize("px", [False, -2, 0, 256.5])
def test_bad_image_profile(px):
    with pytest.raises(ValueError, match="image_profile_px"):
        SamplingConfig(image_profile_px=px)


@pytest.mark.parametrize("px, flag", [(None, True), (512, True), (256, "true")])
def test_graph_budgets_only_for_fixed_droid_camera(px, flag):
    with pytest.raises(ValueError, match="image_encoder_graphs"):
        SamplingConfig(image_profile_px=px, image_encoder_graphs=flag)


@pytest.mark.parametrize("graphs", [False, True])
def test_image_profile_preserves_camera_and_history(monkeypatch, graphs):
    from PIL import Image

    originals = [Image.new("RGB", (256, 256), (i, 0, 0)) for i in range(3)]
    seen = []

    async def generate(prompt, *args, **kwargs):
        seen.append(prompt["multi_modal_data"]["image"])
        completion = SimpleNamespace(
            token_ids=[3], logprobs=[{3: SimpleNamespace(logprob=-0.2)}], finish_reason="stop",
        )
        yield SimpleNamespace(prompt_token_ids=[7], outputs=[completion], num_cached_tokens=0)

    fake = SimpleNamespace(from_engine_args=lambda kwargs: SimpleNamespace(options=kwargs, generate=generate))
    monkeypatch.setitem(sys.modules, "vllm", SimpleNamespace(AsyncEngineArgs=dict, SamplingParams=dict))
    monkeypatch.setitem(sys.modules, "vllm.inputs", SimpleNamespace(TokensPrompt=dict))
    monkeypatch.setitem(sys.modules, "vllm.sampling_params", SimpleNamespace(RequestOutputKind=SimpleNamespace(FINAL_ONLY=1)))
    monkeypatch.setitem(sys.modules, "vllm.v1.engine.async_llm", SimpleNamespace(AsyncLLM=fake))
    renderer = SimpleNamespace(image_pad_id=4, im_end_id=5)
    cfg = RunConfig("test", workers=WorkersConfig(rollout_lanes=8), sampling=SamplingConfig(
        max_images=104, image_profile_px=256, image_encoder_graphs=graphs,
    ))
    sampler = make_sampler(cfg, renderer)
    assert sampler.engine.options["limit_mm_per_prompt"] == {
        "image": {"count": 104, "width": 256, "height": 256}, "video": 0,
    }
    if graphs:
        opts = sampler.engine.options["compilation_config"]
        assert opts["cudagraph_mm_encoder"] and opts["encoder_cudagraph_max_vision_items_per_batch"] == 32
        assert max(opts["encoder_cudagraph_token_budgets"]) == 32 * 64
    else:
        assert "compilation_config" not in sampler.engine.options
    asyncio.run(sampler.sample([7], originals, max_tokens=8, temperature=1.0))
    assert len(seen) == 1 and seen[0] is originals
    with pytest.raises(ValueError, match="image_profile_px"):
        asyncio.run(sampler.sample([7], originals + [Image.new("RGB", (257, 256))], max_tokens=8, temperature=1.0))
    assert len(seen) == 1
    plain = make_sampler(RunConfig("plain"), renderer)
    assert plain.engine.options["limit_mm_per_prompt"] == {"image": 40, "video": 0}


@pytest.mark.parametrize("gib", [0, 32])
def test_engine_exit_gives_pinned_region_time_to_unmap(monkeypatch, gib):
    engine = SimpleNamespace(shutdown=Mock())
    fake = SimpleNamespace(from_engine_args=lambda args: engine)
    monkeypatch.setitem(sys.modules, "vllm", SimpleNamespace(AsyncEngineArgs=dict))
    monkeypatch.setitem(sys.modules, "vllm.v1.engine.async_llm", SimpleNamespace(AsyncLLM=fake))
    cfg = RunConfig("test", sampling=SamplingConfig(kv_offload_gib=gib))
    sampler = make_sampler(cfg, SimpleNamespace(image_pad_id=1, im_end_id=2))
    sampler.shutdown()
    engine.shutdown.assert_called_once_with(**({"timeout": 30.0} if gib else {}))


@pytest.mark.parametrize("backend", ["table", "table_local"])
def test_table_uses_the_v2_gpu_verifier(monkeypatch, tmp_path, backend):
    fake = SimpleNamespace(from_engine_args=lambda args: args)
    monkeypatch.setitem(sys.modules, "vllm", SimpleNamespace(AsyncEngineArgs=dict))
    monkeypatch.setitem(sys.modules, "vllm.v1.engine.async_llm", SimpleNamespace(AsyncLLM=fake))
    path = tmp_path / "table.jsonl"
    cfg = RunConfig("test", sampling=SamplingConfig(
        prompt_lookup_tokens=10, prompt_lookup_backend=backend, prompt_lookup_table=str(path)
    ))
    path.write_text(json.dumps({"model": cfg.model.base_model, "revision": cfg.model.revision}))
    sampler = make_sampler(cfg, SimpleNamespace(image_pad_id=1, im_end_id=2))
    assert sampler.engine["worker_cls"] == "mrrobo.proxy.draft_worker.DraftWorker"
    assert sampler.engine["additional_config"]["mrrobo_lookup_table"] == str(path)
    assert sampler.engine["additional_config"].get("mrrobo_local_drafts", False) == (backend == "table_local")
    assert sampler.engine["speculative_config"] == {
        "method": "ngram_gpu", "num_speculative_tokens": 10, "prompt_lookup_min": 2, "prompt_lookup_max": 8,
    }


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


@pytest.mark.parametrize("host,interval", [(0, 64), (8, 0), (8, -1), (8, 2.5), (8, True)])
def test_partial_prefix_requires_host_space_and_a_positive_integer(host, interval):
    with pytest.raises(ValueError, match="kv_prefix_tokens"):
        SamplingConfig(kv_offload_gib=host, kv_prefix_tokens=interval)


def test_partial_prefix_drains_both_pools_before_sleep(monkeypatch):
    builder = SimpleNamespace(from_engine_args=lambda args: args)
    monkeypatch.setitem(sys.modules, "vllm", SimpleNamespace(AsyncEngineArgs=dict))
    monkeypatch.setitem(sys.modules, "vllm.config", SimpleNamespace(KVTransferConfig=dict))
    monkeypatch.setitem(sys.modules, "vllm.v1.engine.async_llm", SimpleNamespace(AsyncLLM=builder))
    config = RunConfig("test", sampling=SamplingConfig(kv_offload_gib=32, kv_prefix_tokens=64))
    sampler = make_sampler(config, SimpleNamespace(image_pad_id=1, im_end_id=2))
    assert sampler.engine["prefix_match_unit"] == 64
    assert "kv_offloading_size" not in sampler.engine
    assert sampler.engine["kv_transfer_config"] == {
        "kv_connector": "SimpleCPUOffloadConnector",
        "kv_role": "kv_both",
        "kv_connector_extra_config": {"cpu_bytes_to_use": 32 << 30},
    }
    reset = AsyncMock(side_effect=[False, True])
    engine = SimpleNamespace(sleep=AsyncMock(), reset_prefix_cache=reset)
    sampler.engine = engine
    monkeypatch.setattr(asyncio, "sleep", AsyncMock())
    asyncio.run(sampler.sleep())
    assert reset.await_count == 2
    assert all(c.kwargs == {"reset_connector": True} for c in reset.await_args_list)
    engine.sleep.assert_awaited_once_with(level=1)
    engine.sleep.reset_mock()
    engine.reset_prefix_cache = AsyncMock(return_value=False)
    with pytest.raises(RuntimeError, match="prefix caches"):
        asyncio.run(sampler.sleep())
    engine.sleep.assert_not_awaited()


@pytest.mark.parametrize("retry", ["finite", "cached", "nan"])
def test_nonfinite_samples_cannot_enter_an_episode(monkeypatch, retry):
    calls = []

    async def generate(prompt, params, request_id, lora_request):
        calls.append((prompt, params, request_id, lora_request))
        valid = len(calls) == 2 and retry == "finite"
        value = -0.5 if valid else float("nan")
        token = len(calls)
        completion = SimpleNamespace(
            token_ids=[token], logprobs=[{token: SimpleNamespace(logprob=value)}], finish_reason="stop"
        )
        yield SimpleNamespace(
            prompt_token_ids=[7, 9], outputs=[completion],
            num_cached_tokens=int(len(calls) == 1 or retry == "cached"),
        )

    fake = SimpleNamespace(from_engine_args=lambda args: SimpleNamespace(generate=generate))
    monkeypatch.setitem(sys.modules, "vllm", SimpleNamespace(AsyncEngineArgs=dict, SamplingParams=dict))
    monkeypatch.setitem(sys.modules, "vllm.inputs", SimpleNamespace(TokensPrompt=dict))
    monkeypatch.setitem(sys.modules, "vllm.sampling_params", SimpleNamespace(RequestOutputKind=object))
    monkeypatch.setitem(sys.modules, "vllm.v1.engine.async_llm", SimpleNamespace(AsyncLLM=fake))
    sampler = make_sampler(RunConfig("test"), SimpleNamespace(image_pad_id=4, im_end_id=5))
    sampler._lora = object()
    request = sampler.sample([7, 9], [], max_tokens=16, temperature=1.0)
    if retry == "finite":
        result = asyncio.run(request)
        assert result.token_ids == [2] and result.logprobs == [-0.5]
    else:
        with pytest.raises(FloatingPointError if retry == "nan" else RuntimeError):
            asyncio.run(request)
    assert len(calls) == 2 and sampler.cache_retries == 1
    first, second = calls
    assert "cache_salt" not in first[0] and second[0].pop("cache_salt")
    assert second[1].pop("skip_reading_prefix_cache") is True
    assert first[:2] == second[:2]
    assert first[2] != second[2] and first[3] is second[3] is sampler._lora


def test_prefix_reuse_is_limited_to_one_adapter_and_episode(monkeypatch):
    calls = []

    async def generate(prompt, params, request_id, lora_request):
        calls.append(prompt["cache_salt"])
        completion = SimpleNamespace(
            token_ids=[3], logprobs=[{3: SimpleNamespace(logprob=-0.2)}], finish_reason="stop"
        )
        yield SimpleNamespace(prompt_token_ids=prompt["prompt_token_ids"], outputs=[completion], num_cached_tokens=0)

    fake = SimpleNamespace(from_engine_args=lambda args: SimpleNamespace(generate=generate))
    monkeypatch.setitem(sys.modules, "vllm", SimpleNamespace(AsyncEngineArgs=dict, SamplingParams=dict))
    monkeypatch.setitem(sys.modules, "vllm.inputs", SimpleNamespace(TokensPrompt=dict))
    monkeypatch.setitem(sys.modules, "vllm.sampling_params", SimpleNamespace(RequestOutputKind=object))
    monkeypatch.setitem(sys.modules, "vllm.v1.engine.async_llm", SimpleNamespace(AsyncLLM=fake))
    cfg = RunConfig("test", sampling=SamplingConfig(prompt_lookup_tokens=4))
    sampler = make_sampler(cfg, SimpleNamespace(image_pad_id=4, im_end_id=5))
    for name, ep, ids in [("A", "x", [7]), ("A", "y", [7]), ("A", "x", [7, 9]), ("B", "x", [7])]:
        sampler.adapter_name = name
        asyncio.run(sampler.sample(ids, [], max_tokens=16, temperature=1.0, episode_key=ep))
    assert calls[0] == calls[2]
    assert len(set(calls)) == 3
    assert sampler.cache_retries == 0


def test_reuse_recomputed_prefix_only_in_the_recovered_episode():
    from mrrobo.proxy.sampler import LocalVLLMSampler, SampleResult

    sampler = LocalVLLMSampler.__new__(LocalVLLMSampler)
    sampler.isolate_prefixes = True
    sampler.adapter_name = "A"
    sampler._recovered_prefixes = {}
    sampler.cache_retries = 0
    calls = []

    async def generate(prompt, images, max_tokens, temperature, fresh, salt):
        calls.append((fresh, salt))
        return SampleResult([1], [float("nan") if len(calls) == 2 else -0.2], "stop")

    sampler._generate = generate
    for ep in ["peer", "bad", "bad", "peer"]:
        asyncio.run(sampler.sample([7], [], max_tokens=8, temperature=1.0, episode_key=ep))
    assert sampler.cache_retries == 1
    assert [fresh for fresh, _ in calls] == [False, False, True, False, False]
    assert calls[0] == calls[4]
    assert calls[2][1] == calls[3][1]
    assert len({salt for _, salt in calls}) == 3
