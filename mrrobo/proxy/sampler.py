"""Samplers behind the proxy. ``policy_backend: local`` = vLLM in-process on the learner GPU.

The Tinker sampler (``policy_backend: tinker``) is intentionally not implemented yet; it would
implement the same :class:`Sampler` protocol, so nothing else changes.
"""

from __future__ import annotations

import asyncio
import hashlib
import itertools
import logging
import math
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

from PIL import Image

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class SampleResult:
    token_ids: list[int]
    logprobs: list[float]
    finish_reason: str
    cached_prompt_tokens: int = 0


class Sampler(Protocol):
    adapter_name: str | None

    async def sample(
        self, prompt_ids: list[int], images: list[Image.Image], *, max_tokens: int, temperature: float,
        episode_key: str | None = None,
    ) -> SampleResult: ...

    async def load_adapter(self, name: str, path: str) -> None: ...

    async def sleep(self) -> None: ...

    async def wake(self) -> None: ...


def collapse_image_pads(token_ids: list[int], image_pad_id: int) -> list[int]:
    """One ``<|image_pad|>`` per image, as vLLM expects before it expands placeholders itself."""
    out: list[int] = []
    for tok in token_ids:
        if tok == image_pad_id and out and out[-1] == image_pad_id:
            continue
        out.append(tok)
    return out


def image_key(image: Image.Image) -> str:
    """Cache a pixel-derived vLLM key on each immutable decoded RGB episode frame."""
    key = getattr(image, "_mrrobo_vllm_key", None)
    if key is None:
        if image.mode != "RGB":
            raise ValueError("Expected a decoded RGB frame")
        digest = hashlib.sha256(image.tobytes()).hexdigest()
        key = f"mrrobo-rgb-{image.width}x{image.height}-{digest}"
        image._mrrobo_vllm_key = key
    return key


class LocalVLLMSampler:
    """vLLM ``AsyncLLM`` with runtime LoRA loading and sleep mode."""

    def __init__(
        self,
        model: str,
        revision: str,
        *,
        image_pad_id: int,
        stop_token_ids: list[int],
        max_model_len: int,
        max_lora_rank: int,
        gpu_memory_utilization: float = 0.55,
        max_images: int = 40,
        max_num_seqs: int | None = None,
        reuse_images: bool = False,
        prompt_lookup_tokens: int = 0,
        prompt_lookup_backend: str = "ngram",
        prompt_lookup_table: str | None = None,
        max_num_batched_tokens: int | None = None,
        kv_offload_gib: int = 0,
        kv_prefix_tokens: int | None = None,
        image_profile_px: int | None = None,
        image_encoder_graphs: bool = False,
    ):
        from vllm import AsyncEngineArgs
        from vllm.v1.engine.async_llm import AsyncLLM

        options: dict[str, Any] = {}
        if max_num_seqs is not None:
            options["max_num_seqs"] = max_num_seqs
        if max_num_batched_tokens is not None:
            options["max_num_batched_tokens"] = max_num_batched_tokens
        self.offloading = kv_offload_gib > 0
        self.partial_prefixes = kv_prefix_tokens is not None
        if self.partial_prefixes:
            from vllm.config import KVTransferConfig

            if not self.offloading:
                raise ValueError("Partial prefix matching requires host cache space")
            # Set this on the engine. Do not change global connector settings
            # for other vLLM instances. Qwen's recurrent and attention blocks
            # must both support the selected interval.
            options["prefix_match_unit"] = kv_prefix_tokens
            options["kv_transfer_config"] = KVTransferConfig(
                kv_connector="SimpleCPUOffloadConnector",
                kv_role="kv_both",
                kv_connector_extra_config={"cpu_bytes_to_use": kv_offload_gib << 30},
            )
        elif self.offloading:
            options.update(kv_offloading_size=kv_offload_gib, kv_offloading_backend="native")
        if prompt_lookup_tokens and prompt_lookup_backend in ("table", "table_local"):
            from mrrobo.proxy.draft import check_table

            if not prompt_lookup_table:
                raise ValueError("Missing prompt_lookup_table")
            path = Path(prompt_lookup_table).expanduser().resolve()
            check_table(path, model, revision)
            options["additional_config"] = {"mrrobo_lookup_table": str(path)}
            if prompt_lookup_backend == "table_local":
                options["additional_config"]["mrrobo_local_drafts"] = True
            # Keep the V2 GPU verifier and recurrent state updates. The
            # custom_class proposer forces a different model runner.
            options["worker_cls"] = "mrrobo.proxy.draft_worker.DraftWorker"
            options["speculative_config"] = {
                "method": "ngram_gpu",
                "num_speculative_tokens": prompt_lookup_tokens,
                "prompt_lookup_min": 2,
                "prompt_lookup_max": 8,
            }
        elif prompt_lookup_tokens:
            # Reuse repeated spans of the tool-call syntax. The active LoRA policy
            # verifies every draft, and supplies the log probabilities for GRPO.
            options["speculative_config"] = {
                "method": prompt_lookup_backend,
                "num_speculative_tokens": prompt_lookup_tokens,
                "prompt_lookup_min": 2,
                "prompt_lookup_max": 8,
            }
        image_limit: int | dict[str, int] = max_images
        if image_encoder_graphs:
            # Qwen3.5 produces 64 vision tokens per 256 px frame. vLLM
            # groups the uncached frames for the current iteration. This
            # limit applies to a forward pass, not to the episode history.
            options["compilation_config"] = {
                "cudagraph_mm_encoder": True,
                "encoder_cudagraph_token_budgets": [64, 128, 192, 256, 384, 512, 768, 1024, 2048],
                "encoder_cudagraph_max_vision_items_per_batch": 32,
            }
        self.image_profile_px = image_profile_px
        if image_profile_px is not None:
            # Dummy inputs for memory profiling only. Do not resize policy
            # images, change the processor or shorten observation history.
            image_limit = {"count": max_images, "width": image_profile_px, "height": image_profile_px}
        args = AsyncEngineArgs(
            model=model,
            revision=revision,
            enable_lora=True,
            max_lora_rank=max_lora_rank,
            max_loras=2,
            enable_sleep_mode=True,
            enable_prefix_caching=True,
            max_model_len=max_model_len,
            gpu_memory_utilization=gpu_memory_utilization,
            limit_mm_per_prompt={"image": image_limit, "video": 0},
            **options,
        )
        self.engine = AsyncLLM.from_engine_args(args)
        self.reuse_images = reuse_images
        self.isolate_prefixes = bool(reuse_images or prompt_lookup_tokens or self.offloading)
        self.image_pad_id = image_pad_id
        self.stop_token_ids = stop_token_ids
        self.adapter_name: str | None = None
        self._lora: Any | None = None
        self._lora_ids = itertools.count(1)
        self.cache_retries = 0
        self._recovered_prefixes: dict[str, str] = {}

    async def load_adapter(self, name: str, path: str) -> None:
        from vllm.lora.request import LoRARequest

        self._lora = LoRARequest(lora_name=name, lora_int_id=next(self._lora_ids), lora_path=path)
        self.adapter_name = name
        self._recovered_prefixes.clear()

    def shutdown(self) -> None:
        # Unregistering a large pinned host region and freeing engine
        # resources can take longer than the default five-second grace period.
        if self.offloading:
            self.engine.shutdown(timeout=30.0)
        else:
            self.engine.shutdown()

    async def sleep(self) -> None:
        if self.offloading:
            # Prefixes depend on the active adapter, including Qwen's recurrent
            # states. Clear both stores while idle, before releasing the GPU.
            # The simple connector can finish a request before its final
            # device-to-host transfer releases the block. Its reset reports
            # False until both pools are empty. Never sleep on a failed reset.
            waits = (0, 0.01, 0.05, 0.1, 0.25, 0.5, 1.0) if self.partial_prefixes else (0,)
            for delay in waits:
                if delay:
                    await asyncio.sleep(delay)
                if await self.engine.reset_prefix_cache(reset_connector=True):
                    break
            else:
                raise RuntimeError("Failed to clear the GPU and host prefix caches before training")
        else:
            await self.engine.reset_prefix_cache()
        await self.engine.sleep(level=1)

    async def wake(self) -> None:
        await self.engine.wake_up()

    async def sample(
        self, prompt_ids: list[int], images: list[Image.Image], *, max_tokens: int, temperature: float,
        episode_key: str | None = None,
    ) -> SampleResult:
        # Identical starts may later diverge. Retain a growing prefix per
        # episode, including the recurrent states for speculative decoding.
        key = salt = None
        if episode_key is not None:
            key = hashlib.sha256(f"{self.adapter_name}/{episode_key}".encode()).hexdigest()
            salt = self._recovered_prefixes.get(key, key if self.isolate_prefixes else None)
        # A failed generation can return NaN log probabilities in place of
        # raising an error. Never feed those tokens to the robot or to GRPO.
        for fresh in (False, True):
            result = await self._generate(prompt_ids, images, max_tokens, temperature, fresh, salt)
            if all(math.isfinite(p) for p in result.logprobs):
                return result
            if fresh:
                break
            self.cache_retries += 1
            # Every later turn extends the suspect prefix. Keep using the
            # new namespace for this episode, even after a successful retry.
            salt = uuid.uuid4().hex
            if key is not None:
                self._recovered_prefixes[key] = salt
            logger.warning(
                "Nonfinite policy log probabilities with %d/%d cached tokens in %s. Recomputing the full request.",
                result.cached_prompt_tokens, len(prompt_ids), key[:12] if key else "anonymous request",
            )
        raise FloatingPointError("Nonfinite policy log probabilities after a full prompt recomputation")

    async def _generate(self, prompt_ids, images, max_tokens, temperature, fresh, salt) -> SampleResult:
        from vllm import SamplingParams
        from vllm.inputs import TokensPrompt
        from vllm.sampling_params import RequestOutputKind

        prompt: dict[str, Any] = {"prompt_token_ids": collapse_image_pads(prompt_ids, self.image_pad_id)}
        if salt:
            prompt["cache_salt"] = salt
        if images:
            px = self.image_profile_px
            if px is not None and any(image.size != (px, px) for image in images):
                raise ValueError(f"Expected {px}x{px} frames for sampling.image_profile_px")
            prompt["multi_modal_data"] = {"image": images}
            if self.reuse_images:
                prompt["multi_modal_uuids"] = {"image": [image_key(im) for im in images]}
        params = SamplingParams(
            temperature=temperature,
            max_tokens=max_tokens,
            logprobs=0,
            **({"skip_reading_prefix_cache": True} if fresh else {}),
            **({"output_kind": RequestOutputKind.FINAL_ONLY} if self.reuse_images else {}),
            stop_token_ids=self.stop_token_ids,
            skip_special_tokens=False,
        )
        final = None
        async for out in self.engine.generate(TokensPrompt(**prompt), params, uuid.uuid4().hex, lora_request=self._lora):
            final = out
        assert final is not None
        if fresh and final.num_cached_tokens:
            raise RuntimeError("Unexpected prefix reuse on a fresh policy request")
        # The trainer consumes our expanded IDs. Keep it aligned on every turn.
        if len(final.prompt_token_ids) != len(prompt_ids):
            raise ValueError(
                f"vLLM expanded the prompt to {len(final.prompt_token_ids)} tokens, the renderer to {len(prompt_ids)}"
            )
        completion = final.outputs[0]
        logprobs = [entry[tok].logprob for tok, entry in zip(completion.token_ids, completion.logprobs, strict=True)]
        return SampleResult(
            token_ids=list(completion.token_ids),
            logprobs=logprobs,
            finish_reason=completion.finish_reason or "stop",
            cached_prompt_tokens=int(final.num_cached_tokens or 0),
        )


class TeacherOnlySampler:
    """For demonstration collection: every turn comes from the teacher, so no model is loaded."""

    adapter_name: str | None = None

    async def sample(self, *args: Any, **kwargs: Any) -> SampleResult:
        raise RuntimeError("no model is loaded: this proxy only records teacher demonstrations")

    async def load_adapter(self, name: str, path: str) -> None:
        raise RuntimeError("no model is loaded")

    async def sleep(self) -> None:
        pass

    async def wake(self) -> None:
        pass


def make_sampler(cfg: Any, renderer: Any) -> Sampler:
    cfg.check_backend()
    return LocalVLLMSampler(
        cfg.model.base_model,
        cfg.model.revision,
        image_pad_id=renderer.image_pad_id,
        stop_token_ids=[renderer.im_end_id],
        max_model_len=cfg.sampling.max_model_len,
        max_lora_rank=cfg.model.lora_rank,
        gpu_memory_utilization=cfg.sampling.gpu_memory_utilization,
        max_num_seqs=cfg.sampling.max_num_seqs,
        prompt_lookup_tokens=cfg.sampling.prompt_lookup_tokens,
        prompt_lookup_backend=cfg.sampling.prompt_lookup_backend,
        prompt_lookup_table=cfg.sampling.prompt_lookup_table,
        max_num_batched_tokens=cfg.sampling.max_num_batched_tokens,
        kv_offload_gib=cfg.sampling.kv_offload_gib,
        kv_prefix_tokens=cfg.sampling.kv_prefix_tokens,
        image_profile_px=cfg.sampling.image_profile_px,
        image_encoder_graphs=cfg.sampling.image_encoder_graphs,
        reuse_images=cfg.workers.rollout_lanes > 1,
        max_images=cfg.sampling.max_images,
    )
