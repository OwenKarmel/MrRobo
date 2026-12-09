"""Samplers behind the proxy. ``policy_backend: local`` = vLLM in-process on the learner GPU.

The Tinker sampler (``policy_backend: tinker``) is intentionally not implemented yet; it would
implement the same :class:`Sampler` protocol, so nothing else changes.
"""

from __future__ import annotations

import itertools
import logging
import uuid
from dataclasses import dataclass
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
        self, prompt_ids: list[int], images: list[Image.Image], *, max_tokens: int, temperature: float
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
    ):
        from vllm import AsyncEngineArgs
        from vllm.v1.engine.async_llm import AsyncLLM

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
            limit_mm_per_prompt={"image": max_images, "video": 0},
            **({"max_num_seqs": max_num_seqs} if max_num_seqs else {}),
        )
        self.engine = AsyncLLM.from_engine_args(args)
        self.image_pad_id = image_pad_id
        self.stop_token_ids = stop_token_ids
        self.adapter_name: str | None = None
        self._lora: Any | None = None
        self._lora_ids = itertools.count(1)
        self._checked_expansion = False

    async def load_adapter(self, name: str, path: str) -> None:
        from vllm.lora.request import LoRARequest

        self._lora = LoRARequest(lora_name=name, lora_int_id=next(self._lora_ids), lora_path=path)
        self.adapter_name = name

    async def sleep(self) -> None:
        await self.engine.reset_prefix_cache()
        await self.engine.sleep(level=1)

    async def wake(self) -> None:
        await self.engine.wake_up()

    async def sample(
        self, prompt_ids: list[int], images: list[Image.Image], *, max_tokens: int, temperature: float
    ) -> SampleResult:
        from vllm import SamplingParams
        from vllm.inputs import TokensPrompt

        prompt: dict[str, Any] = {"prompt_token_ids": collapse_image_pads(prompt_ids, self.image_pad_id)}
        if images:
            prompt["multi_modal_data"] = {"image": images}
        params = SamplingParams(
            temperature=temperature,
            max_tokens=max_tokens,
            logprobs=0,
            stop_token_ids=self.stop_token_ids,
            skip_special_tokens=False,
        )
        final = None
        async for out in self.engine.generate(TokensPrompt(**prompt), params, uuid.uuid4().hex, lora_request=self._lora):
            final = out
        assert final is not None
        if not self._checked_expansion:
            # The trainer consumes our expanded ids; vLLM must have expanded to the same length.
            assert len(final.prompt_token_ids) == len(prompt_ids), (
                f"vLLM expanded the prompt to {len(final.prompt_token_ids)} tokens, the renderer to {len(prompt_ids)}"
            )
            self._checked_expansion = True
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
        max_images=cfg.sampling.max_images,
    )
