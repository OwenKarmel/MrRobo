"""Render OpenAI chat messages to Qwen3.5 token ids with the model's own chat template.

An episode is trained as ONE sequence, so the proxy never re-renders history: the first request
is rendered whole (system prompt + tools + goal + first observation), and every later request
only renders the messages that arrived after the last assistant turn. Those are appended to
the exact tokens the sampler produced, so sampled tokens are never re-tokenized.
"""

from __future__ import annotations

import base64
import io
import json
from dataclasses import dataclass
from typing import Any

from PIL import Image

IM_END = "<|im_end|>"
_SENTINEL = "⁣LB_SENTINEL⁣"


@dataclass(frozen=True)
class Rendered:
    token_ids: list[int]
    images: list[Image.Image]
    text: str


def decode_image(url: str) -> Image.Image:
    assert url.startswith("data:image/"), "only inline data: URLs are supported"
    payload = url.split(",", 1)[1]
    return Image.open(io.BytesIO(base64.b64decode(payload))).convert("RGB")


def to_hf_messages(messages: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], list[Image.Image]]:
    """OpenAI chat messages -> HF chat-template messages plus images in order of appearance."""
    out: list[dict[str, Any]] = []
    images: list[Image.Image] = []
    for msg in messages:
        role = msg["role"]
        content = msg.get("content")
        if isinstance(content, list):
            parts = []
            for part in content:
                if part.get("type") == "text":
                    parts.append({"type": "text", "text": part["text"]})
                elif part.get("type") == "image_url":
                    images.append(decode_image(part["image_url"]["url"]))
                    parts.append({"type": "image"})
                else:
                    raise ValueError(f"unsupported content part {part.get('type')!r}")
            content = parts
        hf: dict[str, Any] = {"role": role, "content": content if content is not None else ""}
        if role == "assistant" and msg.get("tool_calls"):
            calls = []
            for call in msg["tool_calls"]:
                fn = call["function"]
                args = fn.get("arguments")
                calls.append({"type": "function", "function": {"name": fn["name"], "arguments": json.loads(args) if isinstance(args, str) else args}})
            hf["tool_calls"] = calls
        if role == "tool" and "tool_call_id" in msg:
            hf["tool_call_id"] = msg["tool_call_id"]
        out.append(hf)
    return out, images


class QwenRenderer:
    def __init__(self, processor: Any, enable_thinking: bool = False):
        self.processor = processor
        self.tokenizer = getattr(processor, "tokenizer", processor)
        self.enable_thinking = enable_thinking
        self.im_end_id = self.tokenizer.convert_tokens_to_ids(IM_END)
        self.image_pad_id = self.tokenizer.convert_tokens_to_ids("<|image_pad|>")

    def _template(self, messages: list[dict[str, Any]], tools: list[dict[str, Any]] | None) -> str:
        return self.processor.apply_chat_template(
            messages,
            tools=tools,
            add_generation_prompt=True,
            tokenize=False,
            enable_thinking=self.enable_thinking,
        )

    def _tokenize(self, text: str, images: list[Image.Image]) -> list[int]:
        if not images:
            return self.tokenizer(text, add_special_tokens=False)["input_ids"]
        batch = self.processor(text=[text], images=images, return_tensors="np")
        return [int(t) for t in batch["input_ids"][0]]

    def render_initial(self, messages: list[dict[str, Any]], tools: list[dict[str, Any]] | None) -> Rendered:
        hf, images = to_hf_messages(messages)
        text = self._template(hf, tools)
        return Rendered(self._tokenize(text, images), images, text)

    def render_continuation(self, new_messages: list[dict[str, Any]]) -> Rendered:
        """Tokens that follow an assistant turn's ``<|im_end|>``: the new messages plus the generation prompt."""
        hf, images = to_hf_messages(new_messages)
        anchor = [{"role": "user", "content": "."}, {"role": "assistant", "content": _SENTINEL}]
        text = self._template(anchor + hf, None)
        cut = text.index(_SENTINEL + IM_END) + len(_SENTINEL + IM_END)
        delta = text[cut:]
        return Rendered(self._tokenize(delta, images), images, delta)

    def assistant_call_ids(self, name: str, arguments: dict[str, Any]) -> list[int]:
        """Tokens of an assistant turn that is exactly one tool call, as the chat template renders it
        after the generation prompt (``<tool_call>...</tool_call><|im_end|>``): what the model would
        sample to make that call. Used for teacher demonstrations."""
        user = [{"role": "user", "content": "."}]
        call = {"type": "function", "function": {"name": name, "arguments": arguments}}
        prompt = self._template(user, None)
        full = self.processor.apply_chat_template(
            user + [{"role": "assistant", "content": "", "tool_calls": [call]}],
            add_generation_prompt=False, tokenize=False, enable_thinking=self.enable_thinking,
        )
        assert full.startswith(prompt), "the chat template renders past assistant turns differently"
        body = full[len(prompt):]
        body = body[: body.index(IM_END) + len(IM_END)]
        return self.tokenizer(body, add_special_tokens=False)["input_ids"]

    def decode(self, token_ids: list[int]) -> str:
        return self.tokenizer.decode(token_ids, skip_special_tokens=False)
