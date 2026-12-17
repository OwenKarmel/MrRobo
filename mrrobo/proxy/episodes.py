"""Per-episode token log: one growing sequence of exact prompt and sampled tokens.

Each API key (``<worker>/<episode id>``) owns one episode. Every request must extend the
previous one: the messages seen so far, then the assistant turn the proxy returned, then new
messages. The trainer later consumes ``token_ids`` with ``loss_mask`` (1 on sampled tokens)
and ``sampler_logprobs`` (the behaviour policy's log-probabilities on those tokens).
"""

from __future__ import annotations

import hashlib
import json
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from mrrobo.proxy.history import image_digest
from mrrobo.proxy.render import QwenRenderer


class PrefixMismatch(Exception):
    pass


def _strip_images(obj: Any) -> Any:
    """Messages with image payloads replaced by their hash, for cheap prefix comparison."""
    if isinstance(obj, dict):
        if obj.get("type") == "image_url":
            if "mrrobo_prefix_sha" in obj:
                if "image_url" in obj:
                    raise PrefixMismatch("ambiguous image reference")
                return {"type": "image_url", "sha": obj["mrrobo_prefix_sha"]}
            return {"type": "image_url", "sha": image_digest(obj["image_url"]["url"])}
        return {k: _strip_images(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_strip_images(v) for v in obj]
    return obj


def _fingerprint(messages: list[dict[str, Any]]) -> list[str]:
    return [hashlib.sha1(json.dumps(_strip_images(m), sort_keys=True).encode()).hexdigest() for m in messages]


@dataclass
class Turn:
    prompt_len: int
    sampled: int
    well_formed: bool
    problems: list[str]
    finish_reason: str
    latency_s: float
    cached_prompt_tokens: int = 0
    prepare_s: float = 0.0


@dataclass
class Episode:
    key: str
    tools_hash: str
    token_ids: list[int] = field(default_factory=list)
    loss_mask: list[int] = field(default_factory=list)
    sampler_logprobs: list[float] = field(default_factory=list)
    images: list[Image.Image] = field(default_factory=list)
    seen: list[str] = field(default_factory=list)
    """Fingerprints of every message up to and including the last assistant turn."""
    turns: list[Turn] = field(default_factory=list)
    adapter: str | None = None
    adapters_used: set[str] = field(default_factory=set)
    created: float = field(default_factory=time.time)
    responses: list[dict[str, Any]] = field(default_factory=list)

    def append(self, ids: list[int], mask: int, logprobs: list[float] | None = None) -> None:
        self.token_ids.extend(ids)
        self.loss_mask.extend([mask] * len(ids))
        self.sampler_logprobs.extend(logprobs if logprobs is not None else [0.0] * len(ids))

    def save(self, out_dir: Path, extra: dict[str, Any], *, image_workers: int = 1) -> Path:
        out_dir.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            out_dir / "tokens.npz",
            token_ids=np.asarray(self.token_ids, dtype=np.int32),
            loss_mask=np.asarray(self.loss_mask, dtype=np.int8),
            sampler_logprobs=np.asarray(self.sampler_logprobs, dtype=np.float32),
        )
        if image_workers > 1 and len(self.images) > 1:
            # Independent lossless encodes. Join before writing the manifest so
            # the learner can open every image as soon as the episode is returned.
            def write_image(i):
                self.images[i].save(out_dir / f"image_{i:03d}.png", compress_level=1)

            with ThreadPoolExecutor(max_workers=image_workers) as pool:
                list(pool.map(write_image, range(len(self.images))))
        else:
            for i, image in enumerate(self.images):
                image.save(out_dir / f"image_{i:03d}.png")
        meta = {
            "key": self.key,
            "num_images": len(self.images),
            "num_tokens": len(self.token_ids),
            "num_sampled": int(sum(self.loss_mask)),
            "adapters_used": sorted(self.adapters_used),
            "turns": [t.__dict__ for t in self.turns],
            **extra,
        }
        if self.responses:
            if len(self.responses) != len(self.turns):
                raise ValueError("Incomplete policy response recording")
            (out_dir / "responses.jsonl").write_text("".join(json.dumps(x) + "\n" for x in self.responses))
        (out_dir / "episode.json").write_text(json.dumps(meta, indent=2))
        return out_dir


@dataclass(frozen=True)
class PreparedPrompt:
    episode: Episode
    token_ids: list[int]
    images: list[Image.Image]


class EpisodeStore:
    def __init__(self, renderer: QwenRenderer):
        self.renderer = renderer
        self._episodes: dict[str, Episode] = {}
        self._lock = threading.Lock()

    def get(self, key: str) -> Episode | None:
        return self._episodes.get(key)

    def pop(self, key: str) -> Episode | None:
        with self._lock:
            return self._episodes.pop(key, None)

    def prepare(self, key: str, messages: list[dict[str, Any]], tools: list[dict[str, Any]] | None) -> PreparedPrompt:
        """Extend (or start) the episode with the request's new messages; return the full prompt."""
        tools_hash = hashlib.sha1(json.dumps(tools or [], sort_keys=True).encode()).hexdigest()
        prints = _fingerprint(messages)
        with self._lock:
            ep = self._episodes.get(key)
            start = len(ep.seen) if ep is not None else 0
            for message in messages[start:]:
                parts = message.get("content")
                if isinstance(parts, list) and any(isinstance(p, dict) and "mrrobo_prefix_sha" in p for p in parts):
                    raise PrefixMismatch("image reference outside the verified prefix")
            if ep is None:
                ep = Episode(key=key, tools_hash=tools_hash)
                rendered = self.renderer.render_initial(messages, tools)
                ep.append(rendered.token_ids, 0)
                ep.images.extend(rendered.images)
                self._episodes[key] = ep
            else:
                if ep.tools_hash != tools_hash:
                    raise PrefixMismatch("tool definitions changed within an episode")
                n = len(ep.seen)
                if prints[: n - 1] != ep.seen[: n - 1] or len(messages) <= n:
                    raise PrefixMismatch(f"request does not extend episode {key!r}")
                if messages[n - 1].get("role") != "assistant":
                    raise PrefixMismatch("expected the proxy's assistant turn at the end of the prefix")
                rendered = self.renderer.render_continuation(messages[n:])
                if ep.token_ids[-1] != self.renderer.im_end_id:
                    ep.append([self.renderer.im_end_id], 0)
                ep.append(rendered.token_ids, 0)
                ep.images.extend(rendered.images)
            # The assistant turn about to be sampled is fingerprinted when it is recorded.
            ep.seen = prints
            return PreparedPrompt(ep, list(ep.token_ids), list(ep.images))

    def record_turn(
        self,
        ep: Episode,
        assistant_message: dict[str, Any],
        sampled_ids: list[int],
        logprobs: list[float],
        turn: Turn,
        adapter: str | None,
        trained: bool = True,
    ) -> None:
        with self._lock:
            ep.append(sampled_ids, int(trained), logprobs)
            ep.seen = ep.seen + _fingerprint([assistant_message])
            ep.turns.append(turn)
            if adapter is not None:
                ep.adapters_used.add(adapter)
