"""The policy proxy: an OpenAI-style ``/v1/chat/completions`` endpoint for the unmodified agent.

Workers point the agent at ``-P base_url=http://<proxy>/v1`` and send ``<worker>/<episode>`` as
the API key. Each request is rendered with the Qwen3.5 template, sampled by the configured
sampler, logged token-by-token under that episode, and returned as an OpenAI tool-call message.

The same app also hands out rollout jobs (``/jobs/*``) so workers need only one address.
Errors are never returned as 4xx to the agent (it would abort the trial): an unparseable model
output is returned as plain content, and the agent re-prompts and counts it against the model.
"""

from __future__ import annotations

import asyncio
import json
import logging
import time
import uuid
from pathlib import Path
from typing import Any

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, Response

from mrrobo.proxy.episodes import EpisodeStore, PrefixMismatch, Turn
from mrrobo.proxy.jobs import JobQueue
from mrrobo.proxy.render import QwenRenderer
from mrrobo.proxy.sampler import Sampler
from mrrobo.proxy.toolcalls import parse_tool_calls

logger = logging.getLogger(__name__)

TEACHER_FIELD = "mrrobo_teacher"
"""Request-body field a teacher agent (:mod:`mrrobo.train.teacher`) adds: the tool call to record
instead of sampling, ``{"name": ..., "arguments": {...}}``; ``"train": False`` keeps the turn out of the
loss (a deliberate miss: part of the history, not something to imitate)."""


class Proxy:
    def __init__(
        self,
        renderer: QwenRenderer,
        sampler: Sampler,
        *,
        max_output_tokens: int,
        temperature: float,
        max_model_len: int,
        episodes_dir: Path,
        jobs: JobQueue | None = None,
        image_workers: int = 1,
    ):
        self.renderer = renderer
        self.sampler = sampler
        self.store = EpisodeStore(renderer)
        self.max_output_tokens = max_output_tokens
        self.temperature = temperature
        self.max_model_len = max_model_len
        self.episodes_dir = episodes_dir
        self.record_responses = False
        self.image_workers = image_workers
        self.jobs = jobs or JobQueue()
        self.gate = asyncio.Event()
        """Cleared while the sampler sleeps; requests wait instead of failing."""
        self.gate.set()

    async def complete(self, key: str, body: dict[str, Any]) -> dict[str, Any]:
        await self.gate.wait()
        messages, tools = body["messages"], body.get("tools")
        t0 = time.monotonic()
        prepared = self.store.prepare(key, messages, tools)
        prepare_s = time.monotonic() - t0
        prompt_len = len(prepared.token_ids)
        budget = min(self.max_output_tokens, self.max_model_len - prompt_len)
        teacher = body.get(TEACHER_FIELD)
        if teacher is not None:
            # A teacher demonstration: the turn is the teacher's tool call, tokenized as the model
            # would sample it, so the episode log is a supervised example in the policy's own format.
            ids = self.renderer.assistant_call_ids(teacher["name"], teacher["arguments"])
            logprobs, finish, cached = [0.0] * len(ids), "stop", 0
            text = self.renderer.decode([t for t in ids if t != self.renderer.im_end_id])
        elif budget <= 0:
            text, ids, logprobs, finish, cached = "Context window exhausted.", [], [], "length", 0
        else:
            result = await self.sampler.sample(
                prepared.token_ids,
                prepared.images,
                max_tokens=budget,
                temperature=float(body.get("temperature", self.temperature)),
                episode_key=prepared.episode.key,
            )
            ids, logprobs, finish, cached = result.token_ids, result.logprobs, result.finish_reason, result.cached_prompt_tokens
            text = self.renderer.decode([t for t in ids if t != self.renderer.im_end_id])
        parsed = parse_tool_calls(text, tools)
        turn_index = len(prepared.episode.turns)
        tool_calls = [
            {
                "id": f"call_{turn_index}_{i}",
                "type": "function",
                "function": {"name": c.name, "arguments": json.dumps(c.arguments)},
            }
            for i, c in enumerate(parsed.calls)
        ]
        message: dict[str, Any] = {"role": "assistant", "content": parsed.content if tool_calls else text}
        if tool_calls:
            message["tool_calls"] = tool_calls
        self.store.record_turn(
            prepared.episode,
            message,
            ids,
            logprobs,
            Turn(
                prompt_len=prompt_len,
                sampled=len(ids),
                well_formed=parsed.well_formed,
                problems=list(parsed.problems),
                finish_reason=finish,
                latency_s=time.monotonic() - t0,
                cached_prompt_tokens=cached,
                prepare_s=prepare_s,
            ),
            self.sampler.adapter_name,
            trained=teacher is None or bool(teacher.get("train", True)),
        )
        response = {
            "id": f"chatcmpl-{uuid.uuid4().hex}",
            "object": "chat.completion",
            "created": int(time.time()),
            "model": body.get("model", "mrrobo"),
            "choices": [
                {
                    "index": 0,
                    "message": message,
                    "finish_reason": "tool_calls" if tool_calls else ("length" if finish == "length" else "stop"),
                }
            ],
            "usage": {
                "prompt_tokens": prompt_len,
                "completion_tokens": len(ids),
                "total_tokens": prompt_len + len(ids),
                "prompt_tokens_details": {"cached_tokens": cached},
            },
        }
        if self.record_responses:
            prepared.episode.responses.append(response)
        return response

    def finish_episode(self, key: str, extra: dict[str, Any]) -> Path | None:
        """Write the episode's token log next to its outcome; None if the model was never called."""
        episode = self.store.pop(key)
        if episode is None:
            return None
        return episode.save(self.episodes_dir / key.replace("/", "__"), extra, image_workers=self.image_workers)

    async def sleep(self) -> None:
        self.gate.clear()
        await self.sampler.sleep()

    async def wake(self, adapter: tuple[str, str] | None = None) -> None:
        await self.sampler.wake()
        if adapter is not None:
            await self.sampler.load_adapter(*adapter)
        self.gate.set()


def make_app(proxy: Proxy) -> FastAPI:
    app = FastAPI()

    def _key(request: Request) -> str:
        auth = request.headers.get("authorization", "")
        key = auth.removeprefix("Bearer ").strip()
        return key or "anonymous"

    @app.get("/v1/models")
    async def models() -> dict[str, Any]:
        return {"object": "list", "data": [{"id": "mrrobo", "object": "model"}]}

    @app.post("/v1/chat/completions")
    async def chat(request: Request) -> Any:
        body = await request.json()
        try:
            return await proxy.complete(_key(request), body)
        except PrefixMismatch as exc:
            # A broken prefix means the episode log can no longer be trained on; fail loudly (5xx is
            # retried by the agent, then surfaces as an infra error, which the trainer discards).
            logger.error("prefix mismatch for %s: %s", _key(request), exc)
            proxy.store.pop(_key(request))
            return JSONResponse({"error": str(exc)}, status_code=500)

    @app.post("/jobs/next")
    async def next_job(request: Request) -> Any:
        worker = (await request.json())["worker"]
        job = await proxy.jobs.next(worker)
        return job or Response(status_code=204)  # no body: a 204 must not carry one

    @app.post("/jobs/group")
    async def next_group(request: Request) -> Any:
        body = await request.json()
        jobs = await proxy.jobs.next_group(body["worker"], int(body["limit"]))
        return jobs or Response(status_code=204)

    @app.post("/jobs/result")
    async def job_result(request: Request) -> dict[str, Any]:
        result = await request.json()
        proxy.jobs.complete(result)
        return {"ok": True}

    return app
