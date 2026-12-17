"""End to end on CPU: the unmodified inspect-robots agent drives a mock embodiment through the
proxy (real Qwen3.5 template, scripted sampler), and the reward module scores the EvalLog.

Needs the Qwen3.5-4B processor files (downloaded once from Hugging Face; no weights).
"""

from __future__ import annotations

import json

import numpy as np
import pytest

pytest.importorskip("fastapi")
transformers = pytest.importorskip("transformers")

MODEL, REVISION = "Qwen/Qwen3.5-4B", "851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a"

SCRIPT = [
    "I should look around first.",  # malformed: no tool call
    "<tool_call>\n<function=done>\n<parameter=summary>\nreached\n</parameter>\n"
    "<parameter=hindsight>\nnothing\n</parameter>\n</function>\n</tool_call>",
]


@pytest.fixture(scope="module")
def renderer():
    from mrrobo.proxy.render import QwenRenderer

    try:
        processor = transformers.AutoProcessor.from_pretrained(MODEL, revision=REVISION)
    except Exception as exc:  # offline
        pytest.skip(f"processor unavailable: {exc}")
    return QwenRenderer(processor)


class _Bridge:
    """Sync httpx transport that forwards to a Starlette TestClient."""

    def __init__(self, client):
        self.client = client

    def handle_request(self, request):
        import httpx

        resp = self.client.request(request.method, request.url.path, headers=dict(request.headers), content=request.read())
        return httpx.Response(resp.status_code, headers=resp.headers, content=resp.content)

    def close(self): ...


class ScriptedSampler:
    adapter_name = "test-adapter"

    def __init__(self, renderer, texts):
        self.renderer, self.texts, self.prompts = renderer, list(texts), []

    async def sample(self, prompt_ids, images, *, max_tokens, temperature, episode_key=None):
        from mrrobo.proxy.sampler import SampleResult

        self.prompts.append((list(prompt_ids), len(images)))
        ids = self.renderer.tokenizer(self.texts.pop(0), add_special_tokens=False)["input_ids"] + [self.renderer.im_end_id]
        return SampleResult(ids, [-0.5] * len(ids), "stop")

    async def load_adapter(self, name, path): ...
    async def sleep(self): ...
    async def wake(self): ...


@pytest.mark.parametrize("compact", [False, True])
def test_agent_episode_through_proxy(renderer, tmp_path, compact):
    from fastapi.testclient import TestClient
    from inspect_robots import Scene, Task
    from inspect_robots import eval as inspect_eval
    from inspect_robots_agent import LLMAgentPolicy

    from mrrobo.proxy.server import Proxy, make_app
    from mrrobo.reward import episode_reward, episode_scorers, outcomes_from_eval_log

    sampler = ScriptedSampler(renderer, SCRIPT)
    proxy = Proxy(renderer, sampler, max_output_tokens=256, temperature=1.0, max_model_len=16384,
                  episodes_dir=tmp_path / "episodes")
    proxy.record_responses = compact
    client = TestClient(make_app(proxy))
    key = "w0/ep1"
    policy = LLMAgentPolicy(model="mrrobo", base_url="http://testserver/v1", api_key_env="K", env={"K": key},
                            transport=_Bridge(client), max_llm_calls=15, image_horizon=None, depth="off")
    if compact:
        from mrrobo.proxy.history import PrefixClient

        policy._client = PrefixClient(policy._client)
    task = Task(name="reach", scenes=[Scene(id="s0", instruction="reach the cube", init_seed=0, metadata={"seed": 0})],
                scorer=episode_scorers(), max_steps=50)
    logs = inspect_eval(task, policy, "cubepick", log_dir=str(tmp_path / "logs"))

    [outcome] = outcomes_from_eval_log(logs[0])
    assert outcome.status == "scored", outcome
    assert outcome.llm_calls == 2 and outcome.malformed_calls == 1
    assert episode_reward(outcome) == pytest.approx(-0.05)

    # The second prompt extends the first: first prompt + sampled turn + continuation.
    (p1, _), (p2, _) = sampler.prompts
    first_sample = renderer.tokenizer(SCRIPT[0], add_special_tokens=False)["input_ids"] + [renderer.im_end_id]
    assert p2[: len(p1) + len(first_sample)] == p1 + first_sample

    path = proxy.finish_episode(key, {"reward": episode_reward(outcome)})
    data = np.load(path / "tokens.npz")
    meta = json.loads((path / "episode.json").read_text())
    sampled = sum(len(renderer.tokenizer(t, add_special_tokens=False)["input_ids"]) + 1 for t in SCRIPT)
    assert int(data["loss_mask"].sum()) == sampled == meta["num_sampled"]
    assert np.allclose(data["sampler_logprobs"][data["loss_mask"] == 1], -0.5)
    assert meta["turns"][0]["well_formed"] is False and meta["turns"][1]["well_formed"] is True
    recording = path / "responses.jsonl"
    assert recording.exists() == compact
    if compact:
        replies = [json.loads(line) for line in recording.read_text().splitlines()]
        assert len(replies) == len(meta["turns"])
        assert [r["usage"]["completion_tokens"] for r in replies] == [x["sampled"] for x in meta["turns"]]
        assert replies[1]["choices"][0]["message"]["tool_calls"][0]["id"] == "call_1_0"
    assert int((data["token_ids"] == renderer.image_pad_id).sum()) == 64 * meta["num_images"] or meta["num_images"] == 0
