from copy import deepcopy
from types import SimpleNamespace

import pytest

from mrrobo.proxy.episodes import EpisodeStore, PrefixMismatch, Turn
from mrrobo.proxy.history import PrefixClient


class Renderer:
    im_end_id = 5

    def render_initial(self, messages, tools):
        return self.render_continuation(messages)

    def render_continuation(self, messages):
        return SimpleNamespace(token_ids=[1, 2], images=[m["content"][0]["image_url"]["url"] for m in messages])


def test_verified_prefix_keeps_every_image_and_sample():
    store = EpisodeStore(Renderer())
    sent = []
    assistant = {"role": "assistant", "content": "result"}

    def complete(messages):
        prepared = store.prepare("episode", messages, [])
        sent.append(messages)
        store.record_turn(
            prepared.episode, assistant, [4, 5], [-0.5, -0.7], Turn(2, 2, True, [], "stop", 0.4), "policy"
        )
        return prepared

    client = PrefixClient(SimpleNamespace(complete=complete))
    prompt = [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": "pixels"}}]}]
    before = deepcopy(prompt)
    client.complete(prompt)
    history = [*prompt, assistant, *prompt]
    second = client.complete(history)
    assert prompt == before
    assert "pixels" not in str(sent[1][0])
    assert sent[1][-1] == prompt[0]
    assert second.images == ["pixels", "pixels"]
    assert second.token_ids == [1, 2, 4, 5, 1, 2]
    assert second.episode.sampler_logprobs == [0.0, 0.0, -0.5, -0.7] * 2
    assert second.episode.loss_mask == [0, 0, 1, 1] * 2
    changed = deepcopy(history)
    changed[0]["content"][0]["image_url"]["url"] = "other"
    with pytest.raises(PrefixMismatch):
        client.complete([*changed, assistant, *prompt])
    with pytest.raises(PrefixMismatch):
        store.prepare("other_episode", sent[1], [])
    with pytest.raises(PrefixMismatch):
        store.prepare("episode", [*history, assistant, sent[1][0]], [])


def test_parallel_image_writes_preserve_pixels_and_episode_order(tmp_path):
    import json

    import numpy as np
    from PIL import Image

    from mrrobo.proxy.episodes import Episode

    images = [
        Image.fromarray(np.random.default_rng(i).integers(0, 256, (32, 32, 3), dtype=np.uint8)) for i in range(9)
    ]
    episode = Episode("key", "tools", images=images)
    episode.append([1, 2], 1, [-0.1, -0.2])
    saved = episode.save(tmp_path / "group", {}, image_workers=4)
    assert json.loads((saved / "episode.json").read_text())["num_images"] == len(images)
    for i, image in enumerate(images):
        with Image.open(saved / f"image_{i:03d}.png") as restored:
            assert restored.tobytes() == image.tobytes()


def test_image_key_accounts_for_pixels_and_shape():
    from PIL import Image

    from mrrobo.proxy.sampler import image_key

    original = Image.new("RGB", (2, 3))
    assert image_key(original) == image_key(original.copy())
    assert image_key(original) != image_key(Image.new("RGB", (3, 2)))
    assert image_key(original) != image_key(Image.new("RGB", (2, 3), color="red"))
