import numpy as np
import pytest

from benchmarks.score_policy import expand, summary


def test_rescore_only_replacement_completion():
    episode = {
        "meta": {"key": "sample", "turns": [{"prompt_len": 3}]},
        "token_ids": np.array([5, 4, 3, 2, 1]),
        "images": ["first", "second"],
    }
    row = {
        "episode": "sample",
        "turn": 0,
        "prompt": 3,
        "images": 1,
        "sampled": 1,
        "ids": [7],
        "logp": [-0.5],
    }
    result = expand(episode, row)
    assert result["token_ids"].tolist() == [5, 4, 3, 7]
    assert result["images"] == ["first"]
    assert result["sampler_logprobs"].tolist() == [0, 0, 0, -0.5]
    assert result["loss_mask"].tolist() == [0, 0, 0, 1]
    for bad in [
        {"episode": "b"},
        {"prompt": 2},
        {"images": 3},
        {"ids": []},
        {"logp": []},
    ]:
        with pytest.raises(ValueError):
            expand(episode, {**row, **bad})


def test_rescore_statistics_use_cispo_definition():
    perfect = summary([0, 0], 2.0)
    assert perfect["tokens"] == 2
    assert perfect["mean_ratio"] == 1.0 and perfect["kl_sampler_learner"] == 0.0
    x = summary(np.log([3.0, 1.0]), 2.0)
    assert x["clipped_frac"] == 0.5 and x["mean_ratio"] == pytest.approx(2.0)
    assert x["kl_sampler_learner"] == pytest.approx((1.0 / 3 - 1 + np.log(3)) / 2)
    for invalid in [[], [np.inf], [np.nan]]:
        with pytest.raises(ValueError):
            summary(invalid, 2.0)
