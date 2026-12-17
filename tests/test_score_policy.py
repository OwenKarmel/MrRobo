import json
from pathlib import Path

import numpy as np
import pytest

from benchmarks.score_policy import expand, requests, summary, training_policy
from mrrobo.config import RunConfig, TrainConfig


def test_training_rescore_checks_policy_step_and_cohort(tmp_path, monkeypatch):
    cfg = RunConfig(name="training", out_dir=str(tmp_path), train=TrainConfig(start_step=20, steps=22))
    root = cfg.run_dir
    assert training_policy(root, cfg, 20) == (cfg, "init")
    with pytest.raises(ValueError, match="outside this launch"):
        training_policy(root, cfg, 22)
    with pytest.raises(ValueError, match="Missing"):
        training_policy(root, cfg, 21)
    adapter = root / "adapters" / "step021"
    adapter.mkdir(parents=True)
    (adapter / "adapter_model.safetensors").touch()
    active, name = training_policy(root, cfg, 21)
    assert Path(active.model.init_adapter) == adapter and name == "step021"
    for step in ("step020", "step021", "step021t", "step022"):
        path = root / "episodes" / step
        path.mkdir(parents=True)
        (path / "episode.json").write_text(json.dumps({
            "key": f"{step}/attempt", "adapters_used": ["step021" if step.startswith("step021") else "init"],
            "num_sampled": 42,
        }))
    monkeypatch.setattr("benchmarks.score_policy.load_episode", lambda p: {"meta": json.loads((p / "episode.json").read_text())})
    rows = list(requests(root, None, step=21, adapter=name))
    assert [key for key, _, _ in rows] == ["step021/attempt", "step021t/attempt"]
    with pytest.raises(ValueError, match="Unexpected adapter"):
        list(requests(root, None, step=21, adapter="init"))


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
