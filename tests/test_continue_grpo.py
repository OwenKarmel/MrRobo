import json
from dataclasses import replace

import pytest

from benchmarks.continue_grpo import initial, initialize_plan, resume
from mrrobo.config import dump_config, load_config


def make_adapter(path):
    path.mkdir(parents=True)
    (path / "adapter_config.json").write_text(
        json.dumps({"base_model_name_or_path": "Qwen/Qwen3.5-4B", "r": 32, "lora_alpha": 32})
    )
    (path / "adapter_model.safetensors").touch()
    return path


def test_continuation_keeps_recipe_and_resumes_after_a_skipped_step(tmp_path):
    recipe = load_config("configs/droid_corrections_grpo.yaml")
    root = tmp_path / "pilot"
    cfg = initial(root, make_adapter(tmp_path / "hf"))
    assert cfg.agent == recipe.agent
    assert cfg.reward == recipe.reward
    assert cfg.train.learning_rate == recipe.train.learning_rate
    assert cfg.train.loss == recipe.train.loss
    assert cfg.train.cispo_max_ratio == recipe.train.cispo_max_ratio
    assert cfg.train.group_size == recipe.train.group_size == cfg.workers.rollout_lanes
    assert cfg.sampling.temperature == recipe.sampling.temperature
    initialize_plan(cfg)
    doc = json.loads((root / "schedule.json").read_text())
    assert len(doc["weights"]) == 19 and len(set(doc["weights"].values())) == 1
    rows = [r for r in doc["rows"] if r["step"] > 20]
    assert len(rows) == len({(r["task"], r["seed"]) for r in rows})
    assert min(r["seed"] for r in rows) == 125
    assert sum(r["step"] == 21 for r in rows) == recipe.train.groups_per_step
    with pytest.raises(FileExistsError):
        initialize_plan(cfg)

    (root / "config.yaml").write_text(dump_config(replace(cfg, train=replace(cfg.train, steps=22))))
    metrics = root / "metrics.jsonl"
    metrics.write_text(
        '{"step":20,"train_episodes":64,"spares_used":1}\n'
        '{"step":21,"train_episodes":0,"spares_used":3}\n'
    )
    updated = make_adapter(root / "adapters" / "step021")
    with pytest.raises(FileNotFoundError, match="optimizer"):
        resume(root)
    (root / "optimizer").mkdir()
    (root / "optimizer" / "step021.pt").touch()
    resumed = resume(root)
    assert resumed.train.steps == doc["steps"] == 40
    assert resumed.train.start_step == 22
    assert resumed.train.start_spares_used == 3
    assert resumed.train.schedule == cfg.train.schedule
    assert resumed.model.init_adapter == str(updated)
    assert resumed.workers == cfg.workers


def test_continuation_rejects_wrong_adapter(tmp_path):
    path = make_adapter(tmp_path / "other")
    (path / "adapter_config.json").write_text('{"base_model_name_or_path":"wrong"}')
    with pytest.raises(ValueError, match="base_model_name_or_path"):
        initial(tmp_path / "pilot", path)
