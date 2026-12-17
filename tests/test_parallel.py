import json
from contextlib import contextmanager

import pytest
import torch
from safetensors.torch import save_file

from mrrobo.config import TrainConfig, WorkersConfig
from mrrobo.train.parallel import gradients, merge_gradients, partition
from mrrobo.train.trainer import LocalTrainer, TrainEpisode, sampled_tokens


def batch(tmp_path):
    items = []
    for i, n in enumerate([8, 3, 6, 5]):
        path = tmp_path / str(i)
        path.mkdir()
        data = {"num_tokens": n + 1, "num_sampled": n}
        (path / "episode.json").write_text(json.dumps(data))
        items.append(TrainEpisode(path, [-0.8, 0.5, 1.3, -1.0][i]))
    return items


def cpu_trainer():
    trainer = LocalTrainer.__new__(LocalTrainer)
    trainer.torch = torch
    trainer.on_device = True
    trainer.max_grad_norm = 0.01
    trainer.model = torch.nn.Linear(2, 1, dtype=torch.float64)
    trainer.model.weight.data[:] = torch.tensor([[0.22, -0.63]])
    trainer.model.bias.data.fill_(-2)
    trainer.optimizer = torch.optim.SGD(trainer.model.parameters(), lr=0.5)
    trainer.torch_delta_scan = False
    trainer.fused_delta_inputs = False
    trainer.fused_delta_carry = False
    trainer.max_logprob_gap = None
    trainer.inplace_lora = False
    trainer.fused_lora_output = False
    trainer.fused_lora_input = False
    trainer.fused_qwen_layers = False
    trainer.offload_activations = False
    trainer.offload_after_tokens = 0

    def predict(ep):
        n = ep["num_sampled"]
        x = torch.arange(n * 2, dtype=torch.float64).reshape(n, 2) / 4
        out = trainer.model(x).flatten()
        return out, -2 * torch.ones_like(out), torch.ones_like(out)

    trainer._token_logprobs = predict
    return trainer


@pytest.mark.parametrize("n", [-1, None, 1.0, True])
def test_reject_bad_offload_threshold(n):
    with pytest.raises(ValueError, match="offload_after_tokens"):
        TrainConfig(offload_activations=True, offload_after_tokens=n)


def test_activation_offload_uses_actual_full_sequence_length(tmp_path, monkeypatch):
    with pytest.raises(ValueError, match="requires train.offload_activations"):
        TrainConfig(offload_after_tokens=8)
    cfg = TrainConfig(offload_activations=True, offload_after_tokens=8)
    trainer = cpu_trainer()
    trainer.offload_activations = cfg.offload_activations
    trainer.offload_after_tokens = cfg.offload_after_tokens
    items = batch(tmp_path)
    settings = []
    active = []

    @contextmanager
    def record(enabled):
        active.append(enabled)
        try:
            yield
        finally:
            active.pop()

    predict = trainer._token_logprobs

    def forward(ep):
        settings.append(active[-1])
        return predict(ep)

    def load(path):
        ep = json.loads((path / "episode.json").read_text())
        length = [9, 8, 7, 23][int(path.name)]
        return {**ep, "token_ids": [0] * length}

    trainer._token_logprobs = forward
    monkeypatch.setattr("mrrobo.train.memory.offload_activations", record)
    monkeypatch.setattr("mrrobo.train.trainer.load_episode", load)
    trainer.train_step(items)
    assert settings == [True, False, False, True]
    assert not active
    settings.clear()
    trainer.offload_after_tokens = 0
    trainer.train_step(items)
    assert settings == [True] * 4
    assert not active


@pytest.mark.parametrize("limit", [0, -1, float("nan"), float("inf"), True])
def test_invalid_logprob_limit(limit):
    with pytest.raises(ValueError, match="max_logprob_gap"):
        TrainConfig(max_logprob_gap=limit)


@pytest.mark.parametrize("wrong", [-30.0, float("nan"), float("inf")])
def test_bad_sampler_token_on_later_episode_aborts_whole_step(tmp_path, monkeypatch, wrong):
    monkeypatch.setattr("mrrobo.train.trainer.load_episode", lambda p: json.loads((p / "episode.json").read_text()))
    trainer = cpu_trainer()
    trainer.max_logprob_gap = 8.0
    start = [p.detach().clone() for p in trainer.model.parameters()]
    predict = trainer._token_logprobs

    def corrupt(ep):
        logp, sampler, mask = predict(ep)
        if ep["num_sampled"] == 5:
            sampler[-1] = wrong
        return logp, sampler, mask

    trainer._token_logprobs = corrupt
    items = batch(tmp_path)
    with pytest.raises(FloatingPointError, match="No optimizer step applied"):
        trainer.train_step(items, None, "cispo", 2.0)
    for p, initial in zip(trainer.model.parameters(), start, strict=True):
        assert torch.equal(p, initial)
    trainer._token_logprobs = predict
    stats = trainer.train_step(items, None, "cispo", 2.0)
    assert 0 < stats["max_abs_log_ratio"] < 8


@pytest.mark.parametrize("loss", ["cispo", "importance_sampling"])
def test_summed_gradients_match_one_trainer_including_clipping(tmp_path, monkeypatch, loss):
    monkeypatch.setattr("mrrobo.train.trainer.load_episode", lambda p: json.loads((p / "episode.json").read_text()))
    items = batch(tmp_path)
    a, b = partition(items)
    assert (a, b) == ([items[0], items[1]], [items[2], items[3]])
    tokens = sampled_tokens(items)
    ref, main, replica = cpu_trainer(), cpu_trainer(), cpu_trainer()
    expected = ref.train_step(items, None, loss, 2.0)
    totals = main.accumulate(a, tokens, None, loss, 2.0)
    remote = replica.accumulate(b, tokens, None, loss, 2.0)
    path = tmp_path / "grads"
    save_file(gradients(replica.model), path)
    merge_gradients(main.model, path)
    stats = main.apply_gradients({key: val + remote[key] for key, val in totals.items()}, len(items))
    assert stats == pytest.approx(expected)
    assert stats["tokens"] == 22
    for x, y in zip(main.model.parameters(), ref.model.parameters(), strict=True):
        torch.testing.assert_close(x, y)


def test_reject_different_replica_and_gpu(tmp_path):
    with pytest.raises(ValueError, match="different"):
        WorkersConfig(learner_gpu=1, gradient_gpu=1)
    learner = cpu_trainer()
    learner.model(torch.ones(2, dtype=torch.float64)).sum().backward()
    save_file({"bad": torch.zeros(1)}, tmp_path / "grads")
    with pytest.raises(ValueError, match="names"):
        merge_gradients(learner.model, tmp_path / "grads")
