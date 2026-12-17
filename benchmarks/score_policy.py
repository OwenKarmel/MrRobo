"""Rescore sampled tokens end to end with the learner and no prefix cache.

Pass the output directory of grpo_rollouts.py to score every saved sample.
For fixed prompts, pass the source run plus --samples pointing at one JSON
trace from sampler_replay.py. This scores the final turn of each stream.
For a training batch pass its original --launch YAML and the zero-based
--policy-step whose adapter sampled the episodes, including any top-ups.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import replace
from pathlib import Path

import numpy as np

from mrrobo.config import load_config
from mrrobo.train.trainer import load_episode, make_trainer


def expand(episode, row):
    """Pair the exact saved prefix with the new completion, without the original reply."""
    p = row["prompt"]
    meta = episode["meta"]
    turn = meta["turns"][row["turn"]]
    n = row["sampled"]
    images = row["images"]
    if (
        meta["key"] != row["episode"]
        or turn["prompt_len"] != p
        or not 0 < p <= len(episode["token_ids"])
    ):
        raise ValueError("Wrong episode or prefix")
    if not 0 <= images <= len(episode["images"]) or not (
        0 < n == len(row["ids"]) == len(row["logp"])
    ):
        raise ValueError("Missing images or sampled token data")
    ids = np.concatenate(
        [episode["token_ids"][:p], np.asarray(row["ids"], dtype=np.int64)]
    )
    mask = np.zeros(len(ids), dtype=np.int64)
    mask[p:] = 1
    probs = np.zeros(len(ids), dtype=np.float32)
    probs[p:] = row["logp"]
    return {
        "token_ids": ids,
        "loss_mask": mask,
        "sampler_logprobs": probs,
        "images": episode["images"][:images],
    }


def summary(delta, clip):
    diff = np.asarray(delta, dtype=np.float64)
    if not diff.size or not np.isfinite(diff).all():
        raise ValueError("Empty or nonfinite policy comparison")
    ratio = np.exp(diff)
    return {
        "tokens": len(diff),
        "mean_ratio": float(ratio.mean()),
        "kl_sampler_learner": float((np.expm1(-diff) + diff).mean()),
        "mean_abs_log_ratio": float(np.mean(np.abs(diff))),
        "max_abs_log_ratio": float(np.max(np.abs(diff))),
        "clipped_frac": float(np.mean(ratio > clip)),
    }


def training_policy(root, cfg, step):
    if root.resolve() != cfg.run_dir.resolve() or not cfg.train.start_step <= step < cfg.train.steps:
        raise ValueError("Wrong run or policy step outside this launch")
    if step == cfg.train.start_step:
        return cfg, "init"
    name = f"step{step:03d}"
    path = root.resolve() / "adapters" / name
    if not (path / "adapter_model.safetensors").is_file():
        raise ValueError(f"Missing {name} adapter. Check whether the previous round applied an update.")
    return replace(cfg, model=replace(cfg.model, init_adapter=str(path))), name


def requests(root, samples, *, step=None, adapter="init"):
    episodes = {}
    for path in sorted((root / "episodes").glob("*/episode.json")):
        meta = json.loads(path.read_text())
        if step is not None and meta["key"].partition("/")[0] not in (f"step{step:03d}", f"step{step:03d}t"):
            continue
        if meta["key"] in episodes:
            raise ValueError("Duplicate episode key")
        if samples is None and meta["adapters_used"] != [adapter]:
            raise ValueError(f"Unexpected adapter for {meta['key']}. Expected {adapter}")
        episodes[meta["key"]] = path.parent
    if samples is None:
        for key, path in episodes.items():
            episode = load_episode(path)
            yield key, episode["meta"]["num_sampled"], episode
    else:
        rows = json.loads(samples.read_text())
        end = max(r["turn"] for r in rows)
        for row in rows:
            if row["turn"] == end:
                key = row["episode"]
                yield key, row["sampled"], expand(load_episode(episodes[key]), row)


def score(args):
    import torch

    from mrrobo.train.delta_scan import use_torch_scan
    from mrrobo.train.memory import inplace_lora

    root = args.samples.parent if args.samples else args.run
    cfg = load_config(args.launch or root / "config.yaml")
    adapter = "init"
    if args.policy_step is not None:
        cfg, adapter = training_policy(root, cfg, args.policy_step)
    trainer = make_trainer(cfg)
    trainer.model.eval()
    trainer.to_device()
    differences = []
    with (
        torch.no_grad(),
        use_torch_scan(True, trainer.model, fused_inputs=args.fused_delta_inputs),
        inplace_lora(True, trainer.model),
    ):
        for key, n, episode in requests(args.run, args.samples, step=args.policy_step, adapter=adapter):
            logp, sampled, _ = trainer._token_logprobs(episode)
            delta = (logp - sampled).cpu().numpy()
            if len(delta) != n:
                raise RuntimeError(
                    f"Expected {n} scored tokens, got {len(delta)} in {key}"
                )
            metrics = summary(delta, cfg.train.cispo_max_ratio)
            print(json.dumps(dict(episode=key, **metrics), allow_nan=False), flush=True)
            differences.append(delta)
    if not differences:
        raise ValueError("No saved policy samples")
    total = summary(np.concatenate(differences), cfg.train.cispo_max_ratio)
    print(
        json.dumps(dict(episodes=len(differences), **total), allow_nan=False),
        flush=True,
    )
    if args.max_logprob_gap is not None and not total["max_abs_log_ratio"] <= args.max_logprob_gap:
        raise SystemExit("Maximum sampled-token log probability gap exceeded")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--samples", type=Path)
    parser.add_argument("--launch", type=Path, help="YAML used for this training launch")
    parser.add_argument("--policy-step", type=int, help="input policy index, e.g. 20 for update 21")
    parser.add_argument("--fused-delta-inputs", action="store_true")
    parser.add_argument("--max-logprob-gap", type=float, help="fail if any absolute log ratio exceeds this value")
    args = parser.parse_args()
    if (args.launch is None) != (args.policy_step is None) or (args.samples and args.launch):
        parser.error("Use --launch and --policy-step together for training episodes only")
    if args.max_logprob_gap is not None and not (0 < args.max_logprob_gap < float("inf")):
        parser.error("Expected a finite positive log probability limit")
    score(args)
