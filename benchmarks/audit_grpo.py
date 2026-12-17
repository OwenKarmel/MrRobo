"""Check on-policy adapter use, reward, tokens and LoRA updates from a local GRPO run."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from collections import Counter
from pathlib import Path

import numpy as np

from mrrobo.config import load_config
from mrrobo.reward import EpisodeOutcome, episode_reward
from mrrobo.train.advantages import Scored, group_advantages


def audit_episodes(cfg, paths, expected):
    rewards, samples, statuses, groups = [], {}, Counter(), {}
    total = images = calls = steps = hits = prompts = 0
    known_cache = True
    for path in paths:
        episode = json.loads(path.read_text())
        job = episode["job"]
        key = job["episode_key"]
        if episode["adapters_used"] != expected or key in samples:
            raise ValueError(f"Wrong adapter or duplicate episode {path}")
        group = job["group_id"]
        pair = (job["task_dir"], job["seed"])
        if pair != groups.setdefault(group, pair):
            raise ValueError(f"Different prompts in {group}")
        outcome = EpisodeOutcome.from_json(episode["outcome"])
        statuses[outcome.status] += 1
        score = episode_reward(outcome, cfg.reward.mode, cfg.reward.malformed_penalty, cfg.reward.tiebreak_weight)
        if score != episode["reward"]:
            raise ValueError(f"Different reward for {key}")
        rewards.append(Scored(key, group, score, outcome.success))
        n = episode["num_sampled"]
        samples[key] = n
        with np.load(path.parent / "tokens.npz", allow_pickle=False) as data:
            mask = data["loss_mask"]
            logp = data["sampler_logprobs"]
            if (
                mask.shape != (episode["num_tokens"],)
                or mask.shape != logp.shape
                or mask.shape != data["token_ids"].shape
                or not np.isin(mask, (0, 1)).all()
                or mask.sum() != n
                or not np.isfinite(logp).all()
                or n != sum(t["sampled"] for t in episode["turns"])
                or n <= 0
            ):
                raise ValueError(f"Inconsistent token log for {key}")
        if len(list(path.parent.glob("image_*.png"))) != episode["num_images"]:
            raise ValueError(f"Missing frames for {key}")
        logs = list((path.parents[2] / "eval_logs" / path.parent.name).glob("*.json"))
        if len(logs) != 1:
            raise ValueError(f"Expected one Inspect log for {key}")
        steps += json.loads(logs[0].read_text())["stats"]["total_steps"]
        total += episode["num_tokens"]
        images += episode["num_images"]
        calls += len(episode["turns"])
        known_cache &= all("cached_prompt_tokens" in t for t in episode["turns"])
        hits += sum(t.get("cached_prompt_tokens", 0) for t in episode["turns"])
        prompts += sum(t["prompt_len"] for t in episode["turns"])
    adv, dropped = group_advantages(rewards, cfg.train.drop_zero_variance_groups, cfg.train.keep)
    counts = Counter(r.group_id for r in rewards)
    if not rewards or any(v != cfg.train.group_size for v in counts.values()):
        raise ValueError(f"Incomplete groups {counts}")
    return {
        "episodes": len(rewards),
        "groups": len(counts),
        "statuses": dict(statuses),
        "successes": sum(r.success for r in rewards),
        "env_steps": steps,
        "images": images,
        "calls": calls,
        "mean_reward": sum(r.reward for r in rewards) / len(rewards),
        "cache_hit_fraction": hits / max(prompts, 1) if known_cache else None,
        "total_tokens": total,
        "sampled_tokens": sum(samples.values()),
        "groups_dropped": dropped,
        "train_episodes": len(adv),
        "train_tokens": sum(samples[key] for key in adv),
    }


def adapter_diff(old, new):
    from safetensors import safe_open

    old = Path(old) / "adapter_model.safetensors"
    new = Path(new) / "adapter_model.safetensors"
    updates = elements = 0
    energy = delta = 0.0
    with safe_open(old, framework="pt") as src, safe_open(new, framework="pt") as dst:
        keys = src.keys()
        if set(keys) != set(dst.keys()):
            raise ValueError("Adapter parameter names changed")
        for key in keys:
            a, b = src.get_tensor(key), dst.get_tensor(key)
            if a.shape != b.shape or not b.isfinite().all():
                raise ValueError(f"Unexpected LoRA parameter {key}")
            elements += a.numel()
            change = b.double() - a.double()
            updates += change.count_nonzero().item()
            energy += a.double().square().sum().item()
            delta += change.square().sum().item()
    if not updates or not math.isfinite(delta) or not energy:
        raise ValueError("Expected a finite, nonzero adapter update")
    with new.open("rb") as f:
        checksum = hashlib.file_digest(f, "sha256").hexdigest()
    return {"parameters": elements, "changed": updates, "relative_l2": math.sqrt(delta / energy), "sha256": checksum}


def audit(cfg):
    root = cfg.run_dir
    previous, expected = cfg.model.init_adapter, ["init"]
    metrics = [json.loads(line) for line in (root / "metrics.jsonl").read_text().splitlines()]
    for step in range(cfg.train.start_step, cfg.train.steps):
        tag = f"step{step:03d}"
        rows = [row for row in metrics if row.get("step") == step]
        if len(rows) != 1:
            raise ValueError(f"Expected one completed step for {tag}")
        row = rows[0]
        files = sorted((root / "episodes").glob(f"{tag}*-g*/episode.json"))
        summary = audit_episodes(cfg, files, expected)
        if (
            any(row[k] != summary[k] for k in ("episodes", "train_episodes", "groups_dropped"))
            or summary["groups"] != row["groups"] + row["topped_up"]
            or summary["train_tokens"] != row.get("train/tokens", 0)
            or not math.isclose(summary["mean_reward"], row["reward"], abs_tol=1e-12)
        ):
            raise ValueError(f"Training metrics disagree with saved episodes for {tag}")
        update = None
        if row["train_episodes"]:
            if not all(math.isfinite(v) for k, v in row.items() if k.startswith("train/")):
                raise ValueError(f"Nonfinite trainer statistics for {tag}")
            target = f"step{step + 1:03d}"
            path = root / "adapters" / target
            update = adapter_diff(previous, path)
            previous, expected = path, [target]
        yield dict(
            step=step,
            rollout_s=row["rollout_s"],
            train_s=row["train_s"],
            step_s=row.get("step_s"),
            kl=row.get("train/kl_sampler_learner"),
            update=update,
            **summary,
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path, help="the launch YAML for the exact step range being audited")
    args = parser.parse_args()
    for item in audit(load_config(args.config)):
        print(json.dumps(item, allow_nan=False), flush=True)
