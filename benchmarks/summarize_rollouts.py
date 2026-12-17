"""Audit completed RLRun benchmark artifacts and normalize for different sampled trajectories."""

from __future__ import annotations

import argparse
import json
import statistics
from collections import Counter
from pathlib import Path


def summarize(root: Path, report: dict) -> dict:
    elapsed = report["elapsed"]
    episodes = report["episodes"]
    if not episodes or elapsed <= 0 or len(episodes) != report.get("requested", len(episodes)):
        raise ValueError("Incomplete benchmark")
    keys = {e["key"] for e in episodes}
    if len(keys) != len(episodes):
        raise ValueError("Duplicate episode keys")
    steps = tokens = sampled = images = 0
    statuses = Counter()
    turns = []
    for ep in episodes:
        name = ep["key"].replace("/", "__")
        meta = json.loads((root / "episodes" / name / "episode.json").read_text())
        if meta["key"] != ep["key"] or meta["num_sampled"] != sum(t["sampled"] for t in meta["turns"]):
            raise ValueError(f"Inconsistent episode {name}")
        logs = list((root / "eval_logs" / name).glob("*.json"))
        if len(logs) != 1:
            raise ValueError(f"Expected one evaluation log for {name}, found {len(logs)}")
        steps += json.loads(logs[0].read_text())["stats"]["total_steps"]
        statuses[ep["status"]] += 1
        tokens += meta["num_tokens"]
        sampled += meta["num_sampled"]
        images += meta["num_images"]
        turns.extend(meta["turns"])
    result = {
        "run": root.name,
        "trial": report.get("trial", 0),
        "seconds": elapsed,
        "attempts": len(episodes),
        "statuses": dict(statuses),
        "successes": sum(e["success"] for e in episodes),
        "env_steps": steps,
        "turns": len(turns),
        "images": images,
        "sampled_tokens": sampled,
        "training_tokens": tokens,
        "attempts_per_hour": len(episodes) * 3600 / elapsed,
        "scored_per_hour": statuses["scored"] * 3600 / elapsed,
        "steps_per_second": steps / elapsed,
        "turns_per_second": len(turns) / elapsed,
        "sampled_per_second": sampled / elapsed,
        "training_tokens_per_second": tokens / elapsed,
        "mean_call_s": statistics.mean(t["latency_s"] for t in turns),
        "mean_reward": statistics.mean(e["reward"] for e in episodes),
    }
    if all("cached_prompt_tokens" in t for t in turns):
        total = sum(t["prompt_len"] for t in turns)
        cached = sum(t["cached_prompt_tokens"] for t in turns)
        result.update(cache_fraction=cached / total, uncached_prompt_tokens=total - cached)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", type=Path, nargs="+")
    args = parser.parse_args()
    for run in args.runs:
        for line in (run / "report.jsonl").read_text().splitlines():
            print(json.dumps(summarize(run, json.loads(line)), allow_nan=False))


if __name__ == "__main__":
    main()
