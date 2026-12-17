"""Build a vLLM draft table from sampled tokens in completed training rollouts.

Use past training data only. Keep the table with the run's other private artifacts.
The builder omits observations, prompts, token log probabilities and rewards.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np

from mrrobo.config import load_config


def completions(root, prefix):
    for path in sorted((root / "episodes").glob("*/episode.json")):
        meta = json.loads(path.read_text())
        if not meta["key"].startswith(prefix):
            continue
        with np.load(path.parent / "tokens.npz", allow_pickle=False) as data:
            ids, mask = data["token_ids"], data["loss_mask"]
            for turn in meta["turns"]:
                start = turn["prompt_len"]
                end = start + turn["sampled"]
                if not 0 <= start < end <= len(ids) or not np.all(mask[start:end] == 1):
                    continue
                yield ids[start:end].tolist()


def fit(sequences, window, minimum):
    """Select the most common next token for each sufficiently frequent suffix."""
    if not 1 <= window <= 64 or minimum < 1:
        raise ValueError("Expected a window of 1–64 tokens and a positive minimum count")
    table = {}
    for n in range(1, window + 1):
        counts = Counter(tuple(ids[i - n : i + 1]) for ids in sequences for i in range(n, len(ids)))
        for entry, count in counts.items():
            if count >= minimum:
                prefix, token = entry[:-1], entry[-1]
                if prefix not in table or table[prefix][1] < count:
                    table[prefix] = (token, count)
    return [(*prefix, token) for prefix, (token, _) in table.items()]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--prefix", required=True, action="append", help="training episode key prefix. Repeat to pool steps.")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--window", type=int, default=16)
    parser.add_argument("--min-count", type=int, default=2)
    args = parser.parse_args()
    cfg = load_config(args.run / "config.yaml")
    if not all(args.prefix):
        parser.error("each training prefix must be nonempty")
    # One sorted pass preserves tie breaking and counts a completion only
    # once if two prefixes overlap.
    sequences = list(completions(args.run, tuple(args.prefix)))
    entries = fit(sequences, args.window, args.min_count)
    if not entries:
        parser.error("no qualifying sampled tokens")
    header = {
        "model": cfg.model.base_model,
        "revision": cfg.model.revision,
        "window": args.window,
        "min_count": args.min_count,
        "entries": len(entries),
        "completions": len(sequences),
    }
    args.out.parent.mkdir(exist_ok=True, parents=True)
    with args.out.open("x") as f:
        print(json.dumps(header), file=f)
        for row in entries:
            print(json.dumps(row, separators=(",", ":")), file=f)
    print(json.dumps(header))


if __name__ == "__main__":
    main()
