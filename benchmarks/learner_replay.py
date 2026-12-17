"""Time one real GRPO group's forward and backward passes without applying a weight update.

Use the learner Python environment. Supply a benchmark run from grpo_rollouts.py.
The saved gradients are optional and can be compared across runs on identical episodes.
"""

from __future__ import annotations

import argparse
import json
import time
from collections import defaultdict
from dataclasses import replace
from pathlib import Path

import torch

from mrrobo.config import dump_config, load_config
from mrrobo.train.advantages import Scored, group_advantages
from mrrobo.train.parallel import gradients, parallel_accumulate
from mrrobo.train.trainer import TrainEpisode, make_trainer, sampled_tokens


def read_group(root, train, name):
    data = defaultdict(list)
    for path in sorted((root / "episodes").glob("*/episode.json")):
        row = json.loads(path.read_text())
        if row["adapters_used"] == ["init"]:
            data[row["job"]["group_id"]].append((path.parent, row))
    for group, rows in data.items():
        if (name and group != name) or len(rows) != train.group_size:
            continue
        scored = [Scored(row["key"], group, row["reward"], row["outcome"]["success"]) for _, row in rows]
        adv, _ = group_advantages(scored, train.drop_zero_variance_groups, train.keep)
        if adv:
            return group, [TrainEpisode(path, adv[row["key"]]) for path, row in rows]
    raise ValueError("No complete training group with the requested adapter and keep rule")


def benchmark(args):
    cfg = load_config(args.run / "config.yaml")
    cfg = replace(
        cfg,
        name=args.out.name,
        out_dir=str(args.out.parent),
        workers=replace(cfg.workers, gradient_gpu=args.replica),
        train=replace(
            cfg.train, torch_delta_scan=args.scan, fused_delta_inputs=args.fused_delta_inputs,
            fused_delta_carry=args.fused_delta_carry,
            inplace_lora=args.inplace_lora, fused_lora_output=args.fused_lora_output,
            fused_qwen_layers=args.fused_qwen_layers, offload_activations=args.offload,
        ),
    )
    if args.adapter:
        cfg = replace(cfg, model=replace(cfg.model, init_adapter=str(args.adapter.resolve())))
    group, episodes = read_group(args.run, cfg.train, args.group)
    cfg.run_dir.mkdir(exist_ok=False, parents=True)
    (cfg.run_dir / "config.yaml").write_text(dump_config(cfg))
    torch.manual_seed(cfg.seed)
    trainer = make_trainer(cfg)
    start = time.monotonic()
    tokens = sampled_tokens(episodes)
    if args.replica is not None:
        totals, timings = parallel_accumulate(trainer, cfg, episodes)
    else:
        train = cfg.train
        totals = trainer.accumulate(episodes, tokens, train.importance_ratio_clip, train.loss, train.cispo_max_ratio)
        timings = {}
    torch.cuda.synchronize()
    duration = time.monotonic() - start
    peak = torch.cuda.max_memory_allocated() / 2**30
    if tokens != totals["tokens"] or tokens <= 0:
        raise RuntimeError("Incomplete gradients")
    grads = {k: v.detach().cpu().contiguous() for k, v in gradients(trainer.model).items()}
    norm = torch.linalg.vector_norm(torch.stack([g.float().norm() for g in grads.values()]))
    if not torch.isfinite(norm) or norm <= 0:
        raise RuntimeError("Invalid gradient")
    if args.save_gradients:
        from safetensors.torch import save_file

        save_file(grads, cfg.run_dir / "gradients.safetensors")
    metrics = dict(
        group=group,
        episodes=[e.path.name for e in episodes],
        seconds=duration,
        grad_norm=norm.item(),
        peak_gib=peak,
        tokens=tokens,
        loss=totals["loss"],
        **{k: totals[k] / tokens for k in ("mean_ratio", "kl_sampler_learner", "clipped_frac")},
        **timings,
    )
    (cfg.run_dir / "stats.json").write_text(json.dumps(metrics, indent=2, allow_nan=False))
    print("STATS", json.dumps(metrics))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--group", help="default is the first full group the recipe would keep")
    parser.add_argument("--adapter", type=Path, help="same initial adapter at a different path")
    parser.add_argument("--replica", type=int, help="optional second GPU")
    parser.add_argument("--scan", action="store_true")
    parser.add_argument("--fused-delta-inputs", action="store_true", help="fuse FP32 scan preparation on CUDA")
    parser.add_argument("--fused-delta-carry", action="store_true", help="fuse FP32 state propagation on Ada")
    parser.add_argument("--inplace-lora", action="store_true")
    parser.add_argument("--fused-lora-output", action="store_true")
    parser.add_argument("--fused-qwen-layers", action="store_true")
    parser.add_argument("--offload", action="store_true")
    parser.add_argument("--save-gradients", action="store_true")
    benchmark(parser.parse_args())
