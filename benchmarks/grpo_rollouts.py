"""Measure local RLRun rollouts with the normal policy, token logs and reward. No optimizer updates."""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import time
from dataclasses import asdict, replace
from pathlib import Path

from mrrobo.config import dump_config, load_config
from mrrobo.train.loop import RLRun


async def benchmark(args):
    cfg = load_config(args.config)
    if not args.adapter.is_dir():
        raise FileNotFoundError(args.adapter)
    cfg = replace(
        cfg,
        name=args.out.name,
        out_dir=str(args.out.parent),
        model=replace(cfg.model, init_adapter=str(args.adapter.resolve())),
        train=replace(cfg.train, schedule=None),
    )
    if (args.lanes or args.workers or args.backend or args.longest_first or args.worker_python
            or args.sim_mps is not None or args.compact_pairs is not None):
        cfg = replace(
            cfg,
            workers=replace(
                cfg.workers,
                rollout_lanes=args.lanes or cfg.workers.rollout_lanes,
                rollout_backend=args.backend or cfg.workers.rollout_backend,
                worker_python=str(args.worker_python.absolute()) if args.worker_python else cfg.workers.worker_python,
                sim_mps=cfg.workers.sim_mps if args.sim_mps is None else args.sim_mps,
                compact_pairs=cfg.workers.compact_pairs if args.compact_pairs is None else args.compact_pairs,
                longest_first=args.longest_first or cfg.workers.longest_first,
                per_gpu={args.sim_gpu: args.workers} if args.workers else cfg.workers.per_gpu,
            ),
        )
    sampling = {
        k: v
        for k, v in {
            "gpu_memory_utilization": args.memory,
            "prompt_lookup_tokens": args.lookup,
            "prompt_lookup_backend": args.lookup_backend,
            "prompt_lookup_table": args.table,
            "max_num_batched_tokens": args.batched_tokens,
            "kv_offload_gib": args.host_kv,
            "kv_prefix_tokens": args.kv_prefix_tokens,
            "image_profile_px": args.image_profile_px,
            "image_encoder_graphs": args.image_encoder_graphs,
            "max_num_seqs": args.seqs,
        }.items()
        if v is not None
    }
    cfg = replace(cfg, sampling=replace(cfg.sampling, **sampling))
    if args.port:
        cfg = replace(cfg, proxy_port=args.port)
    cfg.run_dir.mkdir(parents=True, exist_ok=False)
    (cfg.run_dir / "config.yaml").write_text(dump_config(cfg))
    run = RLRun(cfg)
    size = args.size or cfg.train.group_size
    workloads = [[(run._task_path(task), args.seed + trial) for task in args.tasks] for trial in range(args.repeats)]
    start = time.monotonic()
    await run.start()
    print("Started sampler and workers in", time.monotonic() - start, flush=True)
    try:
        run.proxy.record_responses = args.record_responses
        for i, groups in enumerate(workloads):
            retries = run.cache_retries
            t0 = time.monotonic()
            records = await run.rollouts(groups, size, f"bench{i}")
            elapsed = time.monotonic() - t0
            episodes = []
            for record in records:
                path = record["path"]
                meta = json.loads((path / "episode.json").read_text()) if path else {}
                episodes.append(
                    dict(
                        key=record["job"].episode_key,
                        wall=record["wall_s"],
                        reward=record["reward"],
                        num_tokens=meta.get("num_tokens", 0),
                        num_sampled=meta.get("num_sampled", 0),
                        num_images=meta.get("num_images", 0),
                        **record["outcome"].to_json(),
                    )
                )
            scored = sum(e["status"] == "scored" for e in episodes)
            metrics = {
                "trial": i,
                "elapsed": elapsed,
                "requested": len(groups) * size,
                "groups": groups,
                "workers": asdict(cfg.workers),
                "summary": run.summarize(records),
                "scored_per_hour": scored * 3600 / elapsed,
                "cache_retries": run.cache_retries - retries,
                "sampled_tokens_per_sec": sum(e["num_sampled"] for e in episodes) / elapsed,
                "episodes": episodes,
            }
            with (cfg.run_dir / "report.jsonl").open("a") as f:
                print(json.dumps(metrics, allow_nan=False), file=f)
            print(json.dumps({k: v for k, v in metrics.items() if k != "episodes"}), flush=True)
            if len(records) != metrics["requested"]:
                raise RuntimeError("Infrastructure failures excluded some episodes. Check workers and report.jsonl")
    finally:
        await run.aclose()


def arguments(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/droid_corrections_grpo.yaml"))
    parser.add_argument("--adapter", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--tasks", nargs="+", default=["banana_in_bowl", "bowl_in_bin", "clutter_pumpkin"])
    parser.add_argument("--seed", type=int, default=100)
    parser.add_argument("--workers", type=int)
    parser.add_argument("--worker-python", type=Path, help="Arena Python or interpreter wrapper")
    parser.add_argument("--lanes", type=int)
    parser.add_argument("--backend", choices=["stock", "graphs", "batched"])
    parser.add_argument("--longest-first", action="store_true")
    parser.add_argument("--sim-mps", action=argparse.BooleanOptionalAction)
    parser.add_argument("--compact-pairs", action=argparse.BooleanOptionalAction)
    parser.add_argument("--sim-gpu", type=int, default=1)
    parser.add_argument("--memory", type=float)
    parser.add_argument("--lookup", type=int, help="n-gram speculative tokens, 0 disables")
    parser.add_argument("--lookup-backend", choices=["ngram", "ngram_gpu", "table", "table_local"])
    parser.add_argument("--table")
    parser.add_argument("--batched-tokens", type=int)
    parser.add_argument("--host-kv", type=int, help="GiB of host memory for evicted prefix blocks")
    parser.add_argument("--kv-prefix-tokens", type=int, help="match partial prefixes with the simple CPU connector")
    parser.add_argument("--seqs", type=int)
    parser.add_argument("--image-profile-px", type=int, help="profile fixed square images of this size")
    parser.add_argument("--image-encoder-graphs", action=argparse.BooleanOptionalAction)
    parser.add_argument("--size", type=int)
    parser.add_argument("--repeats", type=int, default=1)
    parser.add_argument("--record-responses", action="store_true", help="save exact policy responses for physical replay")
    parser.add_argument("--port", type=int)
    return parser.parse_args(argv)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    asyncio.run(benchmark(arguments()))
