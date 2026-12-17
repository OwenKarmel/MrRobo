"""Time Qwen generation on *fixed* short and long multimodal GRPO histories.

Each turn reuses the recorded prompt, including the original policy's responses
to previous turns. Each stream advances independently. Exclude the first turn
of each section, so a jump to a longer history does not count as a decode.
Results include any prefill work vLLM needs on the remaining turns.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import math
import statistics
import time
from dataclasses import replace
from pathlib import Path

from mrrobo.config import dump_config, load_config
from mrrobo.proxy.render import QwenRenderer
from mrrobo.proxy.sampler import collapse_image_pads, make_sampler
from mrrobo.train.trainer import load_episode


def prefixes(root: Path, size: int, calls: int, prefix: str = ""):
    paths = sorted((root / "episodes").glob("*/episode.json"))
    eligible = []
    for path in paths:
        meta = json.loads(path.read_text())
        if meta["key"].startswith(prefix) and len(meta["turns"]) == calls:
            eligible.append(path.parent)
    paths = eligible
    if len(paths) < size:
        raise ValueError(f"Expected at least {size} episodes of {calls} calls")
    return [load_episode(p) for p in paths[:size]]


async def benchmark(args):
    from transformers import AutoProcessor

    cfg = load_config(args.run / "config.yaml")
    adapter = args.adapter or Path(cfg.model.init_adapter)
    if not adapter.is_dir():
        raise FileNotFoundError(adapter)
    if not cfg.agent.call_budget or cfg.agent.call_budget < 2 * args.turns + 4 or args.turns < 2:
        raise ValueError("Need a fixed call budget and two nonoverlapping sections of at least two turns each")
    count = cfg.agent.call_budget
    episodes = prefixes(args.run, max(args.sizes), count, args.prefix)
    # Use the rollout proxy's image cache and final-only delivery in *both* cases.
    cfg = replace(
        cfg,
        model=replace(cfg.model, init_adapter=str(adapter.resolve())),
        workers=replace(cfg.workers, rollout_lanes=max(2, max(args.sizes))),
        sampling=replace(
            cfg.sampling,
            prompt_lookup_tokens=args.lookup,
            prompt_lookup_backend=args.lookup_backend,
            prompt_lookup_table=args.table,
            gpu_memory_utilization=args.memory,
            max_num_batched_tokens=args.batched_tokens,
            kv_offload_gib=args.host_kv,
            kv_prefix_tokens=args.kv_prefix_tokens,
            image_profile_px=args.image_profile_px,
            image_encoder_graphs=args.image_encoder_graphs,
        ),
    )
    args.out.mkdir(parents=True, exist_ok=False)
    (args.out / "config.yaml").write_text(dump_config(cfg))
    start = time.monotonic()
    processor = AutoProcessor.from_pretrained(cfg.model.base_model, revision=cfg.model.revision)
    renderer = QwenRenderer(processor, enable_thinking=cfg.sampling.enable_thinking)
    sampler = make_sampler(cfg, renderer)
    await sampler.load_adapter("init", cfg.model.init_adapter)
    print("Engine startup (s)", time.monotonic() - start, flush=True)

    async def sample(i, turn, temperature):
        nonlocal completed
        ep = episodes[i]
        length = ep["meta"]["turns"][turn]["prompt_len"]
        ids = ep["token_ids"][:length].tolist()
        images = collapse_image_pads(ids, renderer.image_pad_id).count(renderer.image_pad_id)
        t = time.monotonic()
        result = await sampler.sample(
            ids, ep["images"][:images], max_tokens=cfg.sampling.max_output_tokens, temperature=temperature,
            episode_key=f"{size}/{name}/{ep['meta']['key']}",
        )
        if (
            not result.token_ids
            or len(result.token_ids) != len(result.logprobs)
            or not all(math.isfinite(p) for p in result.logprobs)
        ):
            bad = [j for j, p in enumerate(result.logprobs) if not math.isfinite(p)]
            raise RuntimeError(
                f"Incomplete or nonfinite sample for {ep['meta']['key']}, turn {turn}, "
                f"size {size}, finish={result.finish_reason}, prompt={length}, cached={result.cached_prompt_tokens}, "
                f"tokens={len(result.token_ids)}, logprobs={len(result.logprobs)}, nonfinite positions={bad[:10]}"
            )
        completed += 1
        if args.log_every and completed % args.log_every == 0:
            print(f"{name} x {size}, {completed} calls in {time.monotonic() - segment_start:.1f} s", flush=True)
        return {
            "episode": ep["meta"]["key"],
            "turn": turn,
            "prompt": length,
            "images": images,
            "seconds": time.monotonic() - t,
            "sampled": len(result.token_ids),
            "cached": result.cached_prompt_tokens,
            "ids": result.token_ids,
            "logp": result.logprobs,
            "text": renderer.decode(result.token_ids),
            "finish": result.finish_reason,
        }

    async def stream(i, turns, temperature):
        return [await sample(i, turn, temperature) for turn in turns]

    try:
        for size in args.sizes:
            for name, turns, temp in (
                ("greedy", range(4), 0.0),
                ("short", range(4, 4 + args.turns), cfg.sampling.temperature),
                ("long", range(count - args.turns, count), cfg.sampling.temperature),
            ):
                if name not in args.modes:
                    continue
                completed = 0
                before_retries = sampler.cache_retries
                segment_start = time.monotonic()
                warmup = await asyncio.gather(*(sample(i, turns[0], temp) for i in range(size)))
                t = time.monotonic()
                warmup_s = t - segment_start
                streams = await asyncio.gather(*(stream(i, turns[1:], temp) for i in range(size)))
                elapsed = time.monotonic() - t
                rows = [r for group in streams for r in group]
                (args.out / f"{size}-{name}.json").write_text(json.dumps(warmup + rows, allow_nan=False))
                tokens = sum(r["sampled"] for r in rows)
                result = {
                    "size": size,
                    "mode": name,
                    "warmup_s": warmup_s,
                    "elapsed": elapsed,
                    "count": len(rows),
                    "tokens": tokens,
                    "tps": tokens / elapsed,
                    "mean": statistics.mean(r["seconds"] for r in rows),
                    "uncached": statistics.mean(r["prompt"] - r["cached"] for r in rows),
                    "truncated": sum(r["finish"] == "length" for r in rows),
                    "cache_retries": sampler.cache_retries - before_retries,
                }
                print(json.dumps(result), flush=True)
                with (args.out / "metrics.jsonl").open("a") as f:
                    print(json.dumps(result, allow_nan=False), file=f)
                if args.cycle:
                    await sampler.sleep()
                    await sampler.wake()
                    await sampler.load_adapter(f"after-{size}-{name}", str(adapter.resolve()))
                    check = await sample(0, turns[-1], 0.0)
                    if check["cached"]:
                        raise RuntimeError("Unexpected prefix reuse after switching adapters")
                    print("Cleared prefix caches and verified a new adapter request", flush=True)
    finally:
        sampler.shutdown()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path, help="completed GRPO benchmark with saved episodes")
    parser.add_argument("--adapter", type=Path, help="defaults to the run's initial adapter")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--sizes", type=int, nargs="+", default=[4, 8])
    parser.add_argument("--modes", nargs="+", choices=["greedy", "short", "long"], default=["greedy", "short", "long"])
    parser.add_argument("--prefix", default="", help="select episode keys by prefix, e.g. step021/")
    parser.add_argument("--turns", type=int, default=10)
    parser.add_argument("--log-every", type=int, default=0, help="report progress every N calls, including warm-up")
    parser.add_argument("--lookup", type=int, default=0)
    parser.add_argument("--lookup-backend", choices=["ngram", "ngram_gpu", "table", "table_local"], default="ngram")
    parser.add_argument("--table")
    parser.add_argument("--memory", type=float, default=0.86)
    parser.add_argument("--batched-tokens", type=int)
    parser.add_argument("--host-kv", type=int, default=0, help="GiB of host memory for evicted prefix blocks")
    parser.add_argument("--kv-prefix-tokens", type=int, help="match partial prefixes with the simple CPU connector")
    parser.add_argument("--cycle", action="store_true", help="test cache reset and adapter switch after each section")
    parser.add_argument("--image-profile-px", type=int, help="profile fixed square images of this size")
    parser.add_argument("--image-encoder-graphs", action="store_true")
    asyncio.run(benchmark(parser.parse_args()))
