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


def prefixes(root: Path, size: int, calls: int):
    paths = sorted((root / "episodes").glob("*/episode.json"))
    paths = [p.parent for p in paths if len(json.loads(p.read_text())["turns"]) == calls]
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
    episodes = prefixes(args.run, max(args.sizes), count)
    # Use the rollout proxy's image cache and final-only delivery in *both* cases.
    cfg = replace(
        cfg,
        model=replace(cfg.model, init_adapter=str(adapter.resolve())),
        workers=replace(cfg.workers, rollout_lanes=max(2, max(args.sizes))),
        sampling=replace(
            cfg.sampling,
            prompt_lookup_tokens=args.lookup,
            prompt_lookup_backend=args.lookup_backend,
            gpu_memory_utilization=args.memory,
            max_num_batched_tokens=args.batched_tokens,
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
        ep = episodes[i]
        length = ep["meta"]["turns"][turn]["prompt_len"]
        ids = ep["token_ids"][:length].tolist()
        images = collapse_image_pads(ids, renderer.image_pad_id).count(renderer.image_pad_id)
        t = time.monotonic()
        result = await sampler.sample(
            ids, ep["images"][:images], max_tokens=cfg.sampling.max_output_tokens, temperature=temperature
        )
        if (
            not result.token_ids
            or len(result.token_ids) != len(result.logprobs)
            or not all(math.isfinite(p) for p in result.logprobs)
        ):
            raise RuntimeError("Incomplete or nonfinite policy sample")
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
                warmup = await asyncio.gather(*(sample(i, turns[0], temp) for i in range(size)))
                t = time.monotonic()
                streams = await asyncio.gather(*(stream(i, turns[1:], temp) for i in range(size)))
                elapsed = time.monotonic() - t
                rows = [r for group in streams for r in group]
                (args.out / f"{size}-{name}.json").write_text(json.dumps(warmup + rows, allow_nan=False))
                tokens = sum(r["sampled"] for r in rows)
                result = {
                    "size": size,
                    "mode": name,
                    "elapsed": elapsed,
                    "count": len(rows),
                    "tokens": tokens,
                    "tps": tokens / elapsed,
                    "mean": statistics.mean(r["seconds"] for r in rows),
                    "uncached": statistics.mean(r["prompt"] - r["cached"] for r in rows),
                    "truncated": sum(r["finish"] == "length" for r in rows),
                }
                print(json.dumps(result), flush=True)
                with (args.out / "metrics.jsonl").open("a") as f:
                    print(json.dumps(result, allow_nan=False), file=f)
    finally:
        sampler.engine.shutdown()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path, help="completed GRPO benchmark with saved episodes")
    parser.add_argument("--adapter", type=Path, help="defaults to the run's initial adapter")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--sizes", type=int, nargs="+", default=[4, 8])
    parser.add_argument("--turns", type=int, default=10)
    parser.add_argument("--lookup", type=int, default=0)
    parser.add_argument("--lookup-backend", choices=["ngram", "ngram_gpu"], default="ngram")
    parser.add_argument("--memory", type=float, default=0.86)
    parser.add_argument("--batched-tokens", type=int)
    asyncio.run(benchmark(parser.parse_args()))
