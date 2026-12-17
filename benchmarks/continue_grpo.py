"""Prepare a local continuation of the step-20 DROID adapter, or resume one.

Generate the entire equal-weight schedule once. Shortening a launch changes
only its stopping point. Subsequent launches keep the remaining rows, spare
cursor, latest policy and AdamW state.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import replace
from itertools import pairwise
from pathlib import Path

from mrrobo.config import RunConfig, dump_config, load_config
from mrrobo.train.droid_pipeline import plan
from mrrobo.train.loop import discover_tasks


def check_adapter(path: Path, model):
    meta = json.loads((path / "adapter_config.json").read_text())
    expected = {"base_model_name_or_path": model.base_model, "r": model.lora_rank, "lora_alpha": model.lora_alpha}
    for field, value in expected.items():
        if meta.get(field) != value:
            raise ValueError(f"Unexpected {field} in {path}")
    if not (path / "adapter_model.safetensors").is_file():
        raise FileNotFoundError(f"Missing adapter weights in {path}")


def initial(root: Path, adapter: Path) -> RunConfig:
    """Use the original policy, reward, group sizes and learner hyperparameters."""
    cfg = load_config("configs/droid_corrections_grpo.yaml")
    check_adapter(adapter, cfg.model)
    return replace(
        cfg,
        name=root.name,
        out_dir=str(root.parent),
        model=replace(cfg.model, init_adapter=str(adapter)),
        workers=replace(cfg.workers, per_gpu={1: 4}, learner_gpu=0, gradient_gpu=1, rollout_lanes=8),
        sampling=replace(
            cfg.sampling, gpu_memory_utilization=0.92, prompt_lookup_tokens=5, prompt_lookup_backend="ngram_gpu"
        ),
        train=replace(
            cfg.train,
            schedule=str(root / "schedule.json"),
            torch_delta_scan=True,
            inplace_lora=True,
            offload_activations=True,
            start_step=20,
            steps=40,
        ),
        # The first 20 rows of steps are skipped. The next task seeds start at 125.
        plan=replace(cfg.plan, seed_start=117),
    )


def initialize_plan(cfg: RunConfig):
    root = cfg.run_dir
    tasks = discover_tasks(Path(cfg.tasks_dir), "train")
    if not tasks:
        raise ValueError("No DROID training tasks")
    # All tasks receive the same floor weight. These are synthetic planner
    # inputs, never evaluation results.
    weights = {Path(task).name: {"success": 0.0} for task in tasks}
    root.mkdir(parents=True, exist_ok=False)
    path = root / "weights.json"
    path.write_text(json.dumps(weights, sort_keys=True))
    plan(cfg, path)


def resume(root: Path) -> RunConfig:
    cfg = load_config(root / "config.yaml")
    if cfg.run_dir.resolve() != root.resolve() or not cfg.train.schedule:
        raise ValueError("Select the original run directory and schedule")
    rows = [json.loads(s) for s in (root / "metrics.jsonl").read_text().splitlines()]
    steps = [r for r in rows if "step" in r]
    if not steps or any(a["step"] + 1 != b["step"] for a, b in pairwise(steps)):
        raise ValueError("Expected contiguous completed GRPO steps")
    start = steps[-1]["step"] + 1
    limit = json.loads(Path(cfg.train.schedule).read_text())["steps"]
    updated = [r for r in steps if r["train_episodes"]]
    if updated:
        name = f"step{updated[-1]['step'] + 1:03d}"
        adapter = root / "adapters" / name
        state = root / "optimizer" / f"{name}.pt"
        if not state.is_file():
            raise FileNotFoundError(f"Missing optimizer state {state}")
    else:
        adapter = Path(cfg.model.init_adapter)
    check_adapter(adapter, cfg.model)
    return replace(
        cfg,
        model=replace(cfg.model, init_adapter=str(adapter)),
        train=replace(cfg.train, start_step=start, steps=limit, start_spares_used=steps[-1]["spares_used"]),
    )


def configure(args):
    root = args.run.resolve()
    fresh = args.init_adapter is not None
    cfg = initial(root, args.init_adapter.resolve()) if fresh else resume(root)
    start = cfg.train.start_step
    if not start < args.until <= cfg.train.steps:
        raise ValueError(f"Expected an inclusive stop in {start + 1}..{cfg.train.steps}")
    workers = cfg.workers
    if args.backend:
        workers = replace(workers, rollout_backend=args.backend)
    if args.workers is not None:
        if args.workers <= 0:
            raise ValueError("Expected at least one worker")
        workers = replace(workers, per_gpu={1: args.workers})
    if args.worker_python is not None:
        workers = replace(workers, worker_python=str(args.worker_python.absolute()))
    if args.longest_first is not None:
        workers = replace(workers, longest_first=args.longest_first)
    if args.sim_mps is not None:
        workers = replace(workers, sim_mps=args.sim_mps)
    if args.compact_pairs is not None:
        workers = replace(workers, compact_pairs=args.compact_pairs)
    sampling = cfg.sampling
    table = args.table or args.table_local
    if table:
        from mrrobo.proxy.draft import check_table

        check_table(table, cfg.model.base_model, cfg.model.revision)
        backend = "table_local" if args.table_local else "table"
        sampling = replace(sampling, prompt_lookup_backend=backend, prompt_lookup_table=str(table.resolve()))
    elif args.ngram_gpu:
        sampling = replace(sampling, prompt_lookup_backend="ngram_gpu", prompt_lookup_table=None)
    if args.lookup is not None:
        sampling = replace(sampling, prompt_lookup_tokens=args.lookup)
    if args.host_kv is not None or args.kv_prefix_tokens is not None:
        gib = sampling.kv_offload_gib if args.host_kv is None else args.host_kv
        unit = sampling.kv_prefix_tokens if args.kv_prefix_tokens is None else args.kv_prefix_tokens or None
        sampling = replace(sampling, kv_offload_gib=gib, kv_prefix_tokens=unit if gib else None)
    if args.port is not None:
        cfg = replace(cfg, proxy_port=args.port)
    if args.image_profile_px is not None or args.image_encoder_graphs is not None:
        px = sampling.image_profile_px if args.image_profile_px is None else args.image_profile_px or None
        graphs = sampling.image_encoder_graphs if args.image_encoder_graphs is None else args.image_encoder_graphs
        sampling = replace(sampling, image_profile_px=px, image_encoder_graphs=graphs)
    if fresh:
        initialize_plan(cfg)
    train = replace(cfg.train, steps=args.until)
    if args.fused_delta_inputs is not None:
        train = replace(train, fused_delta_inputs=args.fused_delta_inputs)
    if args.fused_delta_carry is not None:
        train = replace(train, fused_delta_carry=args.fused_delta_carry)
    if args.fused_lora_output is not None:
        train = replace(train, fused_lora_output=args.fused_lora_output)
    if args.fused_lora_input is not None:
        train = replace(train, fused_lora_input=args.fused_lora_input)
    if args.fused_qwen_layers is not None:
        train = replace(train, fused_qwen_layers=args.fused_qwen_layers)
    if args.offload_after_tokens is not None:
        train = replace(train, offload_activations=True, offload_after_tokens=args.offload_after_tokens)
    if args.max_logprob_gap is not None:
        train = replace(train, max_logprob_gap=args.max_logprob_gap)
    cfg = replace(cfg, workers=workers, sampling=sampling, train=train)
    out = root / f"continue-{start + 1:03d}-{args.until:03d}.yaml"
    with out.open("x") as f:
        f.write(dump_config(cfg))
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path, help="new or existing local continuation directory")
    parser.add_argument("--until", type=int, required=True, help="inclusive final checkpoint number")
    parser.add_argument("--init-adapter", type=Path, help="step-20 PEFT directory for a new run with fresh AdamW")
    parser.add_argument("--backend", choices=["stock", "graphs", "batched"])
    parser.add_argument("--workers", type=int, help="Isaac processes on GPU 1")
    parser.add_argument("--worker-python", type=Path, help="Arena Python or interpreter wrapper")
    parser.add_argument("--port", type=int, help="local sampler proxy port")
    parser.add_argument("--longest-first", action=argparse.BooleanOptionalAction)
    parser.add_argument("--sim-mps", action=argparse.BooleanOptionalAction)
    parser.add_argument("--compact-pairs", action=argparse.BooleanOptionalAction)
    parser.add_argument("--fused-delta-inputs", action=argparse.BooleanOptionalAction)
    parser.add_argument("--fused-delta-carry", action=argparse.BooleanOptionalAction)
    parser.add_argument("--fused-lora-output", action=argparse.BooleanOptionalAction)
    parser.add_argument("--fused-lora-input", action=argparse.BooleanOptionalAction)
    parser.add_argument("--fused-qwen-layers", action=argparse.BooleanOptionalAction)
    parser.add_argument("--offload-after-tokens", type=int, help="keep activation checkpoints on GPU through this length")
    parser.add_argument("--max-logprob-gap", type=float, help="abort before AdamW if any absolute log ratio exceeds this")
    parser.add_argument("--lookup", type=int, help="draft tokens per pass, zero disables")
    parser.add_argument("--host-kv", type=int, help="GiB of host memory for evicted prefix blocks")
    parser.add_argument("--kv-prefix-tokens", type=int, help="match partial prefixes on CPU, or 0 for full blocks")
    parser.add_argument("--image-profile-px", type=int, help="profile fixed square images, or 0 for dynamic images")
    parser.add_argument("--image-encoder-graphs", action=argparse.BooleanOptionalAction)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--table", type=Path, help="drafts from earlier training completions")
    group.add_argument("--table-local", type=Path, help="combine table drafts with matches in each request")
    group.add_argument("--ngram-gpu", action="store_true", help="switch back to GPU prompt lookup")
    print(configure(parser.parse_args()))


if __name__ == "__main__":
    main()
