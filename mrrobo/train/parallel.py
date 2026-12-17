"""Two-GPU GRPO accumulation with a single AdamW state on the primary learner.

Each process sees only its own GPU. A short-lived replica reads the current adapter,
accumulates independent micro-batches, and returns unclipped gradients. Only the
trainable LoRA weights and their gradients cross devices, once per optimizer step.
"""

from __future__ import annotations

import json
import logging
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

from mrrobo.config import RunConfig, dump_config, load_config
from mrrobo.train.trainer import (
    LocalTrainer,
    TrainEpisode,
    make_trainer,
    sampled_tokens,
)

logger = logging.getLogger("mrrobo.train")


def partition(episodes: list[TrainEpisode]) -> tuple[list[TrainEpisode], list[TrainEpisode]]:
    """Schedule the longest sequences first and preserve the original order within each shard."""
    lengths = [json.loads((e.path / "episode.json").read_text())["num_tokens"] for e in episodes]
    loads = [0, 0]
    indices = [[], []]
    for i in sorted(range(len(episodes)), key=lengths.__getitem__, reverse=True):
        side = int(loads[0] > loads[1])
        loads[side] += lengths[i]
        indices[side].append(i)
    return [episodes[i] for i in sorted(indices[0])], [episodes[i] for i in sorted(indices[1])]


def _accumulate(trainer, cfg, episodes, tokens):
    import torch

    train = cfg.train
    # Each process owns one device. Profile the learner's allocator separately
    # from the sleeping engine's allocations and all other processes.
    torch.cuda.reset_peak_memory_stats()
    retries = torch.cuda.memory_stats().get("num_alloc_retries", 0)
    totals = trainer.accumulate(episodes, tokens, train.importance_ratio_clip, train.loss, train.cispo_max_ratio)
    return totals, {
        "peak_allocated_gib": torch.cuda.max_memory_allocated() / 2**30,
        "peak_reserved_gib": torch.cuda.max_memory_reserved() / 2**30,
        "allocation_retries": torch.cuda.memory_stats().get("num_alloc_retries", 0) - retries,
    }


def gradients(model):
    return {name: p.grad for name, p in model.named_parameters() if p.requires_grad and p.grad is not None}


def merge_gradients(model, path: Path) -> None:
    """Add sums without averaging. Abort before the optimizer if the two adapters disagree."""
    from safetensors import safe_open

    local = gradients(model)
    with safe_open(path, framework="pt", device="cpu") as remote:
        if not local or set(remote.keys()) != local.keys():
            raise ValueError("Replica gradient names do not match the learner")
        for name, grad in local.items():
            tensor = remote.get_tensor(name)
            if grad.shape != tensor.shape or grad.dtype != tensor.dtype:
                raise ValueError(f"Replica gradient mismatch for {name}")
            grad.add_(tensor.to(grad.device))


def _replica(root: Path) -> None:
    from safetensors.torch import save_file

    start = time.monotonic()
    cfg = load_config(root / "config.yaml")
    work = json.loads((root / "work.json").read_text())
    episodes = [TrainEpisode(Path(path), adv) for path, adv in work["episodes"]]
    trainer = make_trainer(cfg, init_adapter=str(root / "adapter"))
    totals, memory = _accumulate(trainer, cfg, episodes, work["tokens"])
    grads = {name: grad.detach().cpu().contiguous() for name, grad in gradients(trainer.model).items()}
    save_file(grads, root / "gradients.safetensors")
    (root / "result.json").write_text(
        json.dumps({"totals": totals, "memory": memory, "seconds": time.monotonic() - start}, allow_nan=False)
    )


def parallel_accumulate(trainer: LocalTrainer, cfg: RunConfig, episodes: list[TrainEpisode]):
    """Compute one global, unclipped gradient. Return additive metrics and separate timings."""
    primary, replica = partition(episodes)
    gpu = cfg.workers.gradient_gpu
    if gpu is None or not primary or not replica:
        raise ValueError("Parallel training requires a second GPU and at least two nonempty sequences")
    tokens = sampled_tokens(episodes)
    logger.info(
        "Accumulating %d sampled tokens, %d primary episodes and %d on GPU %d", tokens, len(primary), len(replica), gpu
    )
    # Always snapshot the current in-memory model, including after a skipped or resumed step.
    with tempfile.TemporaryDirectory(prefix="gradients-", dir=cfg.run_dir) as workdir:
        root = Path(workdir).resolve()
        trainer.save_adapter(root / "adapter")
        (root / "config.yaml").write_text(dump_config(cfg))
        (root / "work.json").write_text(
            json.dumps(
                {
                    "tokens": tokens,
                    "episodes": [(str(e.path.resolve()), e.advantage) for e in replica],
                },
                allow_nan=False,
            )
        )
        env = {**os.environ, "CUDA_DEVICE_ORDER": "PCI_BUS_ID", "CUDA_VISIBLE_DEVICES": str(gpu)}
        start = time.monotonic()
        proc = subprocess.Popen([sys.executable, "-m", "mrrobo.train.parallel", str(root)], env=env)
        try:
            totals, memory = _accumulate(trainer, cfg, primary, tokens)
            primary_s = time.monotonic() - start
            if proc.wait() != 0:
                raise RuntimeError(f"Gradient replica on GPU {gpu} failed with status {proc.returncode}")
        finally:
            if proc.poll() is None:
                proc.kill()
                proc.wait()
        result = json.loads((root / "result.json").read_text())
        for key in totals:
            other = result["totals"][key]
            totals[key] = max(totals[key], other) if key == "max_abs_log_ratio" else totals[key] + other
        if totals["tokens"] != tokens:
            raise RuntimeError("Sampled token count changed during gradient accumulation")
        merge_gradients(trainer.model, root / "gradients.safetensors")
        return totals, {
            "primary_s": primary_s,
            "replica_s": result["seconds"],
            "replica_episodes": len(replica),
            **{f"primary_{k}": v for k, v in memory.items()},
            **{f"replica_{k}": v for k, v in result["memory"].items()},
        }


def parallel_step(trainer: LocalTrainer, cfg: RunConfig, episodes: list[TrainEpisode]) -> dict[str, float]:
    totals, timings = parallel_accumulate(trainer, cfg, episodes)
    return {**trainer.apply_gradients(totals, len(episodes)), **timings}


if __name__ == "__main__":
    _replica(Path(sys.argv[1]))
