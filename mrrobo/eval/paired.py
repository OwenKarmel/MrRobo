"""Final paired eval: every checkpoint on the same 12 eval tasks x 25 seeds (300 episodes).

``mrrobo eval --config <run.yaml> --adapter <dir>|base --out <results.jsonl>`` runs one
checkpoint through the same proxy, workers and reward code as training (one episode per
group, temperature from the config). ``mrrobo eval --compare base.jsonl new.jsonl`` reports
McNemar's test and the task-level bootstrap interval.
"""

from __future__ import annotations

import asyncio
import json
from dataclasses import asdict
from pathlib import Path

from mrrobo.config import RunConfig
from mrrobo.eval.stats import compare
from mrrobo.train.loop import RLRun, WorkerPool, discover_tasks


async def _run_checkpoint(cfg: RunConfig, adapter: str | None, out: Path, all_tasks: bool = False) -> None:
    eval_tasks = discover_tasks(Path(cfg.tasks_dir), None if all_tasks else "eval")
    expected = 36 if all_tasks else 12
    if len(eval_tasks) != expected:
        raise ValueError(f"expected {expected} tasks, found {len(eval_tasks)}")
    if all_tasks and (len(cfg.eval.final_seeds) != 25 or len(set(cfg.eval.final_seeds)) != 25):
        raise ValueError("all-task evaluation requires 25 distinct seeds per task (900 episodes)")
    groups = [(task, seed) for task in sorted(eval_tasks) for seed in cfg.eval.final_seeds]
    run = RLRun(cfg)
    run._build()
    if adapter:
        await run.proxy.sampler.load_adapter(Path(adapter).name, adapter)
    server = asyncio.create_task(run._serve())
    await asyncio.sleep(2)
    pool = WorkerPool(cfg, run.proxy_url, run.run_dir / "workers", on_restart=run.proxy.jobs.release_worker)
    rollout = asyncio.create_task(run.rollouts(groups, 1, f"final-{Path(adapter).name if adapter else 'base'}"))
    try:
        while not rollout.done():
            pool.check()
            if server.done():
                server.result()
                raise RuntimeError("eval proxy exited")
            await asyncio.wait({rollout, server}, timeout=5)
        records = rollout.result()
    finally:
        rollout.cancel()
        server.cancel()
        await asyncio.gather(rollout, server, return_exceptions=True)
        pool.stop()
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w") as f:
        for r in records:
            f.write(json.dumps({"task": r["job"].task_dir, "seed": r["job"].seed, "adapter": adapter,
                                **r["outcome"].to_json()}) + "\n")
    if all_tasks:
        completed = {(r["job"].task_dir, r["job"].seed) for r in records if r["outcome"].status != "infra_error"}
        if len(records) != len(groups) or completed != set(groups):
            raise RuntimeError(
                f"all-task eval finished {len(completed & set(groups))}/{len(groups)} required task/seed pairs"
            )
    elif len(records) < len(groups):
        missing = len(groups) - len(records)
        print(f"WARNING: {missing} episodes ended in infra errors; rerun them before comparing")


def run_checkpoint(cfg: RunConfig, adapter: str | None, out: Path, *, all_tasks: bool = False) -> None:
    asyncio.run(_run_checkpoint(cfg, adapter, out, all_tasks))


def load_results(path: Path) -> dict[tuple[str, int], bool]:
    rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    return {(Path(r["task"]).name, int(r["seed"])): bool(r["success"]) for r in rows}


def compare_files(base: Path, new: Path) -> dict:
    result = compare(load_results(base), load_results(new))
    return {**asdict(result), "passes_gate3": result.passes_gate3}
