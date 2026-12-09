"""Warm start then GRPO for the LLM agent on the RoboLab DROID tasks (``mrrobo droid <stage> <config>``).

The base model solves none of these tasks, so RL alone has nothing to reinforce. The stages:

1. ``demos``: the scripted oracle drives the unmodified agent loop (:mod:`mrrobo.train.teacher`)
   on ``demos.seeds_per_task`` seeds of every train task. The proxy records the oracle's calls as
   the policy's turns, so each successful episode is a supervised example in the policy's format.
   No model is loaded. Writes ``<run>/demos/manifest.jsonl``.
2. ``sft``: LoRA SFT on the successful, clean demonstrations (``sft.*``), with a held-out loss.
   Writes the adapter to ``<run>/sft/adapter`` (set ``model.init_adapter`` to it for later stages).
3. ``rates``: per-task success of an adapter on held-out seeds (``plan.rate_*``), one episode per
   (task, seed). Writes ``<run>/rates/<label>.json``.
4. ``plan``: a fixed schedule from the measured rates: each task's share of the
   ``train.steps * train.groups_per_step`` groups is proportional to ``p * (1 - p)`` (floored), so
   most groups land where tries can differ; then spare rows for top-ups. Writes
   ``<run>/schedule.json`` (set ``train.schedule`` to it).
5. ``grpo``: ``mrrobo train`` with the schedule, the success-spread keep rule and the CISPO loss.
"""

from __future__ import annotations

import argparse
import asyncio
import dataclasses
import json
import logging
import random
import time
from pathlib import Path
from typing import Any

from mrrobo.config import RunConfig, load_config

logger = logging.getLogger("mrrobo.droid")


def _unscheduled(cfg: RunConfig) -> Any:
    """The demonstration and rate stages run explicit (task, seed) lists, not the GRPO schedule."""
    return dataclasses.replace(cfg.train, schedule=None)


def _with_workers(cfg: RunConfig, spec: str | None) -> RunConfig:
    """``spec`` like ``0:3,1:3`` overrides ``workers.per_gpu``."""
    if not spec:
        return cfg
    per_gpu = {int(g): int(n) for g, n in (part.split(":") for part in spec.split(","))}
    return dataclasses.replace(cfg, workers=dataclasses.replace(cfg.workers, per_gpu=per_gpu))


async def _episodes(run: Any, groups: list[tuple[str, int]], tag: str, out: Path, extra: dict[str, Any]) -> None:
    """One episode per (task, seed), each result appended to ``out`` as it finishes (resumable)."""
    done = set()
    if out.exists():
        done = {(r["task"], r["seed"]) for r in map(json.loads, out.read_text().splitlines())}
    todo = [g for g in groups if (Path(g[0]).name, g[1]) not in done]
    logger.info("%d episodes to run (%d already in %s)", len(todo), len(done), out)

    async def one(group: tuple[str, int]) -> None:
        task, seed = Path(group[0]).name, group[1]
        records = await run.rollouts([group], 1, f"{tag}-{task}-s{seed}")
        row: dict[str, Any] = {"task": task, "seed": seed, **extra}
        if records:
            r = records[0]
            row.update(r["outcome"].to_json(), reward=r["reward"], path=str(r["path"]) if r["path"] else None,
                       wall_s=r["wall_s"], teacher_clean=r["teacher_clean"])
        else:
            row.update(status="infra_error", success=False)
        with out.open("a") as f:
            f.write(json.dumps(row, default=str) + "\n")
        logger.info("RESULT %s seed=%s success=%s status=%s wall=%.0fs", task, seed, row.get("success"),
                    row.get("status"), row.get("wall_s") or 0)

    jobs = asyncio.gather(*(one(g) for g in todo))
    while not jobs.done():
        run._pool.check()
        if run._server.done():
            run._server.result()
            raise RuntimeError("proxy exited")
        await asyncio.wait({jobs, run._server}, timeout=10, return_when=asyncio.FIRST_COMPLETED)
    jobs.result()


STAGES = ("nearby", "grasp", "lift", "transport")


def _summary(rows: list[dict[str, Any]]) -> dict[str, dict[str, float]]:
    """Per task: success and partial-credit means, each subtask stage's rate, infra errors."""
    out: dict[str, dict[str, float]] = {}
    for r in rows:
        d = out.setdefault(r["task"], {"n": 0, "success": 0, "partial": 0.0, "infra": 0, **dict.fromkeys(STAGES, 0)})
        d["n"] += 1
        d["success"] += bool(r.get("success"))
        d["partial"] += float(r.get("partial_score") or 0.0)
        d["infra"] += r.get("status") == "infra_error"
        for s in STAGES:
            d[s] += bool(r.get(s))
    return {t: {"n": d["n"], **{m: round(d[m] / d["n"], 3) for m in ("success", "partial", *STAGES)},
                "infra": d["infra"]} for t, d in sorted(out.items())}


# ---------------------------------------------------------------------- stages

def demos(cfg: RunConfig, tasks: list[str] | None = None, seeds: int | None = None) -> Path:
    from mrrobo.train.loop import RLRun

    out = cfg.run_dir / "demos" / "manifest.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)
    n = cfg.demos.seeds_per_task if seeds is None else seeds

    async def go() -> None:
        run = RLRun(dataclasses.replace(cfg, name=f"{cfg.name}/demos", train=_unscheduled(cfg)), teacher_only=True)
        names = set(tasks) if tasks else None
        paths = [p for p in sorted(run.train_tasks) if names is None or Path(p).name in names]
        # Task by task, so a worker can keep its Arena scene between episodes.
        groups = [(p, cfg.demos.seed_start + i) for p in paths for i in range(n)]
        await run.start()
        try:
            await _episodes(run, groups, "demo", out,
                            {"kind": "look" if cfg.demos.look_only else "demo"})
        finally:
            run.stop()

    asyncio.run(go())
    rows = [json.loads(line) for line in out.read_text().splitlines()]
    summary = _summary(rows)
    (out.parent / "summary.json").write_text(json.dumps(summary, indent=2))
    usable = sum(1 for r in rows if _usable(r))
    logger.info("demos: %d episodes, %d usable for SFT; per task %s", len(rows), usable, summary)
    return out


def _usable(row: dict[str, Any]) -> bool:
    """A demonstration to train on: solved, every teacher call accepted, nothing malformed."""
    return (bool(row.get("success")) or row.get("kind") == "look") and row.get("teacher_clean") is True and not row.get("malformed_calls") and bool(row.get("path"))


def sft(cfg: RunConfig, max_episodes: int | None = None, epochs: int | None = None) -> Path:
    from mrrobo.train.trainer import make_trainer

    manifest = [Path(m) for m in cfg.sft.manifests] or [cfg.run_dir / "demos" / "manifest.jsonl"]
    rows = [r for m in manifest for r in map(json.loads, m.read_text().splitlines()) if _usable(r)]
    rng = random.Random(cfg.seed)
    rng.shuffle(rows)
    if max_episodes:
        rows = rows[:max_episodes]
    assert rows, f"no usable demonstrations in {manifest}"
    n_val = max(1, int(len(rows) * cfg.sft.holdout_frac)) if len(rows) > 1 else 0
    val = [Path(r["path"]) for r in rows[:n_val]]
    train = [Path(r["path"]) for r in rows[n_val:]] or val
    out = cfg.run_dir / "sft"
    out.mkdir(parents=True, exist_ok=True)
    log = (out / "sft.jsonl").open("a")
    trainer = make_trainer(cfg, learning_rate=cfg.sft.learning_rate, init_adapter=cfg.sft.init_adapter)
    state = Path(cfg.sft.init_adapter or "") / "optimizer.pt"
    if cfg.sft.init_adapter and state.exists():
        trainer.load_optimizer(state)
    first = {"epoch": 0, "train_episodes": len(train), "val_episodes": len(val),
             "val_loss": trainer.sft_loss_mean(val) if val else None}
    log.write(json.dumps(first) + "\n")
    log.flush()
    logger.info("sft %s", first)
    for epoch in range(1, (cfg.sft.epochs if epochs is None else epochs) + 1):
        t0 = time.monotonic()
        rng.shuffle(train)
        train_loss = trainer.sft_epoch(train, cfg.sft.batch_episodes)
        row = {"epoch": epoch, "train_loss": train_loss, "val_loss": trainer.sft_loss_mean(val) if val else None,
               "seconds": round(time.monotonic() - t0)}
        log.write(json.dumps(row) + "\n")
        log.flush()
        logger.info("sft %s", row)
        trainer.save_adapter(out / f"adapter-epoch{epoch}")
    adapter = trainer.save_adapter(out / "adapter")
    trainer.offload()
    trainer.save_optimizer(adapter / "optimizer.pt")  # so further passes continue AdamW
    return adapter


def rates(cfg: RunConfig, adapter: str | None, label: str, tasks: list[str] | None = None,
          seeds: int | None = None) -> Path:
    """Per-task success of ``adapter`` (None: the base model) on the held-out rate seeds."""
    from mrrobo.train.loop import RLRun

    out = cfg.run_dir / "rates" / f"{label}.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)
    n = cfg.plan.rate_seeds_per_task if seeds is None else seeds
    run_cfg = dataclasses.replace(cfg, name=f"{cfg.name}/rates-{label}", train=_unscheduled(cfg),
                                  model=dataclasses.replace(cfg.model, init_adapter=adapter))

    async def go() -> None:
        run = RLRun(run_cfg)
        names = set(tasks) if tasks else None
        paths = [p for p in sorted(run.train_tasks) if names is None or Path(p).name in names]
        groups = [(p, cfg.plan.rate_seed_offset + i) for p in paths for i in range(n)]
        await run.start()
        try:
            await _episodes(run, groups, f"rate-{label}", out, {"kind": "rate", "adapter": adapter})
        finally:
            run.stop()

    asyncio.run(go())
    summary = _summary([json.loads(line) for line in out.read_text().splitlines()])
    path = out.with_suffix(".json")
    path.write_text(json.dumps(summary, indent=2))
    logger.info("rates %s: %s", label, summary)
    return path


def plan(cfg: RunConfig, rates_path: Path) -> Path:
    """A fixed schedule: rows ``{"step", "task", "seed"}`` for every planned group, then spares."""
    rates_by_task = json.loads(Path(rates_path).read_text())
    tasks = sorted(rates_by_task)
    weights = {}
    for t in tasks:
        p = float(rates_by_task[t]["success"])
        weights[t] = max(p * (1 - p), cfg.plan.weight_floor)
    total_groups = cfg.train.steps * cfg.train.groups_per_step
    n_spare = max(cfg.train.groups_per_step, round(total_groups * cfg.plan.spare_frac))

    def allocate(n: int) -> dict[str, int]:
        z = sum(weights.values())
        exact = {t: n * w / z for t, w in weights.items()}
        counts = {t: int(e) for t, e in exact.items()}
        for t in sorted(tasks, key=lambda t: -(exact[t] - counts[t]))[: n - sum(counts.values())]:
            counts[t] += 1
        return counts

    rng = random.Random(cfg.seed)
    next_seed = {t: cfg.plan.seed_start for t in tasks}

    def rows_for(counts: dict[str, int], steps: int, first_step: int, spare: bool) -> list[dict[str, Any]]:
        # Spread every task evenly over the steps: deal the tasks out, the least-dealt share first.
        order: list[str] = []
        remaining = dict(counts)
        while any(remaining.values()):
            for t in sorted(tasks, key=lambda t: (-remaining[t] / max(counts[t], 1), rng.random())):
                if remaining[t]:
                    order.append(t)
                    remaining[t] -= 1
        out = []
        per_step = len(order) / steps
        for i, t in enumerate(order):
            out.append({"step": first_step + int(i / per_step), "task": t, "seed": next_seed[t], "spare": spare})
            next_seed[t] += 1
        return out

    main_rows = rows_for(allocate(total_groups), cfg.train.steps, 1, False)
    spare_rows = rows_for(allocate(n_spare), 1, cfg.train.steps + 1, True)
    per_task = {t: sum(1 for r in main_rows if r["task"] == t) for t in tasks}
    doc = {"rates": str(rates_path), "weights": weights, "groups_per_task": per_task,
           "steps": cfg.train.steps, "groups_per_step": cfg.train.groups_per_step, "rows": main_rows + spare_rows}
    out = cfg.run_dir / "schedule.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(doc, indent=1))
    logger.info("schedule: %d groups over %d steps + %d spares; groups per task %s", len(main_rows),
                cfg.train.steps, len(spare_rows), per_task)
    return out


def grpo(cfg: RunConfig) -> None:
    from mrrobo.train.loop import run

    assert cfg.train.schedule and Path(cfg.train.schedule).exists(), "run `mrrobo droid plan` first (train.schedule)"
    assert cfg.model.init_adapter and Path(cfg.model.init_adapter).exists(), "run `mrrobo droid sft` first (model.init_adapter)"
    run(cfg)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="mrrobo droid", description=__doc__.split("\n\n")[0])
    sub = parser.add_subparsers(dest="stage", required=True)
    for name in ("demos", "sft", "rates", "plan", "grpo"):
        p = sub.add_parser(name)
        p.add_argument("config")
        p.add_argument("--workers", help="override workers.per_gpu, e.g. 0:3,1:3")
        p.add_argument("--tasks", nargs="*", help="only these tasks (smoke tests)")
        p.add_argument("--seeds", type=int, help="seeds per task (smoke tests)")
        p.add_argument("--max-episodes", type=int, help="sft: at most this many demonstrations (smoke tests)")
        p.add_argument("--epochs", type=int, help="sft: override sft.epochs")
        p.add_argument("--adapter", help="rates: adapter to measure (default model.init_adapter; 'base' for none)")
        p.add_argument("--label", default="sft", help="rates: output name")
        p.add_argument("--rates", help="plan: rates file (default <run>/rates/sft.json)")
        p.add_argument("--steps", type=int, help="grpo: override train.steps (smoke tests)")
        p.add_argument("--groups", type=int, help="grpo: override train.groups_per_step (smoke tests)")
        p.add_argument("--group-size", type=int, help="grpo: override train.group_size (smoke tests)")
        p.add_argument("--keep", choices=("reward_spread", "success_spread"), help="grpo: override train.keep (smoke tests)")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    cfg = _with_workers(load_config(args.config), args.workers)
    if args.stage == "demos":
        demos(cfg, args.tasks, args.seeds)
    elif args.stage == "sft":
        sft(cfg, args.max_episodes, args.epochs)
    elif args.stage == "rates":
        adapter = cfg.model.init_adapter if args.adapter is None else (None if args.adapter == "base" else args.adapter)
        rates(cfg, adapter, args.label, args.tasks, args.seeds)
    elif args.stage == "plan":
        plan(cfg, Path(args.rates) if args.rates else cfg.run_dir / "rates" / "sft.json")
    elif args.stage == "grpo":
        train = cfg.train
        train = dataclasses.replace(train, **{k: v for k, v in (("steps", args.steps), ("groups_per_step", args.groups),
                                                                ("group_size", args.group_size), ("keep", args.keep)) if v is not None})
        grpo(dataclasses.replace(cfg, train=train))


if __name__ == "__main__":
    main()
