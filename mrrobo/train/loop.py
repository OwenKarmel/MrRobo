"""The local RL loop.

    rollout phase (vLLM awake, simulators on GPU 0 and GPU 1)
      -> training phase (vLLM asleep, trainer on the learner GPU)
      -> save adapter -> vLLM loads it -> next step

Every step samples ``groups_per_step`` (task, seed) groups from the curriculum and runs
``group_size`` episodes of each. Rewards come from the EvalLog through ``mrrobo.reward``, the
same code Harbor's verifier runs.
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import random
import subprocess
import time
import uuid
from dataclasses import asdict
from pathlib import Path
from typing import Any

from mrrobo.config import RunConfig, dump_config
from mrrobo.embodiments.scene_spec import SceneSpec
from mrrobo.proxy.jobs import Job
from mrrobo.reward import EpisodeOutcome, episode_reward
from mrrobo.train.advantages import Scored, group_advantages
from mrrobo.train.curriculum import Curriculum

logger = logging.getLogger("mrrobo.train")


def discover_tasks(tasks_dir: Path, split: str | None) -> dict[str, SceneSpec]:
    specs = {}
    for scene in sorted(tasks_dir.glob("*/environment/scene.json")):
        data = json.loads(scene.read_text())
        if data.get("backend") == "arena_droid":
            raise ValueError(f"{tasks_dir} contains native Arena tasks. Use mrrobo droid-rollout for OpenPI evaluation.")
        spec = SceneSpec.from_dict(data)
        if split is None or spec.split == split:
            specs[str(scene.parent.parent)] = spec
    return specs


def outcome_from_result(result: dict[str, Any]) -> EpisodeOutcome | None:
    if result.get("status") in (None, "infra_error") or "outcome" not in result:
        return None
    data = {k: v for k, v in result["outcome"].items() if k != "partial_score"}
    return EpisodeOutcome(**data)


class WorkerPool:
    """Simulator processes pinned to their GPU with CUDA_VISIBLE_DEVICES."""

    def __init__(self, cfg: RunConfig, proxy_url: str, log_dir: Path):
        self.procs: list[subprocess.Popen] = []
        log_dir.mkdir(parents=True, exist_ok=True)
        for gpu, count in cfg.workers.per_gpu.items():
            for i in range(count):
                wid = f"g{gpu}w{i}"
                env = {**os.environ, "CUDA_DEVICE_ORDER": "PCI_BUS_ID", "CUDA_VISIBLE_DEVICES": str(gpu)}
                out = open(log_dir / f"{wid}.log", "ab")
                cmd = [cfg.workers.worker_python, "-m", "mrrobo.train.worker", "--proxy", proxy_url, "--worker-id", wid,
                       "--log-root", str(log_dir.parent / "eval_logs")]
                self.procs.append(subprocess.Popen(cmd, env=env, stdout=out, stderr=subprocess.STDOUT))

    def check(self) -> None:
        dead = [p.args for p in self.procs if p.poll() is not None]
        assert not dead, f"workers exited: {dead}"

    def stop(self) -> None:
        for p in self.procs:
            p.terminate()
        for p in self.procs:
            try:
                p.wait(timeout=60)
            except subprocess.TimeoutExpired:
                p.kill()


class RLRun:
    def __init__(self, cfg: RunConfig):
        cfg.check_backend()
        self.cfg = cfg
        self._pool: WorkerPool | None = None
        self.run_dir = cfg.run_dir
        self.run_dir.mkdir(parents=True, exist_ok=True)
        (self.run_dir / "config.yaml").write_text(dump_config(cfg))
        self.rng = random.Random(cfg.seed)
        self.train_tasks = discover_tasks(Path(cfg.tasks_dir), "train")
        assert self.train_tasks, f"no train tasks under {cfg.tasks_dir}"
        by_level: dict[int, list[str]] = {}
        for path, spec in self.train_tasks.items():
            by_level.setdefault(spec.level, []).append(path)
        self.curriculum = Curriculum(
            by_level, promote_at=cfg.curriculum.promote_at_success, window=cfg.curriculum.window_groups * cfg.train.group_size
        )
        self.metrics = open(self.run_dir / "metrics.jsonl", "a")

    # ------------------------------------------------------------------ setup

    def _build(self) -> None:
        from transformers import AutoProcessor

        from mrrobo.proxy.render import QwenRenderer
        from mrrobo.proxy.sampler import make_sampler
        from mrrobo.proxy.server import Proxy, make_app

        cfg = self.cfg
        processor = AutoProcessor.from_pretrained(cfg.model.base_model, revision=cfg.model.revision)
        self.renderer = QwenRenderer(processor, enable_thinking=cfg.sampling.enable_thinking)
        sampler = make_sampler(cfg, self.renderer)
        self.proxy = Proxy(
            self.renderer,
            sampler,
            max_output_tokens=cfg.sampling.max_output_tokens,
            temperature=cfg.sampling.temperature,
            max_model_len=cfg.sampling.max_model_len,
            episodes_dir=self.run_dir / "episodes",
        )
        self.app = make_app(self.proxy)
        self.trainer = None

    async def _serve(self) -> None:
        import uvicorn

        server = uvicorn.Server(uvicorn.Config(self.app, host=self.cfg.proxy_host, port=self.cfg.proxy_port, log_level="warning"))
        await server.serve()

    @property
    def proxy_url(self) -> str:
        return f"http://{self.cfg.proxy_host}:{self.cfg.proxy_port}"

    def _agent_params(self) -> dict[str, Any]:
        a, s = self.cfg.agent, self.cfg.sampling
        return {"temperature": s.temperature, "image_horizon": a.image_horizon, "max_speed_frac": a.max_speed_frac}

    # ------------------------------------------------------------------ rollouts

    async def rollouts(self, groups: list[tuple[str, int]], group_size: int, tag: str) -> list[dict[str, Any]]:
        """Run every group; returns one record per finished episode (infra errors excluded)."""
        jobs = []
        for g, (task_dir, seed) in enumerate(groups):
            group_id = f"{tag}-g{g}"
            for k in range(group_size):
                jid = f"{group_id}-e{k}"
                jobs.append(Job(job_id=jid, group_id=group_id, task_dir=task_dir, seed=seed,
                                episode_key=f"{tag}/{jid}-{uuid.uuid4().hex[:6]}", agent=self._agent_params()))
        await self.proxy.jobs.submit(jobs)
        results = await self.proxy.jobs.wait_all(
            [j.job_id for j in jobs], self.cfg.workers.episode_timeout_s,
            check_workers=self._pool.check if self._pool is not None else None,
        )
        records = []
        for job in jobs:
            result = results[job.job_id]
            outcome = outcome_from_result(result)
            if outcome is None:
                logger.warning("dropping %s: %s", job.job_id, result.get("error"))
                self.proxy.store.pop(job.episode_key)
                continue
            reward = episode_reward(outcome, self.cfg.reward.mode, self.cfg.reward.malformed_penalty)
            path = self.proxy.finish_episode(
                result.get("episode_key", job.episode_key),
                {"job": asdict(job), "outcome": outcome.to_json(), "reward": reward},
            )
            records.append({"job": job, "outcome": outcome, "reward": reward, "path": path, "wall_s": result.get("wall_s")})
        return records

    # ------------------------------------------------------------------ steps

    def _log(self, row: dict[str, Any]) -> None:
        self.metrics.write(json.dumps(row) + "\n")
        self.metrics.flush()
        logger.info("%s", row)

    @staticmethod
    def summarize(records: list[dict[str, Any]]) -> dict[str, Any]:
        n = max(len(records), 1)
        calls = sum(r["outcome"].llm_calls for r in records)
        malformed = sum(r["outcome"].malformed_calls for r in records)
        return {
            "episodes": len(records),
            "success": sum(r["outcome"].success for r in records) / n,
            "partial": sum(r["outcome"].partial_score for r in records) / n,
            "reward": sum(r["reward"] for r in records) / n,
            "malformed_rate": malformed / max(calls, 1),
        }

    async def train_step(self, step: int) -> None:
        from mrrobo.train.trainer import TrainEpisode, make_trainer

        cfg = self.cfg
        t0 = time.monotonic()
        tasks = self.curriculum.sample_tasks(cfg.train.groups_per_step, self.rng)
        groups = [(t, self.rng.randrange(*self.train_tasks[t].seed_range)) for t in tasks]
        records = await self.rollouts(groups, cfg.train.group_size, f"step{step:03d}")
        rollout_s = time.monotonic() - t0
        promoted = False
        for r in records:
            promoted |= self.curriculum.record(r["job"].task_dir, r["outcome"].success)
        scored = [Scored(r["job"].episode_key, r["job"].group_id, r["reward"]) for r in records if r["path"]]
        advantages, dropped = group_advantages(scored, cfg.train.drop_zero_variance_groups)
        paths = {r["job"].episode_key: r["path"] for r in records}
        batch = [TrainEpisode(paths[k], a) for k, a in advantages.items()]

        await self.proxy.sleep()
        t1 = time.monotonic()
        stats: dict[str, Any] = {}
        if batch:
            if self.trainer is None:
                self.trainer = make_trainer(cfg)
            stats = self.trainer.train_step(batch, cfg.train.importance_ratio_clip)
            adapter_dir = self.trainer.save_adapter(self.run_dir / "adapters" / f"step{step + 1:03d}")
            self.trainer.offload()
            await self.proxy.wake((f"step{step + 1:03d}", str(adapter_dir)))
        else:
            await self.proxy.wake()
        tokens = [json.loads((r["path"] / "episode.json").read_text())["num_tokens"] for r in records if r["path"]]
        self._log({
            "step": step, **self.summarize(records), "groups_dropped": dropped, "train_episodes": len(batch),
            "rollout_s": rollout_s, "train_s": time.monotonic() - t1,
            "episodes_per_hour": len(records) / max(rollout_s, 1e-6) * 3600,
            "mean_tokens": sum(tokens) / max(len(tokens), 1), "curriculum": self.curriculum.state(),
            "promoted": promoted, **{f"train/{k}": v for k, v in stats.items()},
        })

    async def dev_eval(self, step: int) -> None:
        cfg = self.cfg
        tasks = sorted(self.train_tasks)
        per_task = max(1, cfg.eval.dev_episodes // len(tasks))
        groups = []
        for t in tasks:
            for i in range(per_task):
                groups.append((t, cfg.eval.dev_seed_offset + i))
        records = await self.rollouts(groups[: cfg.eval.dev_episodes], 1, f"dev{step:03d}")
        self._log({"dev_step": step, **self.summarize(records)})

    async def run(self) -> None:
        self._build()
        server = asyncio.create_task(self._serve())
        await asyncio.sleep(2)
        pool = WorkerPool(self.cfg, self.proxy_url, self.run_dir / "workers")
        self._pool = pool
        try:
            for step in range(self.cfg.train.steps):
                pool.check()
                if step % self.cfg.eval.dev_every_steps == 0:
                    await self.dev_eval(step)
                await self.train_step(step)
            await self.dev_eval(self.cfg.train.steps)
        finally:
            pool.stop()
            self._pool = None
            server.cancel()


def run(cfg: RunConfig) -> None:
    asyncio.run(RLRun(cfg).run())
