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
from contextlib import ExitStack, contextmanager
from dataclasses import asdict
from pathlib import Path
from typing import Any

from mrrobo.config import RunConfig, dump_config
from mrrobo.embodiments.scene_spec import SceneSpec
from mrrobo.paths import arena_python, worker_home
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
    return EpisodeOutcome.from_json(result["outcome"])


class WorkerPool:
    """Simulator processes pinned to their GPU with CUDA_VISIBLE_DEVICES.

    A worker that exits (Isaac's RTX renderer crashes now and then) is restarted, and
    ``on_restart(worker_id)`` hands its in-flight jobs back to the queue; more than
    ``max_restarts`` exits in total ends the run."""

    def __init__(self, cfg: RunConfig, proxy_url: str, log_dir: Path,
                 on_restart: Any = None, max_restarts: int = 20, *, teacher_only: bool = False):
        self.procs: dict[str, subprocess.Popen] = {}
        self._controllers = ExitStack()
        self._mps_env: dict[str, dict[str, str]] = {}
        self._pair_logs: dict[Path, int] = {}
        self._spawn_args: dict[str, tuple[list[str], dict[str, str], Path]] = {}
        self.on_restart = on_restart
        self.max_restarts = max_restarts
        self.restarts = 0
        log_dir.mkdir(parents=True, exist_ok=True)
        for gpu, count in cfg.workers.per_gpu.items():
            for i in range(count):
                wid = f"g{gpu}w{i}"
                env = {**os.environ, "CUDA_DEVICE_ORDER": "PCI_BUS_ID", "CUDA_VISIBLE_DEVICES": str(gpu)}
                if worker_home():
                    env["HOME"] = worker_home()
                cmd = [cfg.workers.worker_python or arena_python(), "-m", "mrrobo.train.worker", "--proxy", proxy_url, "--worker-id", wid,
                       "--log-root", str(log_dir.parent / "eval_logs")]
                if cfg.workers.rollout_lanes > 1 and not teacher_only:
                    cmd.extend(["--rollout-lanes", str(cfg.workers.rollout_lanes)])
                    if cfg.workers.compact_pairs:
                        cmd.append("--compact-pairs")
                    if cfg.workers.rollout_backend != "stock":
                        # exec the worker with the native adapter in its process only.
                        env["ISAAC_PHYSX_BACKEND"] = cfg.workers.rollout_backend
                        env["EHSBENCH_PREFILL_LAYOUTS"] = "0"
                        cmd = [cmd[0], "-m", "isaac_sim_accelerator", cmd[0], "-u", "-m",
                               "isaac_sim_accelerator.lab", *cmd[1:]]
                self._spawn_args[wid] = (cmd, env, log_dir / f"{wid}.log")
                if cfg.workers.compact_pairs and not teacher_only:
                    log = self._spawn_args[wid][2]
                    self._pair_logs[log] = log.stat().st_size if log.exists() else 0
        try:
            if cfg.workers.sim_mps and not teacher_only:
                from mrrobo.train.sim_mps import controller

                for gpu, count in cfg.workers.per_gpu.items():
                    if count:
                        self._mps_env[str(gpu)] = self._controllers.enter_context(controller(gpu, log_dir))
            for wid in self._spawn_args:
                self._spawn(wid)
        except BaseException:
            self.stop()
            raise

    def _spawn(self, wid: str) -> None:
        cmd, env, log = self._spawn_args[wid]
        # Keep the original physical index for release_gpu and restarts.
        # Only MPS clients need the UUID after the server remaps devices.
        settings = self._mps_env.get(env["CUDA_VISIBLE_DEVICES"])
        if settings:
            env = {**env, **settings}
        with open(log, "ab") as out:
            self.procs[wid] = subprocess.Popen(cmd, env=env, stdout=out, stderr=subprocess.STDOUT)

    def check_pair_buffers(self) -> None:
        """Reject a wave if PhysX reports dropped interactions in the aggregate queue."""
        marker = b"PxGpuDynamicsMemoryConfig::foundLostAggregatePairsCapacity"
        for path, cursor in self._pair_logs.items():
            with path.open("rb") as log:
                log.seek(cursor)
                if marker in log.read():
                    raise RuntimeError(f"PhysX aggregate pair overflow in {path}. Disable workers.compact_pairs.")
                # Preserve a possible split line across two reads.
                self._pair_logs[path] = max(cursor, log.tell() - len(marker))

    def check(self) -> None:
        for wid, p in list(self.procs.items()):
            if p.poll() is None:
                continue
            self.restarts += 1
            if self.restarts > self.max_restarts:
                raise RuntimeError(f"worker {wid} exited with {p.returncode}; {self.restarts} worker exits in total")
            logger.warning("worker %s exited with %s; restarting it (%d/%d)", wid, p.returncode,
                           self.restarts, self.max_restarts)
            if self.on_restart is not None:
                self.on_restart(wid)
            self._spawn(wid)

    def stop(self) -> None:
        try:
            self._stop(list(self.procs))
        finally:
            self._controllers.close()

    def _stop(self, workers: list[str]) -> None:
        for wid in workers:
            self.procs[wid].terminate()
        for wid in workers:
            p = self.procs[wid]
            try:
                p.wait(timeout=60)
            except subprocess.TimeoutExpired:
                p.kill()
                p.wait()
            del self.procs[wid]

    @contextmanager
    def release_gpu(self, gpu: int, *, resume: bool = True):
        """Only between rounds, after all planned and spare jobs have drained."""
        workers = [wid for wid, (_, env, _) in self._spawn_args.items() if env["CUDA_VISIBLE_DEVICES"] == str(gpu)]
        self._stop(workers)
        for wid in workers:
            if self.on_restart is not None:
                self.on_restart(wid)
        # Resume only on success. RLRun.stop cleans up any remaining processes on failure.
        yield
        if resume:
            for wid in workers:
                self._spawn(wid)


def load_schedule(path: str | Path) -> list[dict[str, Any]]:
    """Rows of a fixed schedule (``mrrobo droid plan``): ``{"step", "task", "seed"}``; spare rows
    have ``step`` past the last planned step."""
    return json.loads(Path(path).read_text())["rows"]


class RLRun:
    def __init__(self, cfg: RunConfig, teacher_only: bool = False):
        """``teacher_only``: no model is loaded; every turn must come from a teacher agent
        (demonstration collection)."""
        cfg.check_backend()
        self.cfg = cfg
        self.teacher_only = teacher_only
        self.started = time.monotonic()
        self._pool: WorkerPool | None = None
        self.run_dir = cfg.run_dir
        self.run_dir.mkdir(parents=True, exist_ok=True)
        (self.run_dir / "config.yaml").write_text(dump_config(cfg))
        # A resumed run (train.start_step) gets its own sampling stream, not a replay of the first steps'.
        self.rng = random.Random(cfg.seed if cfg.train.start_step == 0 else f"{cfg.seed}/{cfg.train.start_step}")
        self.train_tasks = discover_tasks(Path(cfg.tasks_dir), "train")
        assert self.train_tasks, f"no train tasks under {cfg.tasks_dir}"
        by_level: dict[int, list[str]] = {}
        for path, spec in self.train_tasks.items():
            by_level.setdefault(spec.level, []).append(path)
        self.curriculum = Curriculum(
            by_level, promote_at=cfg.curriculum.promote_at_success, window=cfg.curriculum.window_groups * cfg.train.group_size
        )
        self.metrics_path = self.run_dir / "metrics.jsonl"
        self.schedule = load_schedule(cfg.train.schedule) if cfg.train.schedule else None
        self._spares_used = cfg.train.start_spares_used

    # ------------------------------------------------------------------ setup

    def _build(self) -> None:
        from transformers import AutoProcessor

        from mrrobo.proxy.render import QwenRenderer
        from mrrobo.proxy.sampler import TeacherOnlySampler, make_sampler
        from mrrobo.proxy.server import Proxy, make_app

        cfg = self.cfg
        processor = AutoProcessor.from_pretrained(cfg.model.base_model, revision=cfg.model.revision)
        self.renderer = QwenRenderer(processor, enable_thinking=cfg.sampling.enable_thinking)
        sampler = TeacherOnlySampler() if self.teacher_only else make_sampler(cfg, self.renderer)
        self.proxy = Proxy(
            self.renderer,
            sampler,
            max_output_tokens=cfg.sampling.max_output_tokens,
            temperature=cfg.sampling.temperature,
            max_model_len=cfg.sampling.max_model_len,
            episodes_dir=self.run_dir / "episodes",
            image_workers=min(8, cfg.workers.rollout_lanes),
        )
        self.app = make_app(self.proxy)
        self.trainer = None

    async def _serve(self) -> None:
        import uvicorn

        server = uvicorn.Server(uvicorn.Config(self.app, host=self.cfg.proxy_host, port=self.cfg.proxy_port, log_level="warning"))
        self._http_server = server
        await server.serve()

    @property
    def proxy_url(self) -> str:
        return f"http://{self.cfg.proxy_host}:{self.cfg.proxy_port}"

    def _agent_params(self) -> dict[str, Any]:
        a, s = self.cfg.agent, self.cfg.sampling
        params = {"temperature": s.temperature, "image_horizon": a.image_horizon, "max_speed_frac": a.max_speed_frac}
        if a.budget_scale != 1.0:
            params["budget_scale"] = a.budget_scale
        if a.call_budget is not None:
            params["call_budget"] = a.call_budget
        if a.min_env_steps is not None:
            params["min_env_steps"] = a.min_env_steps
        if a.view is not None:
            params["view"] = a.view
        if self.teacher_only:
            params["teacher"] = True
            options = self.cfg.demos.teacher_options()
            if options:  # only when set, so the original demonstrations' jobs are unchanged
                params["teacher_options"] = options
        return params

    async def start(self) -> None:
        """Proxy, workers, and the starting adapter (``model.init_adapter``) in the sampler."""
        self._build()
        self._server = asyncio.create_task(self._serve())
        try:
            await asyncio.sleep(2)
            self._pool = WorkerPool(self.cfg, self.proxy_url, self.run_dir / "workers",
                                    on_restart=self.proxy.jobs.release_worker, teacher_only=self.teacher_only)
            if self.cfg.model.init_adapter and not self.teacher_only:
                await self.proxy.wake(("init", str(self.cfg.model.init_adapter)))
        except BaseException:
            self.stop()
            raise

    def stop(self) -> None:
        if self._pool is not None:
            self._pool.stop()
            self._pool = None
        self._server.cancel()
        shutdown = getattr(self.proxy.sampler, "shutdown", None)
        if shutdown is not None:
            shutdown()

    async def aclose(self) -> None:
        """Let outstanding long polls finish before closing the event loop."""
        try:
            if self._pool is not None:
                self._pool.stop()
                self._pool = None
            await self.proxy.jobs.close()
            self._http_server.should_exit = True
            await self._server
        finally:
            self.stop()

    # ------------------------------------------------------------------ rollouts

    def _jobs(self, groups: list[tuple[str, int]], group_size: int, tag: str) -> list[Job]:
        jobs = []
        for g, (task_dir, seed) in enumerate(groups):
            group_id = f"{tag}-g{g}"
            for k in range(group_size):
                jid = f"{group_id}-e{k}"
                jobs.append(Job(job_id=jid, group_id=group_id, task_dir=task_dir, seed=seed,
                                episode_key=f"{tag}/{jid}-{uuid.uuid4().hex[:6]}", agent=self._agent_params()))
        return jobs

    async def _wait(self, jobs: list[Job]) -> dict[str, dict[str, Any]]:
        results = await self.proxy.jobs.wait_all(
            [j.job_id for j in jobs], self.cfg.workers.episode_timeout_s,
            check_workers=self._pool.check if self._pool is not None else None,
        )
        if self._pool is not None and self.cfg.workers.compact_pairs:
            self._pool.check_pair_buffers()
        return results

    def _queue_order(self, jobs: list[Job]) -> list[Job]:
        """Prioritize likely stragglers within one wave. Never change training or spare selection."""
        workers = self.cfg.workers
        if not workers.longest_first or workers.rollout_lanes == 1 or self.teacher_only:
            return jobs

        def cost(job: Job):
            spec = self.train_tasks.get(job.task_dir)
            return (len(spec.goals), spec.max_env_steps) if spec is not None else (0, 0)

        return sorted(jobs, key=cost, reverse=True)

    def _records(self, jobs: list[Job], results: dict[str, dict[str, Any]]) -> list[dict[str, Any]]:
        records = []
        for job in jobs:
            result = results[job.job_id]
            outcome = outcome_from_result(result)
            if outcome is None:
                logger.warning("dropping %s: %s", job.job_id, result.get("error"))
                self.proxy.store.pop(job.episode_key)
                continue
            reward = episode_reward(outcome, self.cfg.reward.mode, self.cfg.reward.malformed_penalty,
                                    self.cfg.reward.tiebreak_weight)
            path = self.proxy.finish_episode(
                result.get("episode_key", job.episode_key),
                {"job": asdict(job), "outcome": outcome.to_json(), "reward": reward},
            )
            records.append({"job": job, "outcome": outcome, "reward": reward, "path": path, "wall_s": result.get("wall_s"),
                            "teacher_clean": result.get("teacher_clean")})
        return records

    async def rollouts(self, groups: list[tuple[str, int]], group_size: int, tag: str) -> list[dict[str, Any]]:
        """Run every group; returns one record per finished episode (infra errors excluded)."""
        jobs = self._jobs(groups, group_size, tag)
        await self.proxy.jobs.submit(self._queue_order(jobs))
        return self._records(jobs, await self._wait(jobs))

    async def _discard(self, jobs: list[Job]) -> None:
        """Cancel these jobs if still queued, wait for the ones already running, drop all their data."""
        dropped = set(await self.proxy.jobs.cancel_pending([j.job_id for j in jobs]))
        running = [j for j in jobs if j.job_id not in dropped]
        results = await self._wait(running) if running else {}
        for job in jobs:
            self.proxy.store.pop(job.episode_key)
            key = results.get(job.job_id, {}).get("episode_key")
            if key:
                self.proxy.store.pop(key)

    # ------------------------------------------------------------------ steps

    def _log(self, row: dict[str, Any]) -> None:
        with self.metrics_path.open("a") as metrics:
            metrics.write(json.dumps(row) + "\n")
        logger.info("%s", row)

    @property
    def cache_retries(self) -> int:
        return getattr(getattr(self.proxy, "sampler", None), "cache_retries", 0)

    @staticmethod
    def summarize(records: list[dict[str, Any]]) -> dict[str, Any]:
        n = max(len(records), 1)
        calls = sum(r["outcome"].llm_calls for r in records)
        malformed = sum(r["outcome"].malformed_calls for r in records)
        return {
            "episodes": len(records),
            "scored": sum(r["outcome"].status == "scored" for r in records),
            "policy_errors": sum(r["outcome"].status == "policy_error" for r in records),
            "success": sum(r["outcome"].success for r in records) / n,
            "partial": sum(r["outcome"].partial_score for r in records) / n,
            "reach": sum(r["outcome"].reach for r in records) / n,
            "carry": sum(r["outcome"].carry for r in records) / n,
            "reward": sum(r["reward"] for r in records) / n,
            "malformed_rate": malformed / max(calls, 1),
        }

    def _task_path(self, name: str) -> str:
        matches = [p for p in self.train_tasks if Path(p).name == name]
        assert len(matches) == 1, f"schedule task {name!r} matches {len(matches)} train tasks"
        return matches[0]

    def _planned_groups(self, step: int) -> list[tuple[str, int]]:
        if self.schedule is None:
            tasks = self.curriculum.sample_tasks(self.cfg.train.groups_per_step, self.rng)
            return [(t, self.rng.randrange(*self.train_tasks[t].seed_range)) for t in tasks]
        return [(self._task_path(r["task"]), int(r["seed"])) for r in self.schedule if r["step"] == step + 1]

    def _peek_spare_groups(self, n: int) -> list[tuple[str, int]]:
        """The next ``n`` unused spare rows, without using them."""
        assert self.schedule is not None
        last = max(r["step"] for r in self.schedule if not r.get("spare"))
        spares = [r for r in self.schedule if r["step"] > last][self._spares_used : self._spares_used + n]
        return [(self._task_path(r["task"]), int(r["seed"])) for r in spares]

    def _spare_groups(self, n: int) -> list[tuple[str, int]]:
        spares = self._peek_spare_groups(n)
        self._spares_used += len(spares)
        return spares

    def _advantages(self, records: list[dict[str, Any]]) -> tuple[dict[str, float], int]:
        scored = [Scored(r["job"].episode_key, r["job"].group_id, r["reward"], r["outcome"].success)
                  for r in records if r["path"]]
        return group_advantages(scored, self.cfg.train.drop_zero_variance_groups, self.cfg.train.keep)

    @staticmethod
    def per_task(records: list[dict[str, Any]]) -> dict[str, dict[str, float]]:
        out: dict[str, dict[str, float]] = {}
        for r in records:
            stages = ("nearby", "grasp", "lift", "transport")
            d = out.setdefault(Path(r["job"].task_dir).name, {"n": 0, "success": 0.0, "partial": 0.0, "malformed": 0.0,
                                                               **dict.fromkeys(stages, 0.0)})
            d["n"] += 1
            d["success"] += r["outcome"].success
            d["partial"] += r["outcome"].partial_score
            d["malformed"] += r["outcome"].malformed_calls
            for s in stages:
                d[s] += getattr(r["outcome"], s)
        return {k: {"n": d["n"], **{m: round(d[m] / d["n"], 3) for m in d if m != "n"}} for k, d in sorted(out.items())}

    async def train_step(self, step: int) -> None:
        from mrrobo.train.trainer import TrainEpisode, make_trainer

        cfg = self.cfg
        t0 = time.monotonic()
        retries = self.cache_retries
        groups = self._planned_groups(step)
        prestart = self.schedule is not None and cfg.train.prestart_spares and cfg.train.min_kept_groups > 0
        spare_jobs: list[Job] = []
        planned_jobs = self._jobs(groups, cfg.train.group_size, f"step{step:03d}")
        await self.proxy.jobs.submit(self._queue_order(planned_jobs))
        if prestart:  # queued behind the planned jobs; the spares they are is decided below
            ahead = self._peek_spare_groups(cfg.train.min_kept_groups)
            spare_jobs = self._jobs(ahead, cfg.train.group_size, f"step{step:03d}t")
            await self.proxy.jobs.submit(spare_jobs)
        records = self._records(planned_jobs, await self._wait(planned_jobs))
        advantages, dropped = self._advantages(records)
        kept = len({r["job"].group_id for r in records if r["job"].episode_key in advantages})
        topped_up = 0
        need = cfg.train.min_kept_groups - kept if self.schedule is not None else 0
        if prestart:
            n = min(max(need, 0), len(spare_jobs) // cfg.train.group_size)
            used = spare_jobs[: n * cfg.train.group_size]
            await self._discard(spare_jobs[n * cfg.train.group_size :])
            if used:
                self._spares_used += n
                topped_up = n
                records += self._records(used, await self._wait(used))
                advantages, dropped = self._advantages(records)
        elif need > 0:
            extra = self._spare_groups(need)
            if extra:
                topped_up = len(extra)
                records += await self.rollouts(extra, cfg.train.group_size, f"step{step:03d}t")
                advantages, dropped = self._advantages(records)
        rollout_s = time.monotonic() - t0
        promoted = False
        for r in records:
            promoted |= self.curriculum.record(r["job"].task_dir, r["outcome"].success)
        paths = {r["job"].episode_key: r["path"] for r in records}
        batch = [TrainEpisode(paths[k], a) for k, a in advantages.items()]

        logger.info("step %d: %d attempts in %.1fs, %d training episodes, %d dropped groups",
                    step, len(records), rollout_s, len(batch), dropped)
        sleep_start = time.monotonic()
        await self.proxy.sleep()
        t1 = time.monotonic()
        stats: dict[str, Any] = {}
        if batch:
            if self.trainer is None:
                self.trainer = make_trainer(cfg)
                # Resuming in the same run dir: the AdamW state saved with the starting adapter.
                state = self.run_dir / "optimizer" / f"{Path(cfg.model.init_adapter or '').name}.pt"
                if cfg.train.start_step and state.exists():
                    self.trainer.load_optimizer(state)
                    logger.info("optimizer state from %s", state)
            if cfg.workers.gradient_gpu is not None and len(batch) > 1:
                from mrrobo.train.parallel import parallel_step

                more_rollouts = step + 1 < cfg.train.steps or bool(cfg.eval.dev_every_steps)
                with self._pool.release_gpu(cfg.workers.gradient_gpu, resume=more_rollouts):
                    stats = parallel_step(self.trainer, cfg, batch)
            else:
                stats = self.trainer.train_step(batch, cfg.train.importance_ratio_clip, cfg.train.loss,
                                                cfg.train.cispo_max_ratio)
            adapter_dir = self.trainer.save_adapter(self.run_dir / "adapters" / f"step{step + 1:03d}")
            self.trainer.offload()
            self.trainer.save_optimizer(self.run_dir / "optimizer" / f"step{step + 1:03d}.pt")
            await self.proxy.wake((f"step{step + 1:03d}", str(adapter_dir)))
        else:
            await self.proxy.wake()
        tokens = [json.loads((r["path"] / "episode.json").read_text())["num_tokens"] for r in records if r["path"]]
        summary = self.summarize(records)
        done = time.monotonic()
        elapsed = done - t0
        self._log({
            "step": step, **summary, "groups_dropped": dropped, "train_episodes": len(batch),
            "rollout_s": rollout_s, "train_s": done - t1, "step_s": elapsed, "sampler_sleep_s": t1 - sleep_start,
            "infra_errors": (len(groups) + topped_up) * cfg.train.group_size - len(records),
            "cache_retries": self.cache_retries - retries,
            "episodes_per_hour": len(records) / max(rollout_s, 1e-6) * 3600,
            "scored_per_hour": summary["scored"] / max(rollout_s, 1e-6) * 3600,
            "train_episodes_per_hour": len(batch) / max(elapsed, 1e-6) * 3600,
            "mean_tokens": sum(tokens) / max(len(tokens), 1), "curriculum": self.curriculum.state(),
            "promoted": promoted, "groups": len(groups), "topped_up": topped_up,
            "spares_used": self._spares_used, "hours": (time.monotonic() - self.started) / 3600,
            "per_task": self.per_task(records), **{f"train/{k}": v for k, v in stats.items()},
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
        self._log({"dev_step": step, **self.summarize(records), "per_task": self.per_task(records)})

    async def run(self) -> None:
        assert 0 <= self.cfg.train.start_step < self.cfg.train.steps, "train.start_step must be below train.steps"
        await self.start()
        try:
            for step in range(self.cfg.train.start_step, self.cfg.train.steps):
                self._pool.check()
                if self.cfg.eval.dev_every_steps and step % self.cfg.eval.dev_every_steps == 0:
                    await self.dev_eval(step)
                await self.train_step(step)
                hours = (time.monotonic() - self.started) / 3600
                if (self.run_dir / "STOP").exists():  # touch it to end the run after the current step
                    self._log({"stopped_after_step": step, "hours": hours, "reason": "STOP file"})
                    break
                if self.cfg.train.stop_after_hours is not None and hours >= self.cfg.train.stop_after_hours:
                    self._log({"stopped_after_step": step, "hours": hours, "reason": "train.stop_after_hours"})
                    break
            if self.cfg.eval.dev_every_steps:
                await self.dev_eval(self.cfg.train.steps)
        finally:
            await self.aclose()


def run(cfg: RunConfig) -> None:
    asyncio.run(RLRun(cfg).run())
