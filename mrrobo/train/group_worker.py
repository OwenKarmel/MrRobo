"""Process-local rollout worker. Only the main thread touches Kit, Warp and PhysX."""

from __future__ import annotations

import logging
import time
from pathlib import Path

import httpx

from mrrobo.embodiments.embodiment import ArenaEmbodiment
from mrrobo.embodiments.group import GroupSim
from mrrobo.embodiments.scene_spec import SceneSpec
from mrrobo.train.lockstep import Lockstep
from mrrobo.train.worker import run_episode

logger = logging.getLogger("mrrobo.group")


def run_group(sim, jobs, proxy, log_root):
    rpc = Lockstep()
    sim.bind(SceneSpec.load(jobs[0]["task_dir"]), len(jobs), rpc)
    start = time.perf_counter()

    def episode(i):
        lane = sim.lanes[i]
        try:
            job = jobs[i]
            if job.get("agent", {}).get("image_horizon") is None:
                job = {**job, "agent": {**job.get("agent", {}), "compact_history": True}}
            result = run_episode(lane, job, proxy, log_root)
        except Exception as exc:
            logger.exception("job %s failed", jobs[i]["job_id"])
            result = {"status": "infra_error", "error": f"{type(exc).__name__}: {exc}"}
        finally:
            lane.close()
        result.update(wall_s=time.perf_counter() - start, env_steps=lane._trial.steps)
        return result

    results = rpc.run(len(jobs), episode, sim)
    logger.info(
        "group=%s attempts=%d steps=%d useful=%d renders=%d reset=%.3f sim=%.3f state=%.3f rgb=%.3f total=%.3f",
        jobs[0]["group_id"],
        len(jobs),
        sim.steps,
        sim.useful,
        sim.renders,
        sim.reset_s,
        sim.sim_s,
        sim.state_s,
        sim.render_s,
        time.perf_counter() - start,
    )
    if sim._env is not None:
        engine = getattr(sim._env.unwrapped.sim, "_ehsbench_accelerator", None)
        if engine is not None:
            counts = engine.counts()
            prev = getattr(sim, "_old_solver_counts", None)
            delta = {key: getattr(counts, key) - getattr(prev, key, 0)
                     for key in ("fused", "graph_steps", "stock")}
            logger.info("group=%s PhysX backend=%s steps=%s", jobs[0]["group_id"], engine.backend, delta)
            sim._old_solver_counts = counts
    return results


def serve(client, args, log_root):
    sim = None
    while True:
        try:
            resp = client.post("/jobs/group", json={"worker": args.worker_id, "limit": args.rollout_lanes})
        except httpx.TransportError:
            time.sleep(5)
            continue
        resp.raise_for_status()
        if resp.status_code == 204:
            continue
        jobs = resp.json()
        first = jobs[0]
        path = Path(first["task_dir"])
        # Teachers use privileged state and a per-policy prelude. Keep their scalar path.
        teacher = first.get("agent", {}).get("teacher")
        if sim is None:
            sim = ArenaEmbodiment(path) if teacher else GroupSim(
                path, args.rollout_lanes, compact_pairs=args.compact_pairs
            )
        if teacher:
            if isinstance(sim, GroupSim) or len(jobs) != 1:
                raise RuntimeError("Cannot switch a grouped worker to teacher mode")
            t = time.perf_counter()
            result = run_episode(sim, first, args.proxy, log_root)
            result["wall_s"] = time.perf_counter() - t
            results = [result]
        else:
            # A simulator failure exits the worker. WorkerPool requeues its leases
            # and starts with a clean Kit process and fresh episode keys.
            results = run_group(sim, jobs, args.proxy, log_root)
        for job, result in zip(jobs, results, strict=True):
            result.update(job_id=job["job_id"], worker=args.worker_id, episode_key=job["episode_key"])
            client.post("/jobs/result", json=result).raise_for_status()
