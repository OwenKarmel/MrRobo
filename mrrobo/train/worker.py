"""Simulator worker: polls the proxy for jobs and runs each as one inspect-robots episode.

Runs inside the Arena runtime (``mrrobo-worker`` image or the Arena venv), pinned to one GPU by
the launcher. The policy uses Inspect Robots' conversation loop with MrRobo's public
observation and tool filter. Only the trusted proxy receives the episode key.

    python -m mrrobo.train.worker --proxy http://127.0.0.1:8400 --worker-id g0w1
"""

from __future__ import annotations

import argparse
import dataclasses
import logging
import os
import tempfile
import time
import traceback
import zlib
from pathlib import Path
from typing import Any

import httpx
import numpy as np

from mrrobo.embodiments.scene_spec import SceneSpec
from mrrobo.reward import outcomes_from_eval_log

logger = logging.getLogger("mrrobo.worker")


def _teacher(agent: dict[str, Any], transport: httpx.BaseTransport | None) -> bool:
    enabled = agent.get("teacher", False)
    if type(enabled) is not bool or (enabled and transport is not None):
        raise ValueError("teacher must be a boolean and cannot be enabled on an isolated transport")
    return enabled


def make_agent(
    proxy: str, episode_key: str, agent: dict[str, Any], spec: SceneSpec | None = None,
    *, transport: httpx.BaseTransport | None = None,
) -> Any:
    """The model policy, or with ``agent["teacher"]`` the scripted oracle driving Inspect
    (:mod:`mrrobo.train.teacher`), which needs ``spec``; ``agent["teacher_options"]`` are its
    :class:`~mrrobo.train.teacher.TeacherOptions`."""
    from mrrobo.train.inspect_policy import KEY_ENV, ModelPolicy

    kwargs: dict[str, Any] = {"transport": transport}
    cls: Any = ModelPolicy
    if _teacher(agent, transport):
        from mrrobo.train.teacher import teacher_policy_class

        if spec is None:
            raise ValueError("a teacher agent needs the task's scene spec")
        cls, kwargs = teacher_policy_class(), {"spec": spec, "teacher_options": agent.get("teacher_options")}
    compact = agent.get("compact_history") and not agent.get("teacher")
    if compact:
        if agent.get("image_horizon") is not None:
            raise ValueError("Image prefix reuse requires full history")
        kwargs["wire_capture"] = False
    policy = cls(
        **kwargs,
        model="mrrobo",
        base_url=f"{proxy.rstrip('/')}/v1",
        api_key_env=KEY_ENV,
        env={KEY_ENV: episode_key if transport is None else ""},
        max_llm_calls=int(agent.get("max_tool_calls", 15)),
        temperature=float(agent.get("temperature", 1.0)),
        image_horizon=agent.get("image_horizon"),
        max_speed_frac=float(agent.get("max_speed_frac", 0.3)),
        depth="off",
        timeout_s=float(agent.get("timeout_s", 600.0)),
        max_retries=5,
    )
    if compact:
        from mrrobo.proxy.history import PrefixClient

        policy._client = PrefixClient(policy._client)
    return policy


def episode_view(mode: str | None, task: str, seed: int) -> dict[str, Any] | None:
    """The scene-camera setting of one episode, a function of the task and seed. A worker's camera
    keeps its last pose, so a job without a mode puts the nominal one back."""
    key = [zlib.crc32(task.encode()), seed]
    if mode == "mixed":
        mode = "nominal" if np.random.default_rng([*key, 1]).random() < 0.25 else "random"
    return {"mode": mode or "nominal", "seed": key}


def run_episode(
    embodiment: Any, job: dict[str, Any], proxy: str, log_root: Path,
    *, transport: httpx.BaseTransport | None = None,
) -> dict[str, Any]:
    from inspect_robots import eval as inspect_eval

    from mrrobo.tasks.inspect_task import build_task

    spec = SceneSpec.load(Path(job["task_dir"]))
    params = job.get("agent", {})
    scale = float(params.get("budget_scale", 1.0))
    if scale != 1.0:
        spec = dataclasses.replace(spec, max_tool_calls=min(45, round(spec.max_tool_calls * scale)),
                                   max_env_steps=round(spec.max_env_steps * scale))
    if params.get("call_budget"):
        spec = dataclasses.replace(spec, max_tool_calls=int(params["call_budget"]))
    if params.get("min_env_steps"):
        spec = dataclasses.replace(spec, max_env_steps=max(spec.max_env_steps, int(params["min_env_steps"])))
    embodiment.set_scene(spec)
    embodiment.view = episode_view(params.get("view"), spec.task_name, int(job["seed"]))
    # The teacher reads the privileged planning snapshot (computed lazily, only when read).
    embodiment.privileged = _teacher(params, transport)
    task = build_task(spec, [int(job["seed"])])
    agent = {**job.get("agent", {}), "max_tool_calls": spec.max_tool_calls}
    if agent.get("teacher_options") is not None:  # the teacher's deliberate misses follow the episode seed
        agent["teacher_options"] = {**agent["teacher_options"], "seed": int(job["seed"])}
    policy = make_agent(proxy, job["episode_key"], agent, spec, transport=transport)
    embodiment.prelude = getattr(policy, "start_pose", None)
    log_dir = log_root / job["episode_key"].replace("/", "__")
    logs = inspect_eval(
        task,
        policy,
        embodiment,
        log_dir=str(log_dir),
        seed=int(job["seed"]),
        # MRROBO_STORE_FRAMES=1 keeps camera frames (about 120 MB an episode), e.g. for videos.
        store_frames=os.environ.get("MRROBO_STORE_FRAMES") == "1",
        store_actions=False,
        store_records=False,
    )
    outcomes = outcomes_from_eval_log(logs[0])
    assert len(outcomes) == 1, f"expected one trial, got {len(outcomes)}"
    outcome = outcomes[0]
    result = {"status": outcome.status, "outcome": outcome.to_json(), "log_dir": str(log_dir)}
    if hasattr(policy, "transport"):  # teacher: whether every teacher call was accepted
        result["teacher_clean"] = policy.transport.clean
    return result


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--proxy", required=True)
    parser.add_argument("--worker-id", required=True)
    parser.add_argument("--log-root", default=str(Path(tempfile.gettempdir()) / "mrrobo-logs"))
    parser.add_argument("--rollout-lanes", type=int, default=1)
    parser.add_argument("--compact-pairs", action="store_true")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format=f"[{args.worker_id}] %(asctime)s %(message)s")

    from mrrobo.embodiments.embodiment import ArenaEmbodiment

    embodiment: ArenaEmbodiment | None = None
    client = httpx.Client(base_url=args.proxy, timeout=60.0)
    log_root = Path(args.log_root)
    if args.rollout_lanes > 1:
        from mrrobo.train.group_worker import serve

        serve(client, args, log_root)
        return
    while True:
        try:
            resp = client.post("/jobs/next", json={"worker": args.worker_id})
        except httpx.TransportError:
            time.sleep(5)
            continue
        if resp.status_code == 204:
            continue
        job = resp.json()
        t0 = time.monotonic()
        try:
            if embodiment is None:
                embodiment = ArenaEmbodiment(Path(job["task_dir"]), device="cuda:0")
            result = run_episode(embodiment, job, args.proxy, log_root)
        except Exception as exc:  # an episode failure must not kill the worker
            logger.error("job %s failed: %s", job["job_id"], traceback.format_exc())
            result = {"status": "infra_error", "error": f"{type(exc).__name__}: {exc}"}
        result.update(job_id=job["job_id"], worker=args.worker_id, wall_s=time.monotonic() - t0)
        client.post("/jobs/result", json=result)


if __name__ == "__main__":
    main()
