"""One LLM-agent episode inside a Harbor task container, run exactly as a training worker runs it.

``MrroboAgent`` calls this instead of ``inspect-robots run`` so a Harbor trial and a training
rollout share one code path: :func:`mrrobo.train.worker.run_episode` (same agent policy, task
builder, embodiment and outcome scoring). The outcome is written to ``<out>/result.json`` for
the task's verifier::

    python -m mrrobo.harbor.episode --task-dir /task --seed 0 \
        --base-url http://127.0.0.1:8400/v1 --episode-key harbor/banana_in_bowl-s0-1a2b3c4d \
        --agent '{"temperature": 1.0, "image_horizon": 6, "max_speed_frac": 0.3}' --out /logs/agent/mrrobo
"""

from __future__ import annotations

import argparse
import json
import logging
import time
import traceback
from pathlib import Path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--task-dir", default="/task")
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--base-url", required=True, help="the policy proxy's OpenAI-compatible URL (ends in /v1)")
    parser.add_argument("--episode-key", required=True)
    parser.add_argument("--agent", default="{}", help="JSON agent settings, as the proxy sends them to workers")
    parser.add_argument("--out", default="/logs/agent/mrrobo")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")

    from mrrobo.embodiments.embodiment import ArenaEmbodiment
    from mrrobo.train.worker import run_episode

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    proxy = args.base_url.rstrip("/").removesuffix("/v1")
    job = {"task_dir": args.task_dir, "seed": args.seed, "episode_key": args.episode_key, "agent": json.loads(args.agent)}
    t0 = time.monotonic()
    try:
        embodiment = ArenaEmbodiment(Path(args.task_dir), device="cuda:0")
        result = run_episode(embodiment, job, proxy, out / "inspect")
    except Exception as exc:  # recorded for the verifier, which scores it as a failure
        logging.getLogger("mrrobo.harbor.episode").error("episode failed: %s", traceback.format_exc())
        result = {"status": "infra_error", "error": f"{type(exc).__name__}: {exc}"}
    result.update(episode_key=args.episode_key, seed=args.seed, wall_s=time.monotonic() - t0)
    (out / "result.json").write_text(json.dumps(result, indent=2, default=str) + "\n")
    return 0 if result["status"] != "infra_error" else 1


if __name__ == "__main__":
    import os
    import sys

    code = main()
    logging.shutdown()
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(code)  # Isaac Sim's app can hang in interpreter shutdown; the result is already written
