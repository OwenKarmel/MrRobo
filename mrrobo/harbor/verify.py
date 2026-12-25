"""Score a trusted local Inspect Robots log for analysis.

Generated Harbor tasks use a separate verifier and a private worker export.

``reward`` is the eval headline (binary success); ``partial`` and ``training_reward`` are the
secondary metrics, computed by the same ``mrrobo.reward`` code as training.

    python -m mrrobo.harbor.verify --logs /logs/agent/inspect --out /logs/verifier/reward.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from mrrobo.reward import episode_reward, outcomes_from_eval_log


def find_eval_logs(log_dir: Path) -> list[Path]:
    """EvalLog files (``<task>_<id>.json``) directly under ``log_dir``, oldest first."""
    return sorted((p for p in log_dir.glob("*.json") if p.is_file()), key=lambda p: p.stat().st_mtime)


def score(log_dir: Path) -> dict[str, float]:
    logs = find_eval_logs(log_dir)
    if not logs:
        return {"reward": 0.0, "partial": 0.0, "training_reward": 0.0, "episodes": 0.0}
    outcomes = outcomes_from_eval_log(logs[-1])
    scored = [o for o in outcomes if o.status != "infra_error"]
    if not scored:
        return {"reward": 0.0, "partial": 0.0, "training_reward": 0.0, "episodes": 0.0, "infra_errors": float(len(outcomes))}
    n = len(scored)
    return {
        "reward": sum(o.success for o in scored) / n,
        "partial": sum(o.partial_score for o in scored) / n,
        "training_reward": sum(episode_reward(o) for o in scored) / n,
        "malformed_calls": sum(o.malformed_calls for o in scored) / n,
        "episodes": float(n),
    }


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--logs", required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args(argv)
    result = score(Path(args.logs))
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result))
    print(json.dumps(result))


if __name__ == "__main__":
    main()
