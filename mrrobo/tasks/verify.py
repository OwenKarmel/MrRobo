"""Oracle acceptance: a task is accepted only if the scripted oracle solves it on 10 of 10 seeds.

Runs in the Arena runtime on one GPU. Writes ``acceptance.json`` into each task directory and
keeps the oracle's inspect-robots logs as the task's reference trajectories.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path

from mrrobo.embodiments.scene_spec import SceneSpec
from mrrobo.reward import outcomes_from_eval_log

ACCEPT_SEEDS = tuple(range(10))


def verify_task(task_dir: Path, embodiment, seeds: tuple[int, ...] = ACCEPT_SEEDS) -> dict:
    from inspect_robots import eval as inspect_eval

    from mrrobo.embodiments.oracle import OraclePolicy
    from mrrobo.tasks.inspect_task import build_task

    spec = SceneSpec.load(task_dir)
    embodiment.set_scene(spec)
    log_dir = task_dir.parent / "_oracle_logs" / spec.task_name
    logs = inspect_eval(build_task(spec, list(seeds)), OraclePolicy(spec), embodiment, log_dir=str(log_dir), seed=seeds[0])
    outcomes = outcomes_from_eval_log(logs[0])
    solved = [o.seed for o in outcomes if o.success]
    result = {
        "task": spec.task_name,
        "seeds": list(seeds),
        "solved": solved,
        "infra_error_seeds": [o.seed for o in outcomes if o.status == "infra_error"],
        "accepted": sorted(solved) == sorted(seeds),
        "reference_logs": str(log_dir),
    }
    (task_dir / "acceptance.json").write_text(json.dumps(result, indent=2))
    return result


def verify_all(tasks_dir: Path, report: Callable[[list[dict]], None] | None = None) -> list[dict]:
    """Verify every task, write the overall ``acceptance.json`` and pass the results to ``report``.

    Both happen before the embodiment closes: closing the simulator app can end the process.
    """
    from mrrobo.embodiments.embodiment import ArenaEmbodiment

    task_dirs = sorted(p.parent.parent for p in tasks_dir.glob("*/environment/scene.json"))
    assert task_dirs, f"no tasks in {tasks_dir}"
    embodiment = ArenaEmbodiment(task_dirs[0], privileged=True)
    try:
        results = [verify_task(d, embodiment) for d in task_dirs]
        (tasks_dir / "acceptance.json").write_text(json.dumps(results, indent=2))
        if report is not None:
            report(results)
    finally:
        embodiment.close()
    return results
