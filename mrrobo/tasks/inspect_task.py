"""inspect-robots task factory for a Harbor task directory (entry point ``mrrobo``).

One scene per seed, one epoch each, so every episode is its own scene in the EvalLog and the
reward module can pair episodes by seed.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any

from mrrobo.embodiments.scene_spec import SceneSpec
from mrrobo.reward import episode_scorers


def parse_seeds(seeds: str | int | Sequence[int]) -> list[int]:
    """``"3"``, ``"0-9"``, ``"1,5,7"`` or a sequence of ints."""
    if isinstance(seeds, int):
        return [seeds]
    if not isinstance(seeds, str):
        return [int(s) for s in seeds]
    out: list[int] = []
    for part in seeds.split(","):
        part = part.strip()
        if "-" in part:
            lo, hi = part.split("-")
            out.extend(range(int(lo), int(hi) + 1))
        elif part:
            out.append(int(part))
    return out


def build_task(spec: SceneSpec, seeds: Sequence[int]) -> Any:
    from inspect_robots import Scene, Task

    scenes = [
        Scene(
            id=f"{spec.task_name}-s{seed}",
            instruction=spec.instruction,
            init_seed=seed,
            metadata={"seed": seed, "task": spec.task_name, "split": spec.split, "level": spec.level},
        )
        for seed in seeds
    ]
    return Task(
        name=spec.task_name,
        scenes=scenes,
        scorer=episode_scorers(spec.arena_env.split(":", 1)[1] if spec.arena_env.startswith("ehsbench:") else None),
        max_steps=spec.max_env_steps,
        metadata={"arena_env": spec.arena_env, "split": spec.split, "level": spec.level},
    )


def mrrobo_task(task_dir: str, seeds: str = "0", **_: Any) -> Any:
    """``inspect-robots run --task mrrobo -T task_dir=<dir> -T seeds=0-9``."""
    return build_task(SceneSpec.load(Path(task_dir)), parse_seeds(seeds))
