"""Group-relative advantages (GRPO-style): reward minus the group mean, no std scaling."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterable
from dataclasses import dataclass


@dataclass(frozen=True)
class Scored:
    key: str
    group_id: str
    reward: float


def group_advantages(episodes: Iterable[Scored], drop_constant_groups: bool = True) -> tuple[dict[str, float], int]:
    """Advantage per episode key, and how many groups were dropped for having no reward spread.

    A group whose rollouts all score the same contributes no gradient, only training tokens.
    """
    groups: dict[str, list[Scored]] = defaultdict(list)
    for ep in episodes:
        groups[ep.group_id].append(ep)
    out: dict[str, float] = {}
    dropped = 0
    for members in groups.values():
        rewards = [m.reward for m in members]
        mean = sum(rewards) / len(rewards)
        if drop_constant_groups and max(rewards) - min(rewards) < 1e-9:
            dropped += 1
            continue
        for m in members:
            out[m.key] = m.reward - mean
    return out, dropped
