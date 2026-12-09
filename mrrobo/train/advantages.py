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
    success: bool | None = None


def group_advantages(
    episodes: Iterable[Scored], drop_constant_groups: bool = True, keep: str = "reward_spread"
) -> tuple[dict[str, float], int]:
    """Advantage per episode key, and how many groups were dropped.

    A group whose rollouts all score the same contributes no gradient, only training tokens.
    ``keep="success_spread"`` also drops groups whose tries all succeeded or all failed, even if
    their rewards differ (partial credit, malformed-call penalties), so those terms alone never
    make a group train.
    """
    groups: dict[str, list[Scored]] = defaultdict(list)
    for ep in episodes:
        groups[ep.group_id].append(ep)
    out: dict[str, float] = {}
    dropped = 0
    for members in groups.values():
        rewards = [m.reward for m in members]
        mean = sum(rewards) / len(rewards)
        no_spread = max(rewards) - min(rewards) < 1e-9
        if keep == "success_spread":
            no_spread = no_spread or len({bool(m.success) for m in members}) < 2
        if (drop_constant_groups or keep == "success_spread") and no_spread:
            dropped += 1
            continue
        for m in members:
            out[m.key] = m.reward - mean
    return out, dropped
