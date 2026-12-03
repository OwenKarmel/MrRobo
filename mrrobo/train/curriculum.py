"""Curriculum over task levels 0/1/2: unlock the next level once the top one passes a success bar."""

from __future__ import annotations

import random
from collections import deque
from dataclasses import dataclass, field


@dataclass
class Curriculum:
    tasks_by_level: dict[int, list[str]]
    promote_at: float = 0.6
    window: int = 32
    top_share: float = 0.5
    """Fraction of groups drawn from the highest unlocked level; the rest are uniform over levels."""
    unlocked: int = 0
    _recent: deque = field(default_factory=deque)

    def __post_init__(self) -> None:
        self.levels = sorted(lvl for lvl, tasks in self.tasks_by_level.items() if tasks)
        assert self.levels, "no tasks"
        self.unlocked = self.levels[0]
        self._recent = deque(maxlen=self.window)

    def sample_tasks(self, n: int, rng: random.Random) -> list[str]:
        open_levels = [lvl for lvl in self.levels if lvl <= self.unlocked]
        out = []
        for _ in range(n):
            level = self.unlocked if rng.random() < self.top_share else rng.choice(open_levels)
            out.append(rng.choice(self.tasks_by_level[level]))
        return out

    def level_of(self, task: str) -> int:
        return next(lvl for lvl, tasks in self.tasks_by_level.items() if task in tasks)

    def record(self, task: str, success: bool) -> bool:
        """Record one episode; returns True when this promoted the curriculum."""
        if self.level_of(task) != self.unlocked:
            return False
        self._recent.append(success)
        if len(self._recent) == self.window and sum(self._recent) / self.window >= self.promote_at:
            higher = [lvl for lvl in self.levels if lvl > self.unlocked]
            if higher:
                self.unlocked = higher[0]
                self._recent.clear()
                return True
        return False

    def state(self) -> dict:
        return {"unlocked": self.unlocked, "recent_success": (sum(self._recent) / len(self._recent)) if self._recent else None}
