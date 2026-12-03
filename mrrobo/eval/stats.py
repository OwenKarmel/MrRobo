"""Paired comparison of two checkpoints on the same (task, seed) episodes.

* McNemar's exact test on paired binary success (two-sided binomial on discordant pairs).
* A 95% bootstrap interval for the success-rate difference that resamples whole tasks, since
  episodes within a task are correlated.
"""

from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np

Pair = tuple[str, int]
"""(task, seed)"""


@dataclass(frozen=True)
class PairedResult:
    n_pairs: int
    base_success: float
    new_success: float
    diff: float
    b: int
    """Base succeeded, new failed."""
    c: int
    """Base failed, new succeeded."""
    mcnemar_p: float
    ci_low: float
    ci_high: float

    @property
    def passes_gate3(self) -> bool:
        return self.mcnemar_p < 0.05 and self.ci_low > 0.0 and self.diff > 0


def mcnemar_exact(b: int, c: int) -> float:
    """Two-sided exact McNemar p-value from the discordant counts."""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / 2**n
    return min(1.0, 2 * tail)


def task_bootstrap_ci(
    base: Mapping[Pair, bool], new: Mapping[Pair, bool], n_boot: int = 10_000, alpha: float = 0.05, seed: int = 0
) -> tuple[float, float]:
    """Percentile CI of ``mean(new) - mean(base)`` resampling tasks with replacement."""
    by_task: dict[str, list[float]] = defaultdict(list)
    for pair in base:
        by_task[pair[0]].append(float(new[pair]) - float(base[pair]))
    tasks = sorted(by_task)
    sums = np.array([sum(by_task[t]) for t in tasks])
    counts = np.array([len(by_task[t]) for t in tasks])
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(tasks), size=(n_boot, len(tasks)))
    diffs = sums[idx].sum(axis=1) / counts[idx].sum(axis=1)
    return float(np.quantile(diffs, alpha / 2)), float(np.quantile(diffs, 1 - alpha / 2))


def compare(base: Mapping[Pair, bool], new: Mapping[Pair, bool], **bootstrap_kwargs) -> PairedResult:
    """Compare two checkpoints scored on exactly the same (task, seed) pairs."""
    assert set(base) == set(new), "checkpoints must be scored on the same (task, seed) pairs"
    b = sum(1 for p in base if base[p] and not new[p])
    c = sum(1 for p in base if new[p] and not base[p])
    n = len(base)
    base_rate = sum(base.values()) / n
    new_rate = sum(new.values()) / n
    low, high = task_bootstrap_ci(base, new, **bootstrap_kwargs)
    return PairedResult(n, base_rate, new_rate, new_rate - base_rate, b, c, mcnemar_exact(b, c), low, high)
