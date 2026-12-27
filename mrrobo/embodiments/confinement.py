"""Gates at the last Inspect Robots boundary before motion, independent of the policy."""

from dataclasses import dataclass
from math import inf

import numpy as np


def axis_allowed(request, target, low, high):
    """Check every axis after clipping, including the finiteness of the original request."""
    return (
        (request > -inf)
        & (request < inf)
        & (low > -inf)
        & (high < inf)
        & (low <= target)
        & (target <= high)
    )


def checked_target(data, low, high, shape: tuple[int, ...]) -> np.ndarray:
    """Accept only numeric vectors of the declared shape. Never broadcast agent data."""
    raw = np.asarray(data)
    low = np.asarray(low, dtype=np.float64)
    high = np.asarray(high, dtype=np.float64)
    if (
        raw.dtype.kind not in "iuf"
        or raw.shape != shape
        or low.shape != shape
        or high.shape != shape
    ):
        raise ValueError(f"expected numeric target and bounds of shape {shape}")
    request = raw.astype(np.float64, copy=False)
    target = np.clip(request, low, high)
    if not axis_allowed(request, target, low, high).all():
        raise ValueError("invalid target or workspace bounds")
    return target


@dataclass(frozen=True)
class Trial:
    """A synchronous step reserves its slot before calling the simulator.

    Only a successful reset or nonterminal step can open the gate. A failed
    simulator call or invalid action therefore leaves the trial closed.
    """

    steps: int = 0
    live: bool = False

    def reserve(self, limit: int) -> tuple[bool, "Trial"]:
        return self.live and self.steps < limit, Trial(self.steps + 1)

    def finish(self, terminated: bool, truncated: bool, stop: bool) -> "Trial":
        return Trial(self.steps, not (terminated or truncated or stop))
