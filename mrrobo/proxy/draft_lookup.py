"""GPU suffix lookup for vLLM's V2 rejection sampler.

A draft contains ordinary token IDs. A hash hit alone is insufficient to
select a continuation. Check each complete key, then select its longest
matching suffix. Only vLLM's target model can accept a draft.
"""

from __future__ import annotations

import numpy as np
import torch
import triton
import triton.language as tl


@triton.jit
def _lookup(
    ids, counts, sampled, mapping, previous,
    buckets, lengths, keys, drafts, powers, out,
    stride: tl.constexpr, limit: tl.constexpr, width: tl.constexpr,
    capacity: tl.constexpr, slots: tl.constexpr, k: tl.constexpr, block: tl.constexpr,
):
    i = tl.program_id(0)
    row = tl.load(mapping + i).to(tl.int64)
    end = tl.load(counts + row).to(tl.int32)
    ok = (tl.load(sampled + i) > 0) & (end > 0) & (end < limit)
    # Most recent token first, so each prefix of v is a potential match.
    w = tl.arange(0, width)
    pos = end - 1 - w
    v = tl.load(ids + row * stride + pos, mask=ok & (pos >= 0), other=-1).to(tl.int32)
    hashes = tl.cumsum((v + 1).to(tl.int64) * tl.load(powers + w), axis=0)
    bucket = (hashes & (slots - 1)).to(tl.int32)
    col = tl.arange(0, capacity)
    index = tl.load(buckets + bucket[:, None] * capacity + col[None, :])
    n = tl.load(lengths + index, mask=index > 0, other=0)
    possible = (n == w[:, None] + 1) & (n <= end) & ok
    inside = w[None, None, :] < n[:, :, None]
    candidate = tl.load(
        keys + index[:, :, None] * width + w[None, None, :],
        mask=possible[:, :, None] & inside, other=-1,
    )
    mismatch = tl.sum(((candidate != v[None, None, :]) & inside).to(tl.int32), axis=2)
    valid = possible & (mismatch == 0)
    longest = tl.max(tl.max(tl.where(valid, n, 0), axis=1), axis=0)
    chosen = tl.max(tl.max(tl.where(valid & (n == longest), index, 0), axis=1), axis=0)
    d = tl.arange(0, block)
    values = tl.load(drafts + chosen * k + d, mask=(chosen > 0) & (d < k) & (end + d < limit), other=-1)
    # V2 uses a fixed-width output. Match its n-gram speculator's padding
    # convention for unknown continuations and incomplete prefill rows.
    values = tl.where(values >= 0, values.to(tl.int64), tl.load(previous + row))
    tl.store(out + i * k + d, values, mask=d < k)


class DraftLookup:
    def __init__(self, proposer, device):
        self.k = proposer.k
        self.limit = proposer.limit
        self.width = triton.next_power_of_2(proposer.window)
        count = len(proposer.table) + 1
        self.slots = triton.next_power_of_2(4 * count)
        powers = np.array([pow(1000003, i, self.slots) for i in range(self.width)], dtype=np.int64)
        keys = np.full((count, self.width), -1, dtype=np.int32)
        lengths = np.zeros(count, dtype=np.int32)
        drafts = np.full((count, self.k), -1, dtype=np.int32)
        for i, suffix in enumerate(proposer.table, 1):
            keys[i, : len(suffix)] = suffix[::-1]
            lengths[i] = len(suffix)
            proposal = proposer._draft(np.asarray(suffix), self.k)
            drafts[i, : len(proposal)] = proposal

        bucket = ((keys[1:] + 1) @ powers) % self.slots
        occupancy = np.bincount(bucket, minlength=self.slots)
        self.capacity = triton.next_power_of_2(int(occupancy.max()))
        if self.capacity * self.width**2 > 8192:
            raise ValueError("Draft lookup tile too large. Rebuild with a shorter suffix window.")
        # Row zero is reserved for misses. Keep every colliding key.
        buckets = np.zeros((self.slots, self.capacity), dtype=np.int32)
        occupancy.fill(0)
        for i, slot in enumerate(bucket, 1):
            buckets[slot, occupancy[slot]] = i
            occupancy[slot] += 1
        self.data = [torch.as_tensor(x, device=device) for x in (buckets, lengths, keys, drafts, powers)]

    def fill(self, ids, counts, sampled, mapping, previous, output):
        n = output.shape[0]
        if not n:
            return
        if (
            ids.ndim != 2 or ids.stride(1) != 1 or ids.shape[1] < self.limit
            or output.shape != (n, self.k) or not output.is_contiguous()
            or any(x.ndim != 1 or x.stride(0) != 1 for x in (counts, sampled, mapping, previous))
            or min(sampled.numel(), mapping.numel()) < n
            or min(counts.numel(), previous.numel()) < ids.shape[0]
        ):
            raise ValueError("Incompatible vLLM request state layout")
        _lookup[(n,)](
            ids, counts, sampled, mapping, previous, *self.data, output,
            ids.stride(0), self.limit, self.width, self.capacity, self.slots, self.k,
            triton.next_power_of_2(self.k), num_warps=1,
        )
