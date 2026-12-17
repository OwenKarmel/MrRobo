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
    buckets, lengths, keys, drafts, powers, out, matched,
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
    if matched is not None:
        tl.store(matched + i, longest)
    chosen = tl.max(tl.max(tl.where(valid & (n == longest), index, 0), axis=1), axis=0)
    d = tl.arange(0, block)
    values = tl.load(drafts + chosen * k + d, mask=(chosen > 0) & (d < k) & (end + d < limit), other=-1)
    # V2 uses a fixed-width output. Match its n-gram speculator's padding
    # convention for unknown continuations and incomplete prefill rows.
    values = tl.where(values >= 0, values.to(tl.int64), tl.load(previous + row))
    tl.store(out + i * k + d, values, mask=d < k)


@triton.jit
def _recent(
    ids, counts, sampled, mapping, matched, out,
    stride: tl.constexpr, limit: tl.constexpr, vocab: tl.constexpr,
    k: tl.constexpr, block: tl.constexpr, span: tl.constexpr,
):
    i = tl.program_id(0)
    row = tl.load(mapping + i).to(tl.int64)
    end = tl.load(counts + row).to(tl.int32)
    if (tl.load(sampled + i) <= 0) | (end < k + 4) | (end >= limit):
        return
    history = ids + row * stride
    # Only compare past occurrences with all k subsequent tokens committed.
    gap = tl.arange(0, span) + k
    stop = end - gap
    length = tl.full((span,), 0, tl.int32)
    for j in tl.static_range(16):
        valid = (length == j) & (stop > j) & (gap <= span)
        previous = tl.load(history + stop - 1 - j, valid, -1)
        wanted = tl.load(history + end - 1 - j, end > j, -2)
        length += (valid & (previous == wanted)).to(tl.int32)
    # Give recent tool arguments a two-token preference over the table.
    # Within a request, prefer longer matches, then more recent ones.
    score = tl.max(tl.where(length >= 4, length * span + span - gap, 0), axis=0)
    if (score > 0) & (score // span + 2 >= tl.load(matched + i)):
        lag = span - score % span
        d = tl.arange(0, block)
        inside = (d < k) & (end + d < limit)
        tokens = tl.load(history + end - lag + d, inside, 0)
        # A multimodal placeholder outside the vocabulary invalidates the draft.
        if tl.sum(((tokens < 0) | (tokens >= vocab)).to(tl.int32), axis=0) == 0:
            tl.store(out + i * k + d, tokens, inside)


class DraftLookup:
    def __init__(self, proposer, device, *, local=False):
        self.k = proposer.k
        self.limit = proposer.limit
        self.local = local
        self.vocab = proposer.vocab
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
        matched = torch.empty(n, device=output.device, dtype=torch.int32) if self.local else None
        _lookup[(n,)](
            ids, counts, sampled, mapping, previous, *self.data, output, matched,
            ids.stride(0), self.limit, self.width, self.capacity, self.slots, self.k,
            triton.next_power_of_2(self.k), num_warps=1,
        )
        if self.local:
            _recent[(n,)](
                ids, counts, sampled, mapping, matched, output, ids.stride(0),
                self.limit, self.vocab, self.k, triton.next_power_of_2(self.k), 4096,
                num_warps=8,
            )
