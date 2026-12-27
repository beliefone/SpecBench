"""Static tensor contract for the aligned proposer, independent of vLLM/Triton.

Token IDs are nonnegative. Each physical row stores a committed prefix followed
by arbitrary capacity. "rows" maps logical requests to physical slots (-1 for
inactive). Only "sampled" uses logical order. No operation branches on a device
value. This module is a portability and conformance target, not a fast kernel.
"""

from __future__ import annotations

import torch
from torch import nn
from torch.nn.functional import pad


def _read(ids, pos):
    """Gather arbitrary [batch, ...] indices. Caller masks out-of-range values."""
    safe = pos.clamp(0, ids.shape[1] - 1)
    return ids.gather(1, safe.reshape(ids.shape[0], -1)).reshape(pos.shape)


def _local(ids, size, last, col, offset):
    # The last eight tokens, oldest first. The two different padding symbols
    # ensure a short history cannot extend a match beyond the start of a row.
    dist = torch.arange(7, -1, -1, device=ids.device)
    tail = torch.where(size > dist, _read(ids, size - 1 - dist), -2)
    windows = pad(ids, (8, 0), value=-1).unfold(1, 9, 1)
    same = windows[:, :, 1:] == tail[:, None, :]
    exact = torch.where(same[:, :, -5:], 5, dist[-5:]).amin(-1)
    head = same[:, :, -3:].sum(-1)
    older = tail[:, None, :5]
    left = (windows[:, :, :5] == older).sum(-1)
    right = (windows[:, :, 2:7] == older).sum(-1)
    context = torch.maximum(same.sum(-1), head + torch.maximum(left, right) - 1)
    width = ids.shape[1]
    rank = (exact * 16 + context) * width + col
    winner = torch.where((exact > 0) & (col < size - 1), rank, -1).amax(1, True)
    pos = winner % width + 1 + offset
    valid = (winner >= 0) & (pos < size)
    return torch.where(valid, _read(ids, pos), last), winner >= 32 * width


class TensorProposer(nn.Module):
    def __init__(self, k=12, *, rewrite=True):
        super().__init__()
        if not 1 <= k <= 32:
            raise ValueError("K must be between 1 and 32")
        self.k = k
        self.rewrite = rewrite

    def forward(self, tokens, rows, lengths, prompts, sampled, last_ids):
        """Return a [B,K] int64 draft and [B] int32 actions (lookup, copy, edit)."""
        width = tokens.shape[1]
        if not 1 <= width <= 8192:
            raise ValueError("Expected 1..8192 columns")
        slot = rows.clamp_min(0).long()

        def select(values):
            return values.index_select(0, slot).long()[:, None]

        size, p, last = select(lengths), select(prompts), select(last_ids)
        m = size - p
        col = torch.arange(width, device=tokens.device)[None, :]
        offset = torch.arange(self.k, device=tokens.device)[None, :]
        ids = tokens.index_select(0, slot)
        ids = torch.where(col < size, ids, -1)
        lookup, duplicate = _local(ids, size, last, col, offset)

        # Anchor by the longest prefix of at most six generated tokens.
        t = torch.arange(6, device=tokens.device)
        spans = pad(ids, (0, 5), value=-1).unfold(1, 6, 1)
        key = _read(ids, p + t)
        eq = (spans == key[:, None, :]) & (col[:, :, None] + t < p[:, :, None])
        score = torch.where(eq & (t < m[:, :, None]), 6, t).amin(-1)
        win = (score * width + col).amax(1, True)
        start = win % width

        # First disagreement, then score all 16 small replacement pairs.
        before = _read(ids, start + col)
        after = _read(ids, p + col)
        diff = (start + col >= p) | (before != after)
        d = torch.where((col < m) & diff, col, m).amin(1, True)
        pair_id = torch.arange(16, device=tokens.device)[None, :]
        a, b = pair_id // 4 + 1, pair_id % 4 + 1
        x = (start + d + a)[:, :, None] + t[:5]
        y = (p + d + b)[:, :, None] + t[:5]
        valid = (x < p[:, :, None]) & (y < size[:, :, None])
        eq = valid & (_read(ids, x) == _read(ids, y))
        support = torch.where(eq, 5, t[:5]).amin(-1)
        rank = support * 256 + (8 - a - b) * 16 + 15 - pair_id
        best = torch.where(support >= 2, rank, 0).amax(1, True)
        pair = 15 - best % 16
        old, new = pair // 4 + 1, pair % 4 + 1

        # Count overlapping, complete occurrences in the generated prefix.
        u = t[:4]
        replacement = _read(ids, p + d + u)
        equal = spans[:, :, :4] == replacement[:, None, :]
        hit = (equal | (u >= new[:, :, None])).all(-1)
        hits = (hit & (col >= p + d) & (col + new <= size)).sum(1, True)
        cursor = start + m + torch.where(best > 0, hits * (old - new), 0)
        agree = _read(ids, cursor - 1 - t) == _read(ids, size - 1 - t)
        matches = agree & (t < cursor) & (t < m)
        near = matches.sum(1, True)
        active = (rows[:, None] >= 0) & (sampled[:, None] > 0)
        trust = (
            active
            & (win >= 2 * width)
            & (cursor > 0)
            & (cursor < p)
            & (near >= m.clamp_max(3))
            & (matches[:, :1] | ((near >= 5) & ~duplicate))
        )

        # Apply at most one edit. Regenerate all state on the next call.
        probe = (cursor + offset)[:, :, None] + u
        pattern = _read(ids, start + d + u)
        eq = _read(ids, probe) == pattern[:, None, :]
        hit = ((eq & (probe < p[:, :, None])) | (u >= old[:, :, None])).all(-1)
        pivot = torch.where(hit, offset, self.k).amin(1, True)
        changed = (best > 0) & (pivot < self.k) & self.rewrite
        insert = changed & (offset >= pivot) & (offset < pivot + new)
        shift = torch.where(changed & (offset >= pivot + new), old - new, 0)
        pos = cursor + offset + shift
        copied = torch.where((pos >= 0) & (pos < p), _read(ids, pos), last)
        edited = _read(ids, p + d + offset - pivot)
        aligned = torch.where(insert, edited, copied)
        fallback = torch.where(active, lookup, last)
        draft = torch.where(trust, aligned, fallback)
        action = trust.int() * (1 + changed.int())
        return torch.where(rows[:, None] < 0, 0, draft), action[:, 0]
