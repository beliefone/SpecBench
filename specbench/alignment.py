"""Stateless GPU prompt alignment and locally learned short replacements.

Only the prompt and already committed tokens are visible. A request never uses
state from a previous occupant of its row. The base kernel first writes a valid
context N-gram draft. One additional CTA per request may replace that draft.
"""

from __future__ import annotations

import torch
from vllm.triton_utils import tl, triton
from vllm.v1.worker.gpu.spec_decode.ngram.speculator import NgramGPUSpeculator

from .gpu import launch as context_launch


@triton.jit
def _align_kernel(
    tokens,
    stride,
    rows,
    lengths,
    prompt_lengths,
    sampled,
    dst,
    actions,
    K: tl.constexpr,
    ROUND_K: tl.constexpr,
    W: tl.constexpr,
    REWRITE: tl.constexpr,
):
    b = tl.program_id(0)
    row = tl.load(rows + b).to(tl.int64)
    tl.store(actions + b, 0)
    if row < 0:
        return
    length = tl.load(lengths + row).to(tl.int32)
    prompt = tl.load(prompt_lengths + row).to(tl.int32)
    m = length - prompt
    if (tl.load(sampled + b) <= 0) | (m < 2) | (prompt < 2):
        return
    src = tokens + row * stride
    out = src + prompt
    i = tl.arange(0, W)
    # Identify where the output started inside the prompt. Rank by exact
    # prefix match, with the latest prompt offset as the deterministic tie.
    score = tl.full((W,), 0, tl.int32)
    for t in tl.static_range(6):
        key = tl.load(out + t, mask=t < m, other=-1)
        x = tl.load(src + i + t, mask=i + t < prompt, other=-2)
        score += ((score == t) & (key == x)).to(tl.int32)
    win = tl.max(score * W + i, axis=0)
    anchor = win % W
    if win < 2 * W:
        return
    # Find the first divergence from the candidate source span.
    y = tl.load(out + i, mask=i < m, other=-1)
    x = tl.load(src + anchor + i, mask=anchor + i < prompt, other=-2)
    d = tl.min(tl.where((i < m) & (x != y), i, m), axis=0)
    # Test the 16 pairs of phrase lengths (a,b) in [1..4]^2. Require
    # at least two following tokens of matching context before learning.
    j = tl.arange(0, 16)
    a = j // 4 + 1
    c = j % 4 + 1
    run = tl.full((16,), 0, tl.int32)
    for t in tl.static_range(5):
        pos = anchor + d + a + t
        before = tl.load(src + pos, mask=pos < prompt, other=-1)
        after = tl.load(out + d + c + t, mask=d + c + t < m, other=-2)
        run += ((run == t) & (before == after)).to(tl.int32)
    candidates = tl.where(run >= 2, run * 256 + (8 - a - c) * 16 + 15 - j, 0)
    best = tl.max(candidates, axis=0)
    pair = 15 - best % 16
    old = pair // 4 + 1
    new = pair % 4 + 1

    # Infer net drift from the count of complete replacement phrases. This
    # estimate is distrusted if the recent committed suffix disagrees.
    cursor = anchor + m
    if (best > 0) & (old != new):
        hits = (i >= d) & (i + new <= m)
        for t in tl.static_range(4):
            at = tl.load(out + i + t, mask=i + t < m, other=-1)
            symbol = tl.load(out + d + t, mask=d + t < m, other=-2)
            hits = hits & ((t >= new) | (at == symbol))
        cursor += tl.sum(hits.to(tl.int32), axis=0) * (old - new)
    if (cursor <= 0) | (cursor >= prompt):
        return
    near = tl.arange(0, 8)
    earlier = tl.load(src + cursor - near - 1, mask=near < cursor, other=-1)
    recent = tl.load(out + m - near - 1, mask=near < m, other=-2)
    matches = tl.sum(((near < 6) & (earlier == recent)).to(tl.int32), axis=0)
    if matches < tl.minimum(3, m):
        return
    last = tl.load(out + m - 1)
    if tl.load(src + cursor - 1) != last:
        if matches < 5:
            return
        # A fresh, exact two-token local match beats a misaligned cursor.
        u = tl.load(src + i, mask=i + 2 < length, other=-1)
        v = tl.load(src + i + 1, mask=i + 2 < length, other=-1)
        duplicate = (u == tl.load(out + m - 2)) & (v == last)
        if tl.max(duplicate.to(tl.int32), axis=0) > 0:
            return
    offset = tl.arange(0, ROUND_K)
    # At most one edit in this proposal. Recompute the next step using only
    # committed history, even if the verifier stopped in the middle of it.
    hit = offset < K
    for t in tl.static_range(4):
        trial = tl.load(
            src + cursor + offset + t, mask=cursor + offset + t < prompt, other=-1
        )
        pattern = tl.load(src + anchor + d + t, mask=anchor + d + t < prompt, other=-2)
        hit = hit & ((t >= old) | (trial == pattern))
    pivot = tl.min(tl.where(hit, offset, K), axis=0)
    changed = (best > 0) & (pivot < K) & REWRITE
    insert = changed & (offset >= pivot) & (offset < pivot + new)
    advance = tl.where(changed & (offset >= pivot + new), old - new, 0)
    p = cursor + offset + advance
    raw = tl.load(src + p, mask=(p >= 0) & (p < prompt), other=0)
    fill = tl.where((p >= 0) & (p < prompt), raw, last)
    edited = tl.load(out + d + offset - pivot, mask=insert, other=0)
    tl.store(dst + b * K + offset, tl.where(insert, edited, fill), mask=offset < K)
    tl.store(actions + b, tl.where(changed, 2, 1))


def launch(
    tokens,
    rows,
    lengths,
    prompt_lengths,
    sampled,
    last_ids,
    dst,
    scratch,
    actions,
    *,
    rewrite=True,
):
    n, k = dst.shape
    if not n:
        return dst
    width = max(16, triton.next_power_of_2(tokens.shape[1]))
    if width > 8192 or not 1 <= k <= 32:
        raise ValueError("Expect context up to 8192 and 1 <= K <= 32")
    if actions.numel() < n or not actions.is_contiguous():
        raise ValueError("Missing action buffer")
    context_launch(tokens, rows, lengths, sampled, last_ids, dst, scratch=scratch)
    _align_kernel[(n,)](
        tokens,
        tokens.stride(0),
        rows,
        lengths,
        prompt_lengths,
        sampled,
        dst,
        actions,
        k,
        triton.next_power_of_2(k),
        width,
        rewrite,
        num_warps=4 if width <= 2048 else 8,
        num_stages=1,
    )
    return dst


class AlignNgram(NgramGPUSpeculator):
    def __init__(self, vllm_config, device, req_states):
        super().__init__(vllm_config, device, req_states)
        if self.max_model_len > 8192:
            raise ValueError("align_ngram supports model contexts up to 8192")
        self.rewrite = (self.speculative_config.speculator_options or {}).get(
            "rewrite", True
        )
        self.partial = torch.empty(
            (
                self.max_num_reqs,
                max(1, triton.next_power_of_2(self.max_model_len) // 256),
            ),
            device=device,
            dtype=torch.int32,
        )
        self.actions = torch.empty(self.max_num_reqs, device=device, dtype=torch.int32)
        print(
            "SPECBENCH_ALIGNED",
            self.num_speculative_steps,
            "rewrite",
            self.rewrite,
            flush=True,
        )

    @torch.inference_mode()
    def propose(
        self,
        input_batch,
        attn_metadata,
        slot_mappings,
        last_hidden_states,
        aux_hidden_states,
        num_sampled,
        num_rejected,
        last_sampled,
        next_prefill_tokens,
        temperature,
        seeds,
        dp_sync_state=None,
        dummy_run=False,
        skip_attn_for_dummy_run=False,
        mm_inputs=None,
        is_profile=False,
        num_speculative_tokens=None,
    ):
        dst = self.drafts[: input_batch.num_reqs]
        if dummy_run:
            return dst
        states = self.req_states
        return launch(
            states.all_token_ids.gpu[:, : self.max_model_len],
            input_batch.idx_mapping,
            states.total_len.gpu,
            states.prompt_len.gpu,
            num_sampled,
            last_sampled.view(-1),
            dst,
            self.partial,
            self.actions,
            rewrite=self.rewrite,
        )
