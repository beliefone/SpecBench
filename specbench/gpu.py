"""Context-ranked N-gram drafts. Parallel tiles for long contexts.

The only data read is committed history. vLLM still performs target-model
verification, sampling, stop handling and KV bookkeeping.
"""

from __future__ import annotations

import torch
from vllm.triton_utils import tl, triton
from vllm.v1.worker.gpu.spec_decode.ngram.speculator import NgramGPUSpeculator


@triton.jit
def _context_kernel(
    tokens,
    row_stride,
    row_map,
    lengths,
    sampled,
    last_ids,
    dst,
    partial,
    K: tl.constexpr,
    K_PAD: tl.constexpr,
    WIDTH: tl.constexpr,
    RERANK: tl.constexpr,
    BLOCKS: tl.constexpr,
):
    b = tl.program_id(0)
    blk = tl.program_id(1)
    row = tl.load(row_map + b).to(tl.int64)
    out_pos = tl.arange(0, K_PAD)
    if row < 0:
        if BLOCKS > 1:
            tl.store(partial + b * BLOCKS + blk, -1)
        else:
            tl.store(dst + b * K + out_pos, 0, mask=out_pos < K)
        return
    size = tl.load(lengths + row).to(tl.int32)
    last = tl.load(last_ids + row)
    eligible = (size > blk * WIDTH + 1) & (tl.load(sampled + b) > 0)
    if not eligible:
        if BLOCKS > 1:
            tl.store(partial + b * BLOCKS + blk, -1)
        else:
            tl.store(dst + b * K + out_pos, last, mask=out_pos < K)
        return

    # j indexes the last token of a historical match. j+1 must be in
    # committed history. Searching backwards allows all suffix lengths
    # to share loads and equality tests.
    start = tokens + row * row_stride
    j = tl.arange(0, WIDTH) + blk * WIDTH
    valid = j < size - 1
    exact = tl.full((WIDTH,), 0, tl.int32)
    near = tl.full((WIDTH,), 0, tl.int32)
    left = tl.full((WIDTH,), 0, tl.int32)
    right = tl.full((WIDTH,), 0, tl.int32)
    head = tl.full((WIDTH,), 0, tl.int32)
    for d in tl.static_range(8):
        key = tl.load(start + size - 1 - d, mask=size > d, other=-2)
        at = j - d
        equal = tl.load(start + at, mask=valid & (at >= 0), other=-1) == key
        if d < 5:
            exact += ((exact == d) & equal).to(tl.int32)
        if RERANK:
            near += equal.to(tl.int32)
            if d < 3:
                head += equal.to(tl.int32)
            else:
                left += (
                    tl.load(start + at - 1, mask=valid & (at >= 1), other=-1) == key
                ).to(tl.int32)
                right += (
                    tl.load(start + at + 1, mask=valid & (at >= -1), other=-1) == key
                ).to(tl.int32)
    # Exact match always dominates. For ties, align older context at
    # offsets {-1,0,+1} and charge one mismatch for any displacement.
    context = tl.maximum(near, head + tl.maximum(left, right) - 1)
    rank = exact * 16 + context
    scores = tl.where(exact > 0, rank * (WIDTH * BLOCKS) + j, -1)
    winner = tl.max(scores, axis=0)
    if BLOCKS > 1:
        tl.store(partial + b * BLOCKS + blk, winner)
        return
    source = winner % WIDTH + 1 + out_pos
    ok = (winner >= 0) & (source >= 0) & (source < size) & (out_pos < K)
    values = tl.load(start + source, mask=ok, other=0)
    tl.store(dst + b * K + out_pos, tl.where(ok, values, last), mask=out_pos < K)


@triton.jit
def _finish_kernel(
    tokens,
    row_stride,
    row_map,
    lengths,
    last_ids,
    dst,
    partial,
    K: tl.constexpr,
    K_PAD: tl.constexpr,
    WIDTH: tl.constexpr,
    BLOCKS: tl.constexpr,
):
    b = tl.program_id(0)
    row = tl.load(row_map + b).to(tl.int64)
    p = tl.arange(0, K_PAD)
    if row < 0:
        tl.store(dst + b * K + p, 0, mask=p < K)
        return
    score = tl.max(tl.load(partial + b * BLOCKS + tl.arange(0, BLOCKS)), axis=0)
    size = tl.load(lengths + row)
    next_pos = score % (WIDTH * BLOCKS) + 1 + p
    values = tl.load(
        tokens + row * row_stride + next_pos,
        mask=(score >= 0) & (next_pos >= 0) & (next_pos < size) & (p < K),
        other=0,
    )
    valid = (score >= 0) & (next_pos < size)
    tl.store(
        dst + b * K + p, tl.where(valid, values, tl.load(last_ids + row)), mask=p < K
    )


def launch(
    tokens, row_map, lengths, sampled, last_ids, dst, *, rerank=True, scratch=None
):
    """No host synchronization or per-step allocation on the inference path."""
    batch, k = dst.shape
    if batch:
        if tokens.stride(1) != 1 or not dst.is_contiguous():
            raise ValueError("Expected contiguous history columns and output")
        width = max(16, triton.next_power_of_2(tokens.shape[1]))
        if width > 16384:
            raise ValueError(
                "Use the original vLLM N-gram implementation for histories above 16k"
            )
        blocks = width // 256 if scratch is not None and width > 512 else 1
        if blocks > 1 and (
            scratch.numel() < batch * blocks or not scratch.is_contiguous()
        ):
            raise ValueError("Insufficient contiguous scratch space")
        tile = width // blocks
        _context_kernel[(batch, blocks)](
            tokens,
            tokens.stride(0),
            row_map,
            lengths,
            sampled,
            last_ids,
            dst,
            scratch,
            k,
            triton.next_power_of_2(k),
            tile,
            rerank,
            blocks,
            num_warps=4 if tile <= 2048 else 8,
            num_stages=1,
        )
        if blocks > 1:
            _finish_kernel[(batch,)](
                tokens,
                tokens.stride(0),
                row_map,
                lengths,
                last_ids,
                dst,
                scratch,
                k,
                triton.next_power_of_2(k),
                tile,
                blocks,
                num_warps=1,
                num_stages=1,
            )
    return dst


class ContextNgram(NgramGPUSpeculator):
    def __init__(self, vllm_config, device, req_states):
        # vLLM inspects this keyword to decide whether to supply the state table.
        super().__init__(vllm_config, device, req_states)
        if self.max_model_len > 16384:
            raise ValueError("context_ngram supports at most 16384 tokens")
        self.partial = torch.empty(
            (self.max_num_reqs, triton.next_power_of_2(self.max_model_len) // 256),
            device=self.device,
            dtype=torch.int32,
        )
        print(
            "SPECBENCH_ACTIVE context_ngram k=", self.num_speculative_steps, flush=True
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
        dp_sync_state,
        dummy_run=False,
        skip_attn_for_dummy_run=False,
        mm_inputs=None,
        is_profile=False,
        num_speculative_tokens=None,
    ):
        dest = self.drafts[: input_batch.num_reqs]
        if dummy_run:
            return dest
        return launch(
            self.req_states.all_token_ids.gpu[:, : self.max_model_len],
            input_batch.idx_mapping,
            self.req_states.total_len.gpu,
            num_sampled,
            last_sampled.view(-1),
            dest,
            scratch=self.partial,
        )
