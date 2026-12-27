"""Differential tests for the aligned GPU proposer, with row and prefix changes."""

from __future__ import annotations

import argparse
import json
import random
from collections import Counter
from pathlib import Path

import torch

from .align_reference import aligned, replay
from .alignment import launch
from .proposer_cases import ACTIONS, random_example
from .render_v2 import rendered
from .results import read


def check_cases(cases, width, k, redo, shuffle_seed):
    n = len(cases)
    order = list(range(n))
    random.Random(shuffle_seed).shuffle(order)
    cpu = torch.full((n, width + 9), -766, dtype=torch.int32)
    for i, (ids, _, _) in enumerate(cases):
        cpu[i, : len(ids)] = torch.tensor(ids, dtype=torch.int32)
    tokens = cpu.cuda()[:, :width]
    mapping = torch.tensor(order, device="cuda", dtype=torch.int32)
    lengths = torch.tensor(
        [len(ids) for ids, _, _ in cases], device="cuda", dtype=torch.int32
    )
    prompts = torch.tensor([p for _, p, _ in cases], device="cuda", dtype=torch.int32)
    sampled = torch.tensor(
        [int(cases[i][2]) for i in order], device="cuda", dtype=torch.int32
    )
    last = torch.tensor(
        [(ids or [12])[-1] for ids, _, _ in cases], device="cuda", dtype=torch.int64
    )
    dst = torch.empty(n, k, device="cuda", dtype=torch.int64)
    scratch = torch.empty(
        n,
        max(1, (1 << (width - 1).bit_length()) // 256),
        device="cuda",
        dtype=torch.int32,
    )
    flags = torch.empty(n, device="cuda", dtype=torch.int32)

    def run():
        launch(
            tokens,
            mapping,
            lengths,
            prompts,
            sampled,
            last,
            dst,
            scratch,
            flags,
            rewrite=redo,
        )

    run()
    records = Counter()
    for row, actual, flag in zip(order, dst.tolist(), flags.tolist()):
        ids, p, active = cases[row]
        if active:
            answer = aligned(ids, p, k, rewrite=redo)
            action = answer.action
            expected = list(answer.tokens)
        else:
            action = "lookup"
            expected = [(ids or [12])[-1]] * k
        if expected != actual or ACTIONS[flag] != action:
            raise AssertionError(
                (row, k, width, ids[:10], p, ids[-15:], expected, actual, action, flag)
            )
        records[action] += 1
    # Reuse allocations with a dummy row and poison the unused history. No
    # cross-slot state or lookahead into uncommitted positions may be visible.
    previous = dst.clone()
    mapping[0] = -1
    tokens.masked_fill_(
        torch.arange(width, device="cuda")[None, :] >= lengths[:, None], 9997
    )
    run()
    if dst[0].count_nonzero().item() or not torch.equal(previous[1:], dst[1:]):
        raise AssertionError("Inactive or uncommitted token leakage")
    return records


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--baseline", type=Path)
    p.add_argument("--out", type=Path, required=True)
    opts = p.parse_args()
    rng = random.Random(199080)
    summary = Counter()
    shapes = [
        (16, 1),
        (91, 3),
        (505, 7),
        (1000, 4),
        (2048, 8),
        (2048, 12),
        (2048, 16),
        (4096, 24),
        (8192, 32),
    ]
    for width, k in shapes:
        cases = [random_example(rng, i, width) for i in range(192)] + [([], 0, False)]
        for rewrite in (False, True):
            summary.update(check_cases(cases, width, k, rewrite, width + k))
        print("passed", width, k, flush=True)
    actual = Counter()
    if opts.baseline:
        groups = [
            r
            for r in read(opts.baseline)
            if r["mode"] == "off" and r["model"] == "1.7B" and r["split"] == "dev"
        ]
        if not groups:
            raise ValueError("Need the unmodified development run")
        lookup = {x["id"]: x["prompt"] for x in rendered("dev", "1.7B")}
        for req in groups[0]["requests"]:
            x = lookup[req["id"]]
            y = req["tokens"]
            prefixes = [
                (x + y[:i], len(x), True) for i, _, _, _ in replay(x, y, 12, "align")
            ]
            actual.update(check_cases(prefixes, 2048, 12, True, len(prefixes)))
    info = dict(
        gpu=torch.cuda.get_device_name(),
        seed=199080,
        shapes=shapes,
        random=dict(summary),
        development=dict(actual),
    )
    print(info)
    opts.out.parent.mkdir(exist_ok=True, parents=True)
    opts.out.write_text(json.dumps(info, indent=2))


if __name__ == "__main__":
    main()
