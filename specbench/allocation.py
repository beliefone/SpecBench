"""One-step budget counterfactuals on captured proposals, without re-running a model.

The policy sees actions only. The outcome is the number of matching tokens
kept under a fixed total budget, compared with equal shares and a clairvoyant
ceiling. Future batches are held fixed and never simulated by this exercise.
"""

from __future__ import annotations

import argparse
import gzip
import json
import math
import random
import struct
from collections import defaultdict
from pathlib import Path

from .align_reference import common
from .analyze import csv_write
from .analyze_v2 import require
from .live_trace import K
from .results import read
from .run import write_run
from .workloads import FIXTURES

SEED = 60273


def f32(x):
    return struct.unpack("<f", struct.pack("<f", x))[0]


def survival(curve):
    total = 1.0
    scores = []
    for p in curve:
        require(0 <= p <= 1 and math.isfinite(p), "Expected a finite probability")
        total = f32(total * f32(p))
        scores.append(total)
    return scores


def allocate(curves, caps, budget):
    """CPU oracle for native top-B. Ties go to the first request and earlier steps."""
    require(
        len(curves) == len(caps) and 0 <= budget <= sum(caps), "Infeasible draft budget"
    )
    ranked = []
    for i, (curve, limit) in enumerate(zip(curves, caps, strict=True)):
        require(0 <= limit <= len(curve), "Infeasible prefix length")
        ranked.extend((-score, i, j) for j, score in enumerate(survival(curve)[:limit]))
    take = [0] * len(caps)
    for _, i, j in sorted(ranked)[:budget]:
        require(j == take[i], "Non-prefix allocation")
        take[i] += 1
    return take


def recorded(root):
    by_tick = defaultdict(list)
    with gzip.open(root / "witness/steps.jsonl.gz", "rt", encoding="utf8") as stream:
        for line in stream:
            row = json.loads(line)
            by_tick[row["tick"]].append(row)
    return by_tick


def confidence():
    return json.loads((FIXTURES / "confidence.json").read_text(encoding="utf8"))[
        str(K)
    ]["confidence"]


def extra_cases():
    """Check weighted ties, ragged capacities, zero-length rows and large slot arrays."""
    rng = random.Random(SEED)
    yield [[1.0] * 3] * 3, [0, 1, 2], [2, 3, 1], 3
    yield [[0.0] * 3] * 3, [2, 0, 1], [0, 3, 1], 2
    for n in (1, 2, 4, 16, 33, 64):
        for k in (1, 8, 12, 24, 32):
            for _ in range(5):
                mapping = rng.sample(range(n), n)
                caps = [rng.randint(0, k) for _ in range(n)]
                caps[0] = k
                if sum(caps) == 1:
                    continue
                probs = [
                    [
                        rng.choice([0.25, 0.5, 0.75, 1.0, rng.uniform(0.2, 0.95)])
                        for _ in range(k)
                    ]
                    for _ in range(n)
                ]
                yield probs, mapping, caps, rng.randint(1, sum(caps) - 1)


def capture(root):
    import torch
    from vllm.v1.worker.gpu.spec_decode.adaptive_verification import (
        assign_draft_token_budget,
    )

    def run(curves, mapping, caps, budget):
        probs = torch.tensor(curves, dtype=torch.float32, device="cuda")
        rows = torch.tensor(mapping, dtype=torch.int32, device="cuda")
        capacity = torch.tensor(caps, dtype=torch.int32, device="cuda")
        scratch = torch.empty(
            len(mapping) * len(curves[0]), dtype=torch.int32, device="cuda"
        )
        assign_draft_token_budget(probs, rows, capacity, budget, scratch)
        return capacity.tolist()

    saved = []
    model = confidence()
    for tick, events in recorded(root).items():
        n = len(events)
        rows = [x["row"] for x in events]
        table = [[0.0] * K for _ in range(4)]
        for e in events:
            table[e["row"]] = model[e["action"]]
        decisions = [run(table, rows, [K] * n, n * m) for m in range(1, K)]
        saved.append(dict(tick=tick, decisions=decisions))
    stress = [run(*case) for case in extra_cases()]
    data = dict(
        gpu=torch.cuda.get_device_name(), k=K, seed=SEED, samples=saved, stress=stress
    )
    write_run(root / "assignments.json.gz", data)
    print(
        len(saved) * (K - 1),
        "fixed budget replays,",
        len(stress),
        "additional CPU/GPU cases",
    )


def audit_extra(result):
    for (curves, order, caps, budget), actual in zip(
        extra_cases(), result, strict=True
    ):
        expected = allocate([curves[i] for i in order], caps, budget)
        require(expected == actual, "Ragged or tied GPU allocation")


def trials(root):
    with gzip.open(root / "assignments.json.gz", "rt", encoding="utf8") as f:
        raw = json.load(f)
    require(raw["k"] == K and raw["seed"] == SEED, "Wrong GPU budget configuration")
    audit_extra(raw["stress"])
    model = confidence()
    (batch,) = read(root / "witness")
    targets = {q["id"]: q["tokens"] for q in batch["requests"]}
    for (tick, events), record in zip(
        recorded(root).items(), raw["samples"], strict=True
    ):
        require(
            tick == record["tick"] and len(record["decisions"]) == K - 1,
            "Missing budget samples",
        )
        curves = [model[r["action"]] for r in events]
        n = len(events)
        # All rows compete, including speculative proposals past the visible end.
        # The budget policy cannot use finish state or any token from the future.
        for m, chosen in enumerate(record["decisions"], start=1):
            require(
                allocate(curves, [K] * n, n * m) == chosen,
                "GPU admission differs from reference",
            )
        useful = [
            common(x["draft"], targets[x["id"]][len(x["output"]) :], K) for x in events
        ]
        yield tick, useful, record["decisions"] + [[K] * n]


def analyze(root, *, save=True):
    data = list(trials(root))
    rows = []
    for m in range(1, K + 1):
        budget = uniform = conditional = ceiling = wins = losses = slots = 0
        for _, hits, lengths in data:
            n = len(hits)
            slots += n
            budget += n * m
            a = sum(min(m, v) for v in hits)
            b = sum(min(z, v) for z, v in zip(lengths[m - 1], hits, strict=True))
            uniform += a
            conditional += b
            ceiling += min(sum(hits), n * m)
            wins += int(b > a)
            losses += int(b < a)
        require(
            max(uniform, conditional) <= ceiling <= budget,
            "Infeasible retained matches",
        )
        rows.append(
            dict(
                per_request=m,
                batches=len(data),
                proposals=slots,
                budget=budget,
                uniform=uniform,
                conditional=conditional,
                ceiling=ceiling,
                wins=wins,
                losses=losses,
                ties=len(data) - wins - losses,
            )
        )
    if save:
        csv_write(root / "allocation.csv", rows)
    print("CPU / vLLM GPU budgets verified", len(data) * (K - 1), "comparisons")
    return rows


def display(root, view):
    with gzip.open(root / "assignments.json.gz", "rt", encoding="utf8") as stream:
        data = json.load(stream)
    for batch, packed in zip(view["batches"], data["samples"], strict=True):
        require(batch["tick"] == packed["tick"], "Display sequence mismatch")
        batch["choices"] = packed["decisions"] + [[K] * len(batch["events"])]
    return len(data["stress"])


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--out", type=Path, default=Path("results/v2"))
    cli.add_argument("--capture", action="store_true")
    args = cli.parse_args()
    if args.capture:
        capture(args.out)
    analyze(args.out)
